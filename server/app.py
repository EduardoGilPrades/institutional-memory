"""
Live server for the Institutional Memory UI.

Runs the REAL agent sessions (same flow as run_session_1.py / run_session_2.py)
and streams what happens to the browser over Server-Sent Events.

    uvicorn server.app:app --reload --port 8000
    open http://localhost:8000
"""

import asyncio
import hashlib
import json
import mimetypes
import re
import sys
import threading
import time
from pathlib import Path

from anthropic import Anthropic
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, StreamingResponse

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")
sys.path.insert(0, str(ROOT))

from create_agent import SYSTEM_PROMPT  # noqa: E402
from run_session_1 import TEST_QUESTION, load_docs_as_context  # noqa: E402

UI_DIR = ROOT / "ui"
DOCS = {1: ROOT / "synthetic-data/round1", 2: ROOT / "synthetic-data/round2"}

app = FastAPI(title="Institutional Memory — live")
client = Anthropic()


def _id(name: str) -> str:
    return (ROOT / name).read_text().strip()


# ------------------------------------------------------------ models / prices --
# USD per 1M tokens (first-party list prices). `cr` = cache-read price. Cache writes
# are priced at 1.25x input (5 min TTL) / 2x input (1 h TTL). Haiku 5.5 and Sonnet 4.6
# cache-read prices are the standard 0.1x of input (not separately listed).
# Haiku 5.5 is cheaper only for prompts <= 100K tokens; ours are far below that.
MODELS: dict[str, dict] = {
    "claude-sonnet-4-6": {"label": "Sonnet 4.6", "inp": 3.00, "out": 15.00, "cr": 0.30, "default": True},
    "claude-haiku-5-5": {"label": "Haiku 5.5", "inp": 0.10, "out": 0.50, "cr": 0.01},
    "claude-sonnet-5-5": {"label": "Sonnet 5.5", "inp": 2.00, "out": 10.00, "cr": 0.10},
    "claude-opus-5-5": {"label": "Opus 5.5", "inp": 4.00, "out": 20.00, "cr": 0.20},
    "claude-fable-5-2": {"label": "Fable 5.2", "inp": 8.00, "out": 40.00, "cr": 0.20},
}
DEFAULT_MODEL = next(k for k, v in MODELS.items() if v.get("default"))
AGENT_IDS_FILE = ROOT / ".agent_ids.json"


def _sync_prompt(agent_id: str) -> str:
    """Keep an existing agent's system prompt equal to create_agent.SYSTEM_PROMPT
    (e.g. after the memory layout changed). Updates the agent only when it differs."""
    ag = client.beta.agents.retrieve(agent_id)
    if (ag.system or "") != SYSTEM_PROMPT:
        client.beta.agents.update(agent_id, system=SYSTEM_PROMPT, version=ag.version)
    return agent_id


def agent_for(model: str) -> str:
    """The default model reuses the agent create_agent.py made; others are created
    on first use (one agent per model, same system prompt/tools) and cached on disk."""
    if model == DEFAULT_MODEL:
        return _sync_prompt(_id(".agent_id"))
    cache = json.loads(AGENT_IDS_FILE.read_text()) if AGENT_IDS_FILE.exists() else {}
    if model in cache:
        return _sync_prompt(cache[model])
    if model not in cache:
        agent = client.beta.agents.create(
            name=f"Institutional Memory Agent ({model})",
            model=model,
            system=SYSTEM_PROMPT,
            tools=[{"type": "agent_toolset_20260401"}],
            metadata={"hackathon": "partner-basecamp-2026", "track": "memory-agent"},
        )
        cache[model] = agent.id
        AGENT_IDS_FILE.write_text(json.dumps(cache))
    return cache[model]


def cost_usd(model: str, u: dict) -> float:
    m = MODELS[model]
    return (
        u["input"] * m["inp"]
        + u["output"] * m["out"]
        + u["cache_read"] * m["cr"]
        + u["cache_write_5m"] * m["inp"] * 1.25
        + u["cache_write_1h"] * m["inp"] * 2.0
    ) / 1_000_000


# ---------------------------------------------------------------- event bus --
class Bus:
    """Append-only event log. SSE clients replay it and then follow it live."""

    def __init__(self) -> None:
        self.events: list[dict] = []
        self.lock = threading.Lock()

    def emit(self, type_: str, **data) -> None:
        with self.lock:
            self.events.append({"i": len(self.events), "t": time.time(), "type": type_, **data})

    def reset(self) -> None:
        with self.lock:
            self.events = []


bus = Bus()
run_lock = threading.Lock()
run_state = {"running": False, "done": set()}   # which sessions completed
snapshots: dict[int, list[dict]] = {0: []}      # T0 empty, T1 after S1, T2 after S2
answers: dict[int, str] = {}
uploads: list[dict] = []                        # extra documents the user uploaded (Files API)
ALLOWED_EXT = {".md", ".txt", ".csv", ".json", ".yaml", ".yml", ".log", ".pdf"}
MAX_BYTES = 5 * 1024 * 1024
MAX_UPLOADS = 10
FILE_TTL = 24 * 3600                            # uploaded files expire on their own after 24 h
runs: list[dict] = []                           # one entry per finished execution (tokens + cost)


# ------------------------------------------------------------ memory access --
def read_memory() -> list[dict]:
    """Current memory store content: [{path, chars, hash, content}]."""
    store = _id(".memory_store_id")
    page = client.beta.memory_stores.memories.list(store, path_prefix="/")
    out = []
    for item in sorted(page.data, key=lambda i: i.path):
        if item.type != "memory":
            continue
        m = client.beta.memory_stores.memories.retrieve(item.id, memory_store_id=store)
        content = m.content or ""
        out.append({
            "path": item.path,
            "chars": len(content),
            "hash": hashlib.sha1(content.encode()).hexdigest()[:10],
            "content": content,
        })
    return out


def mark(files: list[dict], baseline: dict[str, str]) -> list[dict]:
    """Tag each file new / updated / same against a {path: hash} baseline."""
    res = []
    for f in files:
        status = "new" if f["path"] not in baseline else ("updated" if baseline[f["path"]] != f["hash"] else "same")
        res.append({**f, "status": status})
    return res


# ------------------------------------------------------------ session runner --
def build_message(n: int, mounted: list[str]) -> str:
    context = (
        "The documents are mounted as files in your container. Read every one of "
        "them with your file tools before answering:\n"
        + "\n".join(f"- {m}" for m in mounted)
    )
    if n == 1:
        return (
            "I'm including our onboarding and policy documents below. Please:\n"
            "1. First, check your memory store at /mnt/memory/ to see what you've "
            "learned in previous sessions.\n"
            "2. Then read the documents below.\n"
            "3. Then answer the question.\n"
            "4. Before you finish, save anything worth remembering to /mnt/memory/.\n\n"
            f"{context}\n\n==================================================\nQUESTION: {TEST_QUESTION}"
        )
    return (
        "I'm including some updated and new documents below. Some of them "
        "contradict things you learned in our previous session.\n\n"
        "Please:\n"
        "1. First, check your memory store at /mnt/memory/ to see what you "
        "already know.\n"
        "2. Read the new documents below.\n"
        "3. Reconcile conflicts — UPDATE memory entries to reflect the "
        "newer information. Note dates.\n"
        "4. Answer the question.\n"
        "5. If your answer differs from your previous answer, lead with what "
        "changed and why.\n\n"
        f"{context}\n\n==================================================\nQUESTION: {TEST_QUESTION}"
    )


def poll_memory(stop: threading.Event, baseline: dict[str, str]) -> None:
    last = None
    while not stop.wait(2.5):
        try:
            files = mark(read_memory(), baseline)
        except Exception:
            continue
        sig = [(f["path"], f["hash"]) for f in files]
        if sig != last:
            last = sig
            bus.emit("memory", files=[{k: v for k, v in f.items() if k != "content"} for f in files])


def run_session(n: int, model: str) -> None:
    try:
        env_id, store_id = _id(".environment_id"), _id(".memory_store_id")
        agent_id = agent_for(model)
        before = read_memory()
        baseline = {f["path"]: f["hash"] for f in before}
        bus.emit("session", n=n, phase="start", memory_before=len(before), model=model)
        bus.emit("log", kind="sys", code="session_info", n=n, agent=agent_id[:14], store=store_id[:18])
        bus.emit("memory", files=[{k: v for k, v in f.items() if k != "content"} for f in mark(before, baseline)])

        # Documents go through the Files API and are mounted into the session container.
        file_res: list[dict] = []
        mounted: list[str] = []
        used_names: set[str] = set()

        def mount(file_id: str, name: str) -> None:
            base, dot, ext = name.rpartition(".")
            unique, i = name, 2
            while unique in used_names:
                unique = f"{base or name}-{i}{dot}{ext}" if dot else f"{name}-{i}"
                i += 1
            used_names.add(unique)
            path = f"/mnt/session/uploads/{unique}"
            file_res.append({"type": "file", "file_id": file_id, "mount_path": path})
            mounted.append(path)
            bus.emit("log", kind="tool", tag="files", code="attach", file=unique)

        for doc in sorted(DOCS[n].glob("*.md")):
            meta = client.files.upload(file=(doc.name, doc.read_bytes(), "text/markdown"), expires_in_seconds=FILE_TTL)
            mount(meta.id, doc.name)
        attached = [u for u in uploads if u["attach"]]
        for u in attached:
            mount(u["id"], u["name"])

        session = client.beta.sessions.create(
            agent=agent_id,
            environment_id=env_id,
            title=f"Live demo — session {n}",
            resources=[*file_res, {
                "type": "memory_store",
                "memory_store_id": store_id,
                "access": "read_write",
                "instructions": (
                    "This is your persistent institutional memory, mounted at /mnt/memory/. "
                    "Check it before starting. Record what you learn. If entries are out of "
                    "date, UPDATE them rather than appending."
                ),
            }],
        )
        for u in attached:  # one-shot by default: re-tick a file to attach it to a later session again
            u["used_in"].append(n)
            u["attach"] = False
        if attached:
            bus.emit("uploads", uploads=uploads)
        message = build_message(n, mounted)

        stop = threading.Event()
        threading.Thread(target=poll_memory, args=(stop, baseline), daemon=True).start()
        text_parts: list[str] = []
        read_paths: set[str] = set()
        acc = {"input": 0, "output": 0, "cache_read": 0, "cache_write_5m": 0, "cache_write_1h": 0}
        alarmed = False
        try:
            with client.beta.sessions.events.stream(session.id) as stream:
                client.beta.sessions.events.send(
                    session.id,
                    events=[{"type": "user.message", "content": [{"type": "text", "text": message}]}],
                )
                for ev in stream:
                    if ev.type == "agent.message":
                        for b in ev.content:
                            if getattr(b, "type", None) == "text":
                                text_parts.append(b.text)
                                bus.emit("answer", n=n, text=b.text)
                    elif ev.type == "agent.tool_use":
                        name = getattr(ev, "name", "?")
                        inp = getattr(ev, "input", {}) or {}
                        target = str(inp.get("path") or inp.get("file_path") or inp.get("command") or "")
                        if "/mnt/memory" in target:
                            op = "read" if name in ("read", "view") else ("write" if name in ("write", "create") else name)
                            rel = "/" + target.split("/mnt/memory/", 1)[-1].lstrip("/")
                            bus.emit("mem_op", op=op, path=target)
                            if op == "read":
                                read_paths.add(target)
                            known = any(rel.endswith(p) or p.endswith(rel) for p in baseline)
                            if op in ("write", "edit", "str_replace") and known and n > 1 and not alarmed:
                                alarmed = True
                                bus.emit("alarm", path=target)
                        else:
                            bus.emit("log", kind="tool", tag=name, text=target[:140] or name)
                    elif ev.type == "span.model_request_end":
                        mu = ev.model_usage
                        acc["input"] += mu.input_tokens
                        acc["output"] += mu.output_tokens
                        acc["cache_read"] += mu.cache_read_input_tokens
                        acc["cache_write_5m"] += mu.cache_creation_input_tokens  # TTL not split per request
                        bus.emit("usage_tick", n=n, model=model, **acc, cost=cost_usd(model, acc))
                    elif ev.type == "session.status_idle":
                        break
        finally:
            stop.set()

        final = read_memory()
        marked = mark(final, baseline)
        snapshots[n] = marked
        answers[n] = "".join(text_parts)
        run_state["done"].add(n)
        bus.emit("memory", files=[{k: v for k, v in f.items() if k != "content"} for f in marked])
        # authoritative totals from the session itself; fall back to the streamed per-request sums
        final_u, list_cost, active = dict(acc), None, None
        try:
            su = client.beta.sessions.retrieve(session.id).usage
            if su is not None and su.input_tokens is not None:
                cc = su.cache_creation
                final_u = {
                    "input": su.input_tokens or 0,
                    "output": su.output_tokens or 0,
                    "cache_read": su.cache_read_input_tokens or 0,
                    "cache_write_5m": (cc.ephemeral_5m_input_tokens or 0) if cc else 0,
                    "cache_write_1h": (cc.ephemeral_1h_input_tokens or 0) if cc else 0,
                }
                if su.list_cost is not None:
                    list_cost = int(su.list_cost.amount) / 100  # minor units (cents) -> USD
                active = su.active_seconds
        except Exception:
            pass
        run_rec = {"id": len(runs) + 1, "n": n, "model": model, **final_u, "cost": cost_usd(model, final_u),
                   "list_cost": list_cost, "active_seconds": active}
        runs.append(run_rec)
        bus.emit("usage", **run_rec)
        bus.emit("session", n=n, phase="done",
                 stats={"files": len(final), "new": sum(f["status"] == "new" for f in marked),
                        "updated": sum(f["status"] == "updated" for f in marked),
                        "reads": len(read_paths)})
    except Exception as e:  # surface failures in the UI instead of dying silently
        bus.emit("error", text=f"{type(e).__name__}: {e}")
    finally:
        run_state["running"] = False


# -------------------------------------------------------------------- routes --
@app.get("/")
def index():
    return FileResponse(UI_DIR / "index.html")


@app.get("/api/state")
def state():
    now = [{k: v for k, v in f.items() if k != "content"} for f in read_memory()]
    return {
        "question": TEST_QUESTION,
        "memory_now": now,
        "runs": runs,
        "uploads": uploads,
        "models": MODELS,
        "default_model": DEFAULT_MODEL,
        "running": run_state["running"],
        "done": sorted(run_state["done"]),
        "answers": answers,
        "snapshots": {k: [{kk: vv for kk, vv in f.items() if kk != "content"} for f in v] for k, v in snapshots.items()},
    }


@app.get("/api/memory/{path:path}")
def memory_file(path: str):
    for f in read_memory():
        if f["path"].lstrip("/") == path.lstrip("/"):
            return f
    raise HTTPException(404, "not found")


@app.post("/api/run/{n}")
def run(n: int, model: str | None = None):
    model = model or DEFAULT_MODEL
    if model not in MODELS:
        raise HTTPException(400, f"unknown model {model}")
    if n not in (1, 2):
        raise HTTPException(400, "n must be 1 or 2")
    if n == 2 and 1 not in run_state["done"] and not read_memory():
        raise HTTPException(409, "Run session 1 first")
    with run_lock:  # check-and-set atomically; always released, even when rejecting
        if run_state["running"]:
            raise HTTPException(409, "A session is already running")
        run_state["running"] = True
    threading.Thread(target=run_session, args=(n, model), daemon=True).start()
    return {"started": n}


def _safe_name(name: str) -> str:
    name = re.sub(r"[^\w.\- ]", "_", Path(name).name).strip() or "file"
    return name[:120]


@app.post("/api/upload")
async def upload(request: Request, name: str):
    """Raw-body upload (no multipart dependency): POST /api/upload?name=notes.md"""
    name = _safe_name(name)
    if Path(name).suffix.lower() not in ALLOWED_EXT:
        raise HTTPException(415, f"File type not allowed. Allowed: {', '.join(sorted(ALLOWED_EXT))}")
    if len(uploads) >= MAX_UPLOADS:
        raise HTTPException(409, f"At most {MAX_UPLOADS} uploaded files")
    data = await request.body()
    if not data:
        raise HTTPException(400, "Empty file")
    if len(data) > MAX_BYTES:
        raise HTTPException(413, f"File too large (max {MAX_BYTES // 1024 // 1024} MB)")
    mime = mimetypes.guess_type(name)[0] or "text/plain"
    meta = await asyncio.to_thread(
        lambda: client.files.upload(file=(name, data, mime), expires_in_seconds=FILE_TTL)
    )
    rec = {"id": meta.id, "name": name, "size": len(data), "attach": True, "used_in": []}
    uploads.append(rec)
    bus.emit("uploads", uploads=uploads)
    return rec


@app.post("/api/upload/{file_id}/attach")
def upload_attach(file_id: str, on: bool = True):
    for u in uploads:
        if u["id"] == file_id:
            u["attach"] = on
            bus.emit("uploads", uploads=uploads)
            return u
    raise HTTPException(404, "not found")


@app.delete("/api/upload/{file_id}")
def upload_delete(file_id: str):
    """Removes a file the user uploaded through this UI (from the list and from the Files API)."""
    for u in uploads:
        if u["id"] == file_id:
            uploads.remove(u)
            try:
                client.files.delete(file_id)
            except Exception:
                pass  # already expired/removed: the list is what matters
            bus.emit("uploads", uploads=uploads)
            return {"deleted": file_id}
    raise HTTPException(404, "not found")


@app.post("/api/reset")
def reset():
    """Fresh memory store (the old one is left intact in the Console) + clean UI state."""
    if run_state["running"]:
        raise HTTPException(409, "A session is running")
    store = client.beta.memory_stores.create(
        name="Institutional Memory",  # same name as create_agent.py => same mount directory
        description="Persistent memory for the live demo. Newer entries supersede older ones.",
    )
    (ROOT / ".memory_store_id").write_text(store.id)
    bus.reset()
    answers.clear()
    runs.clear()
    uploads.clear()
    snapshots.clear()
    snapshots[0] = []
    run_state["done"].clear()
    bus.emit("log", kind="sys", code="new_store", id=store.id)
    return {"memory_store_id": store.id}


@app.get("/events")
async def events(since: int = 0):
    async def gen():
        i = since
        idle = 0
        while True:
            batch = bus.events[i:]
            if batch:
                idle = 0
                for ev in batch:
                    yield f"id: {ev['i']}\ndata: {json.dumps(ev)}\n\n"
                i += len(batch)
            else:
                idle += 1
                if idle % 20 == 0:
                    yield ": keepalive\n\n"
                if i > len(bus.events):  # bus was reset
                    i = 0
            await asyncio.sleep(0.25)
    return StreamingResponse(gen(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})
