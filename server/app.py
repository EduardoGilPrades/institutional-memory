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
import sys
import threading
import time
from pathlib import Path

from anthropic import Anthropic
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")
sys.path.insert(0, str(ROOT))

from run_session_1 import TEST_QUESTION, load_docs_as_context  # noqa: E402

UI_DIR = ROOT / "ui"
DOCS = {1: ROOT / "synthetic-data/round1", 2: ROOT / "synthetic-data/round2"}

app = FastAPI(title="Institutional Memory — live")
client = Anthropic()


def _id(name: str) -> str:
    return (ROOT / name).read_text().strip()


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
def build_message(n: int, context: str) -> str:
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


def run_session(n: int) -> None:
    try:
        agent_id, env_id, store_id = _id(".agent_id"), _id(".environment_id"), _id(".memory_store_id")
        before = read_memory()
        baseline = {f["path"]: f["hash"] for f in before}
        bus.emit("session", n=n, phase="start", memory_before=len(before))
        bus.emit("log", kind="sys", text=f"Sesión {n} · agente {agent_id[:14]}… · memory store {store_id[:18]}…")
        bus.emit("memory", files=[{k: v for k, v in f.items() if k != "content"} for f in mark(before, baseline)])

        for p in sorted(DOCS[n].glob("*.md")):
            bus.emit("log", kind="tool", tag="files", text=f"adjuntando {p.name}")

        session = client.beta.sessions.create(
            agent=agent_id,
            environment_id=env_id,
            title=f"Live demo — session {n}",
            resources=[{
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
        message = build_message(n, load_docs_as_context(DOCS[n]))

        stop = threading.Event()
        threading.Thread(target=poll_memory, args=(stop, baseline), daemon=True).start()
        text_parts: list[str] = []
        read_paths: set[str] = set()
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
                                bus.emit("alarm", path=target,
                                         text="La memoria previa está siendo reescrita con información nueva")
                        else:
                            bus.emit("log", kind="tool", tag=name, text=target[:140] or name)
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
def run(n: int):
    if n not in (1, 2):
        raise HTTPException(400, "n must be 1 or 2")
    if n == 2 and 1 not in run_state["done"] and not read_memory():
        raise HTTPException(409, "Run session 1 first")
    with run_lock:  # check-and-set atomically; always released, even when rejecting
        if run_state["running"]:
            raise HTTPException(409, "A session is already running")
        run_state["running"] = True
    threading.Thread(target=run_session, args=(n,), daemon=True).start()
    return {"started": n}


@app.post("/api/reset")
def reset():
    """Fresh memory store (the old one is left intact in the Console) + clean UI state."""
    if run_state["running"]:
        raise HTTPException(409, "A session is running")
    store = client.beta.memory_stores.create(
        name="Institutional Memory (live demo)",
        description="Persistent memory for the live demo. Newer entries supersede older ones.",
    )
    (ROOT / ".memory_store_id").write_text(store.id)
    bus.reset()
    answers.clear()
    snapshots.clear()
    snapshots[0] = []
    run_state["done"].clear()
    bus.emit("log", kind="sys", text=f"Nuevo memory store {store.id}")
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
