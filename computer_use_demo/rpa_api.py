"""
RPA control API for Manuel (v1) — mounted next to the Gradio UI through demo.launch(app_kwargs=...).

Why this exists
  * The PC is the long-lived side; the Manuel arq worker is not (Fargate Spot, deploys).
    So the PC owns step execution and keeps a small journal of each step keyed by
    (run_id, step_key). A step keeps running when the controlling worker dies, and a
    new worker re-attaches and *asks* what happened instead of guessing from the screen.
  * One HTTP round trip for a screenshot / dHash, no file written to disk.
  * Optional bearer token (SHOWUI_API_TOKEN) for every route, Gradio UI included.

Endpoints (all JSON unless noted)
  GET  /rpa/v1/health                       -> {"api": 1, "busy": bool, "active_run": str|None, ...}
  GET  /rpa/v1/screenshot?quality=80        -> image/webp bytes, header X-Dhash
  GET  /rpa/v1/dhash                        -> {"dhash": "..."}
  POST /rpa/v1/runs/{run_id}/attach         body {"owner": str, "keys": {...}} -> {"fence": int, "steps": {key: status}}
  POST /rpa/v1/runs/{run_id}/steps/{key}    body {"fence": int, "task": {...}} -> {"status": ...}
  GET  /rpa/v1/runs/{run_id}/steps/{key}?wait=25 -> {"status", "result", "tooluse_log", "detect", "error"}
  POST /rpa/v1/runs/{run_id}/release        body {"fence": int}

Step status: QUEUED -> RUNNING -> DONE | SKIPPED_PRE_ERROR | FAILED ; INTERRUPTED (PC restarted mid-step)
"""
from __future__ import annotations

import base64
import hmac
import io
import json
import os
import queue
import sqlite3
import threading
import time
from typing import Any, Callable

from fastapi import Request
from fastapi.responses import JSONResponse, Response
from starlette.middleware import Middleware
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.routing import Route

import logging

# same logger object as computer_use_demo.tools.logger, without importing the tools package (screen probing)
logger = logging.getLogger("computer_use_demo.tools.logger")

JOURNAL_PATH = os.getenv("RPA_JOURNAL_PATH", "./rpa_journal.sqlite")
RUN_LEASE_S = float(os.getenv("RPA_RUN_LEASE_S", "900"))        # an idle run (no request, no step running) frees the PC after this
JOURNAL_KEEP_S = float(os.getenv("RPA_JOURNAL_KEEP_S", str(7 * 86400)))
JOURNAL_IMAGE_STEPS = int(os.getenv("RPA_JOURNAL_IMAGE_STEPS", "50"))   # screenshots kept for the last N steps of a run
IMAGE_QUALITY = int(os.getenv("RPA_IMAGE_QUALITY", "70"))
API_TOKEN = os.getenv("SHOWUI_API_TOKEN", "")

TERMINAL = {"DONE", "SKIPPED_PRE_ERROR", "FAILED", "INTERRUPTED"}


def mask(secret: str | None) -> str:
    """Never log a key; log enough to tell two keys apart."""
    if not secret:
        return "<empty>"
    return f"{secret[:4]}…{secret[-2:]} (len {len(secret)})"


# --------------------------------------------------------------------------- dHash detection (same rules as Manuel)
def _hamming(a: str, b: str) -> int:
    import imagehash
    return imagehash.hex_to_hash(a) - imagehash.hex_to_hash(b)


def evaluate_detection(cfg: dict | None, dhash: str) -> tuple[bool, str]:
    """Port of Manuel's DhashImageErrorDetection.detect (thresholds/defaults identical)."""
    if not cfg or cfg.get("type") != "DhashImageErrorDetection":
        return True, ""
    correct = cfg.get("correct_image_hashes") or []
    wrong = cfg.get("wrong_image_hashes") or []
    ct = cfg.get("correct_threshold", 10) if cfg.get("correct_threshold") is not None else 10
    wt = cfg.get("wrong_threshold", 5) if cfg.get("wrong_threshold") is not None else 5
    if correct:
        d = min((_safe_ham(h, dhash) for h in correct), default=10_000_000)
        if ct < d:
            return False, f"correct_threshold: {ct} < correct_image_min_distance: {d}"
    if wrong:
        d = min((_safe_ham(h, dhash) for h in wrong), default=10_000_000)
        if wt >= d:
            return False, f"wrong_threshold: {wt} >= wrong_image_min_distance: {d}"
    return True, ""


def _safe_ham(a, b):
    try:
        return _hamming(a, b)
    except Exception:
        return 10_000_000


# --------------------------------------------------------------------------- screenshots inside step results
import re as _re
_IMG_RE = _re.compile(r'data:image/png;base64,([A-Za-z0-9+/=]+)')
_IMG_TAG_RE = _re.compile(r'<img src=\\?"data:image/[a-z]+;base64,[A-Za-z0-9+/=]*\\?">')   # also JSON-escaped quotes


def shrink_images(chat: list) -> list:
    """Screenshots inside the chat go out as WebP (same pixels, ~5x smaller): less tunnel traffic, smaller journal."""
    from PIL import Image

    def conv(m: re.Match) -> str:
        try:
            im = Image.open(io.BytesIO(base64.b64decode(m.group(1))))
            buf = io.BytesIO()
            im.save(buf, format="WEBP", quality=IMAGE_QUALITY)
            return "data:image/webp;base64," + base64.b64encode(buf.getvalue()).decode()
        except Exception:
            return m.group(0)
    out = []
    for pair in chat:
        out.append([_IMG_RE.sub(conv, x) if isinstance(x, str) else x for x in pair])
    return out


def strip_images(result_json: str) -> str:
    return _IMG_TAG_RE.sub("[screenshot not kept]", result_json)


re = _re


# --------------------------------------------------------------------------- journal
class Journal:
    def __init__(self, path: str):
        self._lock = threading.Lock()
        self.db = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA synchronous=NORMAL")
        self.db.execute("""CREATE TABLE IF NOT EXISTS runs(
            run_id TEXT PRIMARY KEY, fence INTEGER, owner TEXT, last_seen REAL, released INTEGER DEFAULT 0)""")
        self.db.execute("""CREATE TABLE IF NOT EXISTS steps(
            run_id TEXT, key TEXT, status TEXT, fence INTEGER, task TEXT, result TEXT,
            created REAL, updated REAL, PRIMARY KEY(run_id, key))""")
        # PC restarted while a step was running: we cannot know how far it got -> say so explicitly.
        n = self.db.execute("UPDATE steps SET status='INTERRUPTED', updated=? WHERE status IN ('RUNNING','QUEUED')",
                            (time.time(),)).rowcount
        if n:
            logger.warning(f"[rpa-api] {n} step(s) were running when the app stopped -> INTERRUPTED")
        self.db.execute("DELETE FROM steps WHERE updated < ?", (time.time() - JOURNAL_KEEP_S,))
        self.db.execute("DELETE FROM runs WHERE last_seen < ?", (time.time() - JOURNAL_KEEP_S,))

    def q(self, sql, args=()):
        with self._lock:
            return self.db.execute(sql, args).fetchall()

    def x(self, sql, args=()):
        with self._lock:
            return self.db.execute(sql, args).rowcount


class RpaController:
    """Single-PC controller: one active run at a time, steps executed one by one in a worker thread."""

    def __init__(self, run_step_fn: Callable[[dict, dict], tuple[Any, str]], dhash_fn: Callable[[], str]):
        self.j = Journal(JOURNAL_PATH)
        self.run_step_fn = run_step_fn
        self.dhash_fn = dhash_fn
        self.q: queue.Queue = queue.Queue()
        self.cv = threading.Condition()
        self.keys: dict[str, dict] = {}            # run_id -> llm keys, memory only
        self.current: tuple[str, str] | None = None
        threading.Thread(target=self._worker, name="rpa-step-worker", daemon=True).start()

    # ---- run ownership
    def active_run(self) -> str | None:
        now = time.time()
        busy_runs = {r for (r,) in self.j.q("SELECT DISTINCT run_id FROM steps WHERE status IN ('QUEUED','RUNNING')")}
        if busy_runs:
            return next(iter(busy_runs))
        rows = self.j.q("SELECT run_id FROM runs WHERE released=0 AND last_seen > ? ORDER BY last_seen DESC LIMIT 1",
                        (now - RUN_LEASE_S,))
        return rows[0][0] if rows else None

    def attach(self, run_id: str, owner: str, keys: dict | None) -> tuple[int, dict]:
        with self.cv:
            other = self.active_run()
            if other and other != run_id:
                raise BusyError(other)
            row = self.j.q("SELECT fence, released FROM runs WHERE run_id=?", (run_id,))
            if row and row[0][1]:
                # The run finished (its worker released it) and the same id comes back: that is a re-run, not a
                # crash-resume (a crashed worker never releases) -> start from step 1 with an empty journal.
                n = self.j.x("DELETE FROM steps WHERE run_id=?", (run_id,))
                logger.info(f"[rpa-api] run={run_id} was released; re-run starts fresh (dropped {n} journaled steps)")
            fence = (row[0][0] if row else 0) + 1
            self.j.x("INSERT INTO runs(run_id,fence,owner,last_seen,released) VALUES(?,?,?,?,0) "
                     "ON CONFLICT(run_id) DO UPDATE SET fence=excluded.fence, owner=excluded.owner, "
                     "last_seen=excluded.last_seen, released=0", (run_id, fence, owner, time.time()))
            if keys:
                self.keys[run_id] = keys
            steps = {k: s for k, s in self.j.q("SELECT key,status FROM steps WHERE run_id=?", (run_id,))}
            logger.info(f"[rpa-api] attach run={run_id} owner={owner} fence={fence} journaled_steps={len(steps)}")
            return fence, steps

    def _check_fence(self, run_id: str, fence: int):
        row = self.j.q("SELECT fence FROM runs WHERE run_id=?", (run_id,))
        if not row:
            raise FenceError("run not attached")
        if fence != row[0][0]:
            raise FenceError(f"stale fence {fence} (current {row[0][0]})")
        self.j.x("UPDATE runs SET last_seen=? WHERE run_id=?", (time.time(), run_id))

    def release(self, run_id: str, fence: int):
        with self.cv:
            self._check_fence(run_id, fence)
            self.j.x("UPDATE runs SET released=1 WHERE run_id=?", (run_id,))
            self.keys.pop(run_id, None)
            self._prune_images(run_id, keep=0)        # run finished: keep text/extracted values only

    def _prune_images(self, run_id: str, keep: int):
        rows = self.j.q("SELECT key, result FROM steps WHERE run_id=? AND result LIKE '%data:image/%' "
                        "ORDER BY created DESC", (run_id,))
        for key, result in rows[keep:]:
            self.j.x("UPDATE steps SET result=? WHERE run_id=? AND key=?", (strip_images(result), run_id, key))

    # ---- steps
    def submit(self, run_id: str, key: str, fence: int, task: dict) -> str:
        with self.cv:
            self._check_fence(run_id, fence)
            row = self.j.q("SELECT status FROM steps WHERE run_id=? AND key=?", (run_id, key))
            if row:                                   # idempotent: never run the same step twice
                return row[0][0]
            if run_id not in self.keys:               # app restarted since attach: LLM keys live in memory only
                raise NeedAttachError("attach again (keys not loaded)")
            now = time.time()
            self.j.x("INSERT INTO steps(run_id,key,status,fence,task,result,created,updated) VALUES(?,?,?,?,?,?,?,?)",
                     (run_id, key, "QUEUED", fence, json.dumps(task), None, now, now))
            self.q.put((run_id, key))
            return "QUEUED"

    def get(self, run_id: str, key: str, wait: float = 0.0) -> dict:
        deadline = time.time() + max(0.0, min(wait, 55.0))
        with self.cv:
            while True:
                row = self.j.q("SELECT status,result FROM steps WHERE run_id=? AND key=?", (run_id, key))
                if not row:
                    return {"status": "UNKNOWN"}
                status, result = row[0]
                if status in TERMINAL or time.time() >= deadline:
                    out = {"status": status}
                    if result:
                        out.update(json.loads(result))
                    self.j.x("UPDATE runs SET last_seen=? WHERE run_id=?", (time.time(), run_id))
                    return out
                self.cv.wait(timeout=min(1.0, max(0.05, deadline - time.time())))

    def _set(self, run_id, key, status, result=None):
        with self.cv:
            self.j.x("UPDATE steps SET status=?, result=COALESCE(?, result), updated=? WHERE run_id=? AND key=?",
                     (status, json.dumps(result) if result is not None else None, time.time(), run_id, key))
            self.cv.notify_all()

    def _worker(self):
        while True:
            run_id, key = self.q.get()
            row = self.j.q("SELECT task FROM steps WHERE run_id=? AND key=? AND status='QUEUED'", (run_id, key))
            if not row:
                continue
            task = json.loads(row[0][0])
            self.current = (run_id, key)
            self._set(run_id, key, "RUNNING")
            try:
                detect: dict = {}
                pre_cfg = task.pop("pre_error_detection", None)
                post_cfg = task.pop("post_error_detection", None)
                if pre_cfg:
                    ok, msg = evaluate_detection(pre_cfg, self.dhash_fn())
                    detect["pre"] = {"ok": ok, "message": msg}
                    if not ok:
                        self._set(run_id, key, "SKIPPED_PRE_ERROR", {"detect": detect})
                        continue
                chat, tooluse_log = self.run_step_fn(task, self.keys.get(run_id, {}))
                chat = shrink_images(chat)
                if post_cfg:
                    ok, msg = evaluate_detection(post_cfg, self.dhash_fn())
                    detect["post"] = {"ok": ok, "message": msg}
                self._set(run_id, key, "DONE", {"result": chat, "tooluse_log": tooluse_log, "detect": detect})
                self._prune_images(run_id, keep=JOURNAL_IMAGE_STEPS)
            except Exception as e:  # the step itself blew up on the PC
                logger.exception(f"[rpa-api] step {run_id}/{key} failed")
                self._set(run_id, key, "FAILED", {"error": f"{type(e).__name__}: {e}"})
            finally:
                self.current = None


class BusyError(Exception):
    pass


class FenceError(Exception):
    pass


class NeedAttachError(Exception):
    pass


# --------------------------------------------------------------------------- HTTP wiring
class TokenAuthMiddleware(BaseHTTPMiddleware):
    """If SHOWUI_API_TOKEN is set, every request (UI, Gradio API, files, /rpa/v1) needs it:
    `Authorization: Bearer <token>` (Manuel), or the cookie set by opening the UI once as /?token=<token> (operator).
    Requests through the frp tunnel arrive from 127.0.0.1, so 'local' cannot be trusted as a bypass."""

    COOKIE = "showui_token"
    OPEN_PATHS = {"/gradio_api/startup-events"}     # Gradio's own launch() self-check calls this without headers

    async def dispatch(self, request: Request, call_next):
        if not API_TOKEN or request.url.path in self.OPEN_PATHS:
            return await call_next(request)
        want = API_TOKEN.encode()
        auth = request.headers.get("authorization", "")
        bearer = auth[7:] if auth.lower().startswith("bearer ") else ""
        cookie = request.cookies.get(self.COOKIE, "")
        query = request.query_params.get("token", "")
        if any(v and hmac.compare_digest(v.encode(), want) for v in (bearer, cookie)):
            return await call_next(request)
        if query and hmac.compare_digest(query.encode(), want):
            resp = await call_next(request)
            resp.set_cookie(self.COOKIE, API_TOKEN, httponly=True, secure=True, samesite="strict")
            return resp
        return JSONResponse({"detail": "unauthorized"}, status_code=401)


def build(controller: RpaController, screenshot_fn: Callable[[], "Image.Image"], version: str = "1"):
    import asyncio
    from computer_use_demo.tools.fix_action import compute_hash

    async def health(request: Request):
        return JSONResponse({"api": 1, "version": version, "busy": controller.current is not None,
                             "active_run": controller.active_run()})

    async def screenshot(request: Request):
        q = int(request.query_params.get("quality", "80"))
        def grab():
            img = screenshot_fn()
            buf = io.BytesIO()
            img.save(buf, format="WEBP", quality=q)
            return buf.getvalue(), str(compute_hash(img))
        data, dh = await asyncio.to_thread(grab)
        return Response(data, media_type="image/webp", headers={"X-Dhash": dh, "Cache-Control": "no-store"})

    async def dhash(request: Request):
        return JSONResponse({"dhash": await asyncio.to_thread(controller.dhash_fn)})

    async def attach(request: Request):
        body = await request.json()
        try:
            fence, steps = await asyncio.to_thread(controller.attach, request.path_params["run_id"],
                                                   body.get("owner", ""), body.get("keys"))
        except BusyError as e:
            return JSONResponse({"detail": "busy", "active_run": str(e)}, status_code=423)
        return JSONResponse({"fence": fence, "steps": steps})

    async def step_post(request: Request):
        body = await request.json()
        try:
            st = await asyncio.to_thread(controller.submit, request.path_params["run_id"], request.path_params["key"],
                                         int(body["fence"]), body["task"])
        except FenceError as e:
            return JSONResponse({"detail": str(e)}, status_code=409)
        except NeedAttachError as e:
            return JSONResponse({"detail": str(e)}, status_code=412)
        return JSONResponse({"status": st}, status_code=202)

    async def step_get(request: Request):
        wait = float(request.query_params.get("wait", "0"))
        out = await asyncio.to_thread(controller.get, request.path_params["run_id"], request.path_params["key"], wait)
        return JSONResponse(out)

    async def release(request: Request):
        body = await request.json()
        try:
            await asyncio.to_thread(controller.release, request.path_params["run_id"], int(body["fence"]))
        except FenceError as e:
            return JSONResponse({"detail": str(e)}, status_code=409)
        return JSONResponse({"ok": True})

    routes = [
        Route("/rpa/v1/health", health, methods=["GET"]),
        Route("/rpa/v1/screenshot", screenshot, methods=["GET"]),
        Route("/rpa/v1/dhash", dhash, methods=["GET"]),
        Route("/rpa/v1/runs/{run_id}/attach", attach, methods=["POST"]),
        Route("/rpa/v1/runs/{run_id}/steps/{key:path}", step_post, methods=["POST"]),
        Route("/rpa/v1/runs/{run_id}/steps/{key:path}", step_get, methods=["GET"]),
        Route("/rpa/v1/runs/{run_id}/release", release, methods=["POST"]),
    ]
    return {"routes": routes, "middleware": [Middleware(TokenAuthMiddleware)]}


def start_tmp_sweeper(folder: str = "./tmp/outputs", keep_s: float = float(os.getenv("RPA_TMP_KEEP_S", "21600")),
                      every_s: float = 3600):
    """Older code paths (non-Claude planners) still write screenshots to ./tmp/outputs; old installs have GBs there."""
    def loop():
        while True:
            try:
                cutoff = time.time() - keep_s
                n = 0
                if os.path.isdir(folder):
                    for name in os.listdir(folder):
                        p = os.path.join(folder, name)
                        if os.path.isfile(p) and os.path.getmtime(p) < cutoff:
                            os.remove(p); n += 1
                if n:
                    logger.info(f"[rpa-api] removed {n} old file(s) from {folder}")
            except Exception as e:
                logger.warning(f"[rpa-api] tmp sweep failed: {e}")
            time.sleep(every_s)
    threading.Thread(target=loop, name="rpa-tmp-sweeper", daemon=True).start()
