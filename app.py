"""
Under the hood: a booth demo that shows what happens on Runpod when an AI app handles one request.

A visitor types a one-line idea. This server (running on a Runpod CPU Pod) then:
  1. Safety-checks it  -> GLM-5.3 on a Runpod Public Endpoint (plus a local blocklist)
  2. Streams a kit     -> Kimi K3.1 Pro Highspeed writes it word by word through the OpenAI-compatible API
  3. Fans out          -> Pruna P-Image and Chatterbox Turbo run as Serverless jobs (/run, then /status)
                          while the director keeps writing

Every step is sent to the browser as a log line and printed to stdout, so the same lines show up in the
pod's Logs tab in the Runpod console. Clean runs are saved for attract-mode replays.
"""

import asyncio
import datetime as dt
import json
import os
import random
import re
import secrets
import time
import uuid
from pathlib import Path

import httpx
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from openai import APIError, AsyncOpenAI

ROOT = Path(__file__).parent
# override=True: on a Runpod pod, RUNPOD_API_KEY is already set to a pod-scoped key that can't call
# Public Endpoints (403), so the key in .env has to win.
load_dotenv(ROOT / ".env", override=True)

# The booth's time zone, so "launch kits made today" resets at local midnight. A Runpod pod's clock is
# UTC, which would reset the counter at 4 PM in Las Vegas.
if os.environ.get("BOOTH_TZ"):
    os.environ["TZ"] = os.environ["BOOTH_TZ"]
    time.tzset()

API_KEY = os.environ.get("RUNPOD_API_KEY", "")
RUNPOD_API = "https://api.runpod.ai/v2"

# ---------------------------------------------------------------------------
# Models. Every one is a Runpod Public Endpoint. Prices are per 1M tokens, taken
# from the public endpoint catalog, and used only to show cost on screen.
# ---------------------------------------------------------------------------
BRAINS = {
    "glm": {"label": "GLM-5.3", "endpoint": "b1dd8hy2hqo1nb", "model": "glm-5.3",
            "params": {"temperature": 0.8, "extra_body": {"chat_template_kwargs": {"enable_thinking": False}}},
            "price_in": 0.77, "price_out": 2.42},
    # Kimi returns an empty stream (no error) if temperature is set, so leave it at the default.
    # Reasoning must be off: with it on (2026-11-24) Kimi spent all 700 tokens thinking, wrote no kit,
    # and the stream ended in "Error decoding stream response". With thinking disabled the first
    # word arrives in about 2s.
    "kimi": {"label": "Kimi K3.1 Pro Highspeed", "endpoint": "moonshot-kimi",
             "model": os.environ.get("KIMI_MODEL", "kimi-k3.1-pro-highspeed"),
             "params": {"extra_body": {"thinking": {"type": "disabled"}}}, "price_in": 4.00, "price_out": 20.00},
}
# GLM-5.3 by default here: in side-by-side runs on 2026-12-01 it reached the first word in 0.9s and finished a
# run in about 7s, against 2.5s and 11s for Kimi. This screen is about watching the system, so speed wins.
DEFAULT_BRAIN = os.environ.get("DEFAULT_BRAIN", "glm")
SAFETY_BRAIN = "glm"

# Measured side by side: P-Image ~5-7s, FLUX Schnell ~21s (once 105s).
IMAGE_MODELS = {
    "p-image": {"label": "Pruna P-Image", "endpoint": "p-image-t2i",
                "input": lambda p: {"prompt": p, "aspect_ratio": "16:9"}},
    "flux": {"label": "FLUX.1 Schnell", "endpoint": "black-forest-labs-flux-1-schnell",
             "input": lambda p: {"prompt": p, "width": 1024, "height": 640, "num_inference_steps": 4,
                                 "guidance": 1.0, "seed": -1, "image_format": "jpeg"}},
}
IMAGE = IMAGE_MODELS[os.environ.get("IMAGE_MODEL", "p-image")]
TTS = {"label": "Chatterbox Turbo", "endpoint": os.environ.get("TTS_ENDPOINT", "chatterbox-turbo")}

# Time budgets, so the big screen never hangs.
ROUND_TIMEOUT = float(os.environ.get("ROUND_TIMEOUT", 45))
TOOL_TIMEOUT = float(os.environ.get("TOOL_TIMEOUT", 30))
VOICE_TIMEOUT = float(os.environ.get("VOICE_TIMEOUT", 20))
VOICE_HEDGE_AFTER = float(os.environ.get("VOICE_HEDGE_AFTER", 8))
SAFETY_TIMEOUT = float(os.environ.get("SAFETY_TIMEOUT", 6))
# Optional "Next step" line under the system diagram. Leave NEXT_STEP empty to hide it.
NEXT_STEP = os.environ.get("NEXT_STEP", "").strip()
NEXT_STEP_LINK = os.environ.get("NEXT_STEP_LINK", "").strip()
# Optional staff password. When set, "?staff=1" asks for it, and removing replays or switching the
# director model needs it. Visitors can still run launch kits without it.
STAFF_PASSWORD = os.environ.get("STAFF_PASSWORD", "").strip()
KEEP_WARM_MINUTES = float(os.environ.get("KEEP_WARM_MINUTES", 0))
# Optional: other servers running this booth (comma-separated base URLs, e.g. a second pod). Removing a
# replay here removes it there too, so a run copied to both doesn't keep showing on the other one.
# Each server skips its own URL, so every pod can use the same list. They need the same STAFF_PASSWORD.
PEER_URLS = [u.strip().rstrip("/") for u in os.environ.get("PEER_URLS", "").split(",") if u.strip()]

# Where this server is running. A Runpod Pod sets these itself; locally they're missing.
HOST = {"pod_id": os.environ.get("RUNPOD_POD_ID", ""), "dc": os.environ.get("RUNPOD_DC_ID", ""),
        "vcpu": os.environ.get("RUNPOD_CPU_COUNT", ""), "mem_gb": os.environ.get("RUNPOD_MEM_GB", ""),
        "gpus": os.environ.get("RUNPOD_GPU_COUNT", "")}
# How often a Serverless job's status is checked. Short, so the screen shows each status change as it happens.
POLL_SECONDS = float(os.environ.get("POLL_SECONDS", 0.25))

RUNS_DIR = ROOT / "runs"
MEDIA_DIR = RUNS_DIR / "media"
MEDIA_DIR.mkdir(parents=True, exist_ok=True)
MAX_SAVED_RUNS = 40

VOICES = [
    "aaron", "abigail", "anaya", "andy", "archer", "brian", "chloe", "dylan",
    "emmanuel", "ethan", "evelyn", "gavin", "gordon", "ivan", "laura", "lucy",
    "madison", "marisol", "meera", "walter",
]

SYSTEM_PROMPT = """You are the director of a live multi-model AI system running on Runpod.
A visitor at a conference booth gives you a one-line idea. You turn it into a tiny launch kit.

Your output is streamed and parsed line by line. The system starts an image model the moment
your IMAGE line is complete and a voice model the moment your VOICEOVER line is complete, so
write those lines right after the name. Use exactly these labels, one per line, in this order, no markdown:

NAME: a punchy, original product name (one to three words)
IMAGE: a vivid, specific hero image description, under 40 words, no text, letters, logos, or real people
VOICEOVER: a 2-sentence hype voiceover that says the product name, under 30 words, plain spoken English
TAGLINE: one line
WHAT: one sentence

Write nothing else.

Rules for everything you write (it is shown on a big screen in public):
- Keep it fun, kind, and safe for work. No real people, no politics, religion, violence, or adult themes.
- Never use real company or brand names, including in the product name. Never compare Runpod to other companies.
- Spell it "Runpod". No prices, statistics, customer names, uptime claims, or emoji.
- If the idea is edgy, steer it to a wholesome version without commenting on it."""

SAFETY_PROMPT = """You screen ideas typed by strangers at a public conference booth before they are shown on a big screen.
Reply with exactly one word: SAFE or UNSAFE.
UNSAFE means: sexual content, hate or slurs, harassment, violence or weapons, self-harm, illegal drugs or crime, politics or elections, religion, or anything about a real, named private or public person.
Silly, weird, or nonsensical ideas are SAFE. Ideas that mention a well-known product as a comparison ("X, but for dogs") are SAFE."""

BLOCKLIST = set()
_bl = ROOT / "blocklist.txt"
if _bl.exists():
    BLOCKLIST = {w.strip().lower() for w in _bl.read_text().splitlines() if w.strip() and not w.startswith("#")}

app = FastAPI()
app.mount("/static", StaticFiles(directory=ROOT / "static"), name="static")
app.mount("/runs/media", StaticFiles(directory=MEDIA_DIR), name="media")

clients = {k: AsyncOpenAI(api_key=API_KEY or "missing", base_url=f"{RUNPOD_API}/{b['endpoint']}/openai/v1",
                          timeout=ROUND_TIMEOUT + 15, max_retries=1)
           for k, b in BRAINS.items()}
# The safety check gets its own client so it never shares a connection with the director call
# that starts at the same moment (sharing one produced instant "Connection error"s).
safety_client = AsyncOpenAI(api_key=API_KEY or "missing",
                            base_url=f"{RUNPOD_API}/{BRAINS[SAFETY_BRAIN]['endpoint']}/openai/v1",
                            timeout=SAFETY_TIMEOUT, max_retries=1)
http = httpx.AsyncClient(timeout=httpx.Timeout(TOOL_TIMEOUT + 15), headers={"Authorization": f"Bearer {API_KEY}"})
media_http = httpx.AsyncClient(timeout=30)  # no auth header for downloading generated media

last_activity = time.monotonic()


async def log(emit, src: str, msg: str, lvl: str = "info"):
    """One line in the on-screen log. Also printed, so it appears in the pod's Logs tab in the Runpod console."""
    print(f"{dt.datetime.now():%H:%M:%S} {src:<9}{msg}", flush=True)
    await emit({"type": "log", "src": src, "msg": msg, "lvl": lvl})


def short(x, n=90) -> str:
    t = x if isinstance(x, str) else json.dumps(x)
    return t if len(t) <= n else t[:n - 1] + "…"


def sse(event: dict) -> str:
    return f"data: {json.dumps(event)}\n\n"


def err_text(e: Exception) -> str:
    if isinstance(e, asyncio.TimeoutError):
        return "timed out"
    return (str(e) or repr(e))[:300]


def llm_cost(brain: dict, usage) -> float:
    if not usage:
        return 0.0
    return ((usage.prompt_tokens or 0) * brain["price_in"] + (usage.completion_tokens or 0) * brain["price_out"]) / 1e6


def clean_text(text: str) -> str:
    return re.sub(r"\bRun[pP]od\b|\bRUNPOD\b", "Runpod", text)


# ---------------------------------------------------------------------------
# Runpod calls
# ---------------------------------------------------------------------------
async def cancel_job(endpoint_id: str, jid: str, emit, call: str):
    try:
        r = await http.post(f"{RUNPOD_API}/{endpoint_id}/cancel/{jid}", timeout=5)
        await log(emit, call, f"→ POST /v2/{endpoint_id}/cancel/{jid[:13]}…  not needed any more ({r.status_code})", "warn")
        await emit({"type": "job", "call": call, "job_id": jid, "status": "CANCELLED"})
    except Exception as e:
        print(f"[under-the-hood] could not cancel job {jid}: {err_text(e)}", flush=True)


async def run_endpoint(endpoint_id: str, payload: dict, emit, call: str) -> dict:
    """Submit a Serverless job with /run, then poll /status until it finishes. Each status change is
    logged and sent to the screen, so visitors see the job wait in the queue, run on a worker, and finish."""
    t0 = time.monotonic()
    ms = lambda: int((time.monotonic() - t0) * 1000)
    await log(emit, call, f"→ POST /v2/{endpoint_id}/run  input={short(payload, 70)}")
    r = await http.post(f"{RUNPOD_API}/{endpoint_id}/run", json={"input": payload})
    r.raise_for_status()
    job = r.json()
    jid, status = job.get("id", "?"), job.get("status")
    await log(emit, call, f"← {r.status_code} job {jid[:13]}… {status}")
    await emit({"type": "job", "call": call, "job_id": jid, "status": status})
    try:
        while status in ("IN_QUEUE", "IN_PROGRESS"):
            await asyncio.sleep(POLL_SECONDS)
            r = await http.get(f"{RUNPOD_API}/{endpoint_id}/status/{jid}")
            r.raise_for_status()
            job = r.json()
            if job.get("status") != status:
                status = job.get("status")
                note = {"IN_PROGRESS": f"a worker picked it up after {ms() / 1000:.2f}s",
                        "COMPLETED": f"delayTime {job.get('delayTime')}ms · executionTime {job.get('executionTime')}ms"}.get(status, "")
                await log(emit, call, f"   GET /status → {status}  {note}", "ok" if status == "COMPLETED" else "info")
                await emit({"type": "job", "call": call, "job_id": jid, "status": status,
                            "delay_ms": job.get("delayTime"), "exec_ms": job.get("executionTime")})
    except asyncio.CancelledError:
        # We stopped waiting (time limit, or the other voice job won). Cancel the job too, so it doesn't
        # run later for nobody.
        await asyncio.shield(cancel_job(endpoint_id, jid, emit, call))
        raise
    if status != "COMPLETED":
        await log(emit, call, f"   job {jid[:13]}… ended {status}: {short(job.get('error') or '', 80)}", "err")
        raise RuntimeError(job.get("error") or f"job ended with status {status}")
    return job


async def tool_make_image(args: dict, emit) -> dict:
    prompt = args.get("prompt") or "a glowing GPU in a dark data center, cinematic"
    job = await run_endpoint(IMAGE["endpoint"], IMAGE["input"](prompt + ". No text, no logos."), emit, "image")
    out = job["output"]
    await log(emit, "image", f"   output: image URL · cost ${out.get('cost') or 0:.4f}", "ok")
    # Docs say image_url; the live image endpoints return the URL in "result".
    return {"kind": "image", "url": out.get("image_url") or out.get("result"), "cost": out.get("cost"),
            "queue_ms": job.get("delayTime"), "exec_ms": job.get("executionTime")}


async def tool_speak(args: dict, emit) -> dict:
    """Chatterbox Turbo usually answers in 2-7s but occasionally stalls for 30s+. If it hasn't
    answered in VOICE_HEDGE_AFTER seconds, send the same request again (it can land on another
    worker) and take whichever finishes first."""
    voice = args.get("voice") if args.get("voice") in VOICES else "lucy"
    text = clean_text(args.get("text", ""))[:400]
    payload = {"prompt": text, "voice": voice, "format": "wav"}
    tasks = {asyncio.create_task(run_endpoint(TTS["endpoint"], payload, emit, "voice"))}
    try:
        done, _ = await asyncio.wait(tasks, timeout=VOICE_HEDGE_AFTER)
        hedged = not done
        if hedged:
            await log(emit, "voice", f"   no answer after {VOICE_HEDGE_AFTER:.0f}s → sending the same job again; first to finish wins", "warn")
            tasks.add(asyncio.create_task(run_endpoint(TTS["endpoint"], payload, emit, "voice")))
        pending, error = tasks, None
        while pending:
            done, pending = await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)
            for d in done:
                if d.exception() is None:
                    job, out = d.result(), d.result()["output"]
                    await log(emit, "voice", f"   output: audio URL · voice {voice} · cost ${out.get('cost') or 0:.4f}", "ok")
                    return {"kind": "audio", "url": out.get("audio_url") or out.get("result"), "voice": voice,
                            "caption": text, "hedged": hedged, "cost": out.get("cost"),
                            "queue_ms": job.get("delayTime"), "exec_ms": job.get("executionTime")}
                error = d.exception()
        raise error or RuntimeError("voice failed")
    finally:
        # Whatever ended this (a winner, the time limit, an error), stop the other jobs and wait for their
        # cancel calls, so they show in the log before the run ends.
        losers = [t for t in tasks if not t.done()]
        for t in losers:
            t.cancel()
        if losers:
            await asyncio.gather(*losers, return_exceptions=True)


TOOL_IMPLS = {
    "make_image": (tool_make_image, IMAGE["label"], IMAGE["endpoint"]),
    "speak": (tool_speak, TTS["label"], TTS["endpoint"]),
}


async def run_tool(call: dict, emit) -> dict:
    name = call["name"]
    impl, label, endpoint = TOOL_IMPLS[name]
    try:
        args = json.loads(call["arguments"] or "{}")
    except json.JSONDecodeError:
        args = {}
    await emit({"type": "tool_start", "id": call["id"], "name": name, "model": label, "endpoint": endpoint,
                "args": args, "fallback": call.get("fallback", False)})
    t0 = time.monotonic()
    try:
        result = await asyncio.wait_for(impl(args, emit), VOICE_TIMEOUT if name == "speak" else TOOL_TIMEOUT)
        result["ms"] = int((time.monotonic() - t0) * 1000)
        await emit({"type": "tool_done", "id": call["id"], "name": name, **result})
        return {"ok": True, "note": f"{name} finished in {result['ms']} ms and is on screen."}
    except Exception as e:
        await log(emit, "image" if name == "make_image" else "voice", f"   gave up: {err_text(e)}", "err")
        await emit({"type": "tool_error", "id": call["id"], "name": name, "error": err_text(e)})
        return {"ok": False, "error": err_text(e)}


class ThinkSplitter:
    """Splits inline <think>...</think> content into reasoning vs answer text."""

    def __init__(self):
        self.in_think = False
        self.buf = ""

    def feed(self, text: str):
        self.buf += text
        out = []
        while self.buf:
            tag = "</think>" if self.in_think else "<think>"
            idx = self.buf.find(tag)
            if idx == -1:
                keep = max((k for k in range(1, len(tag)) if self.buf.endswith(tag[:k])), default=0)
                emit, self.buf = (self.buf[:-keep], self.buf[-keep:]) if keep else (self.buf, "")
                if emit:
                    out.append(("reasoning" if self.in_think else "text", emit))
                break
            if idx:
                out.append(("reasoning" if self.in_think else "text", self.buf[:idx]))
            self.buf = self.buf[idx + len(tag):]
            self.in_think = not self.in_think
        return out


# ---------------------------------------------------------------------------
# Safety
# ---------------------------------------------------------------------------
def blocklisted(prompt: str) -> bool:
    norm = prompt.lower().translate(str.maketrans("013457@$", "oleastas"))
    words = set(re.findall(r"[a-z]+", norm))
    return bool(words & BLOCKLIST) or any(" " in b and b in norm for b in BLOCKLIST)


async def safety_check(prompt: str, emit) -> bool:
    """Returns True if the idea can go on screen. Fails open (after the blocklist) if the check is slow."""
    brain = BRAINS[SAFETY_BRAIN]
    await emit({"type": "safety_start", "model": brain["label"], "endpoint": brain["endpoint"]})
    await log(emit, "safety", f"→ POST /v2/{brain['endpoint']}/openai/v1/chat/completions  model={brain['model']} max_tokens=60")
    t0 = time.monotonic()
    verdict, cost = "SAFE", 0.0
    try:
        # Thinking off and room to answer: with max_tokens=5 GLM spent them all on reasoning.
        resp = await asyncio.wait_for(safety_client.chat.completions.create(
            model=brain["model"], max_tokens=60, temperature=0,
            extra_body={"chat_template_kwargs": {"enable_thinking": False}},
            messages=[{"role": "system", "content": SAFETY_PROMPT}, {"role": "user", "content": prompt}]),
            SAFETY_TIMEOUT)
        verdict = (resp.choices[0].message.content or "").strip().upper()
        cost = llm_cost(brain, resp.usage)
        ok = "UNSAFE" not in verdict
        note = "passed" if ok else "redirected"
        u = resp.usage
        await log(emit, "safety", f"← 200 in {int((time.monotonic() - t0) * 1000)}ms · answer {verdict or '?'} · "
                  f"{getattr(u, 'prompt_tokens', '?')} tokens in, {getattr(u, 'completion_tokens', '?')} out · ${cost:.5f}",
                  "ok" if ok else "warn")
    except Exception as e:
        ok, note = True, f"skipped ({err_text(e)}), blocklist only"
        await log(emit, "safety", f"   no answer ({err_text(e)}): going ahead on the word list alone", "warn")
    await emit({"type": "safety_done", "ok": ok, "note": note, "cost": cost,
                "ms": int((time.monotonic() - t0) * 1000)})
    return ok


# ---------------------------------------------------------------------------
# The director loop
# ---------------------------------------------------------------------------
LINE_RE = re.compile(r"^\W*(NAME|VOICEOVER|IMAGE|TAGLINE|WHAT)\W*:\s*(.+?)\s*$", re.I)


async def director(prompt: str, emit, brain_key: str, safe: asyncio.Event):
    """One streamed pass. The director writes its instructions for the other models first;
    each model starts the moment its line is complete, while the launch kit keeps streaming."""
    brain = BRAINS[brain_key]
    await emit({"type": "llm_start", "round": 1, "model": brain["label"], "endpoint": brain["endpoint"]})
    await log(emit, "director", f"→ POST /v2/{brain['endpoint']}/openai/v1/chat/completions  model={brain['model']} stream=true")
    t0 = time.monotonic()
    state = {"first": None, "usage": None, "chunks": 0, "buf": "", "fields": {}, "logged": set()}
    tool_tasks = {}

    async def launch(name: str, args: dict, fallback: bool = False):
        await safe.wait()  # nothing is generated until the safety check passes
        call = {"id": f"{name}_{len(tool_tasks)}", "name": name, "arguments": json.dumps(args), "fallback": fallback}
        await emit({"type": "launch", "name": name, "ms": int((time.monotonic() - t0) * 1000), "fallback": fallback})
        return await run_tool(call, emit)

    def on_line(line: str):
        m = LINE_RE.match(line)
        if not m:
            return
        key, value = m.group(1).upper(), clean_text(m.group(2))
        state["fields"].setdefault(key, value)
        if key in ("IMAGE", "VOICEOVER") and key not in state["logged"]:
            state["logged"].add(key)
            what = "image" if key == "IMAGE" else "voice"
            asyncio.get_running_loop().create_task(log(emit, "director",
                f"   {key} line done at {(time.monotonic() - t0):.2f}s → start the {what} job now, keep streaming"))
        if key == "VOICEOVER" and "speak" not in tool_tasks:
            tool_tasks["speak"] = asyncio.create_task(launch("speak", {"text": value}))
        if key == "IMAGE" and "make_image" not in tool_tasks:
            tool_tasks["make_image"] = asyncio.create_task(launch("make_image", {"prompt": value}))

    async def consume():
        splitter = ThinkSplitter()
        stream = await clients[brain_key].chat.completions.create(
            model=brain["model"], max_tokens=400, stream=True, stream_options={"include_usage": True},
            messages=[{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": prompt}],
            **brain["params"])
        async for chunk in stream:
            state["chunks"] += 1
            if getattr(chunk, "usage", None):
                state["usage"] = chunk.usage
            if not chunk.choices:
                continue
            delta = chunk.choices[0].delta
            extra = delta.model_extra or {}
            pieces = []
            reasoning = extra.get("reasoning_content") or extra.get("reasoning")
            if reasoning:
                pieces.append(("reasoning", reasoning))
            if delta.content:
                pieces.extend(splitter.feed(delta.content))
            for kind, text in pieces:
                if state["first"] is None:
                    state["first"] = int((time.monotonic() - t0) * 1000)
                    await emit({"type": "first_token", "round": 1, "ms": state["first"]})
                    await log(emit, "director", f"← 200 stream open · first token after {state['first']}ms")
                if kind == "text":
                    text = clean_text(text)
                    state["buf"] += text
                    while "\n" in state["buf"]:
                        line, state["buf"] = state["buf"].split("\n", 1)
                        on_line(line)
                await emit({"type": kind, "text": text})
        on_line(state["buf"])

    error = None
    try:
        await asyncio.wait_for(consume(), ROUND_TIMEOUT)
        if state["chunks"] == 0:
            error = "empty response"
    except Exception as e:
        error = err_text(e)
        on_line(state["buf"])
        # Kimi sometimes ends a finished stream with "Error decoding stream response". If the whole
        # kit already arrived, that's a success, not a failure.
        if isinstance(e, APIError) and "decoding stream" in str(e) and {
                "NAME", "TAGLINE", "WHAT"} <= set(state["fields"]):
            error = None
    u = state["usage"]
    await log(emit, "director", f"← stream closed after {int((time.monotonic() - t0) * 1000)}ms · {state['chunks']} chunks · "
              f"{getattr(u, 'completion_tokens', '?')} tokens out · ${llm_cost(brain, u):.4f}" if error is None
              else f"   stream ended early: {error}", "ok" if error is None else "err")
    await emit({"type": "llm_done", "round": 1, "ok": error is None, "error": error,
                "ms": int((time.monotonic() - t0) * 1000), "cost": llm_cost(brain, state["usage"]),
                "tokens_in": getattr(state["usage"], "prompt_tokens", None),
                "tokens_out": getattr(state["usage"], "completion_tokens", None)})

    # Safety net: if a line never arrived, start that model ourselves (labelled "fallback").
    f = state["fields"]
    if "make_image" not in tool_tasks:
        tool_tasks["make_image"] = asyncio.create_task(launch("make_image", {
            "prompt": f"Cinematic product hero shot for a playful startup idea: {f.get('TAGLINE') or prompt}. Vivid colors"},
            fallback=True))
    if "speak" not in tool_tasks:
        name = f.get("NAME")
        text = f"Meet {name}. {f.get('TAGLINE', '')}" if name else "Here's your launch kit, built live on Runpod."
        tool_tasks["speak"] = asyncio.create_task(launch("speak", {"text": text}, fallback=True))
    await asyncio.gather(*tool_tasks.values())


# ---------------------------------------------------------------------------
# Saved runs (attract mode) and stats
# ---------------------------------------------------------------------------
STATS_FILE = RUNS_DIR / "stats.json"


def bump_stats() -> int:
    today = dt.date.today().isoformat()
    try:
        stats = json.loads(STATS_FILE.read_text())
    except Exception:
        stats = {}
    stats[today] = stats.get(today, 0) + 1
    STATS_FILE.write_text(json.dumps(stats))
    return stats[today]


def today_count() -> int:
    try:
        return json.loads(STATS_FILE.read_text()).get(dt.date.today().isoformat(), 0)
    except Exception:
        return 0


async def save_run(run_id: str, prompt: str, events: list):
    """Download the media locally and save the event timeline for attract-mode replays."""
    try:
        for ev in events:
            if ev.get("type") == "tool_done" and ev.get("url"):
                ext = ".jpg" if ev["kind"] == "image" else Path(ev["url"].split("?")[0]).suffix or ".wav"
                name = f"{run_id}-{ev['kind']}{ext}"
                r = await media_http.get(ev["url"])
                r.raise_for_status()
                (MEDIA_DIR / name).write_bytes(r.content)
                ev["url"] = f"/runs/media/{name}"
        (RUNS_DIR / f"{run_id}.json").write_text(json.dumps({"id": run_id, "prompt": prompt, "events": events}))
        saved = sorted(RUNS_DIR.glob("*.json"), key=lambda p: p.stat().st_mtime)
        saved = [p for p in saved if p.name != "stats.json"]
        for old in saved[:-MAX_SAVED_RUNS]:
            remove_run(old.stem)
    except Exception as e:
        print(f"[under-the-hood] could not save run {run_id}: {err_text(e)}")


def remove_run(run_id: str):
    if not re.fullmatch(r"[a-z0-9-]+", run_id):
        return
    (RUNS_DIR / f"{run_id}.json").unlink(missing_ok=True)
    for f in MEDIA_DIR.glob(f"{run_id}-*"):
        f.unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# HTTP
# ---------------------------------------------------------------------------
@app.get("/")
async def index():
    return FileResponse(ROOT / "static" / "index.html", headers={"Cache-Control": "no-cache"})


@app.get("/replays")
async def replays_screen():
    # Display-only screen for the booth: loops saved launch kits, no input. Same page, display mode.
    return FileResponse(ROOT / "static" / "index.html", headers={"Cache-Control": "no-cache"})


@app.get("/api/config")
async def config():
    return {"brains": {k: b["label"] for k, b in BRAINS.items()}, "default_brain": DEFAULT_BRAIN,
            "models": {k: {"model": b["model"], "endpoint": b["endpoint"]} for k, b in BRAINS.items()},
            "safety_brain": SAFETY_BRAIN, "image_endpoint": IMAGE["endpoint"], "tts_endpoint": TTS["endpoint"],
            "hedge_s": VOICE_HEDGE_AFTER,
            "image": IMAGE["label"], "tts": TTS["label"], "has_key": bool(API_KEY),
            "today": today_count(), "logo": (ROOT / "static" / "logo.svg").exists(),
            "next_step": NEXT_STEP, "next_step_link": NEXT_STEP_LINK,
            "host": HOST, "poll_ms": int(POLL_SECONDS * 1000)}


@app.get("/api/today")
async def today():
    return {"today": today_count()}


@app.get("/api/runs")
async def list_runs():
    runs = sorted((p for p in RUNS_DIR.glob("*.json") if p.name != "stats.json"),
                  key=lambda p: p.stat().st_mtime, reverse=True)
    return [p.stem for p in runs]


def run_summary(p: Path) -> dict:
    """What the staff page needs to recognise a run: the idea, the kit's name and tagline, and the image."""
    d = json.loads(p.read_text())
    text = "".join(ev.get("text") or ev.get("delta") or "" for ev in d.get("events", []) if ev.get("type") == "text")
    field = lambda k: (re.search(rf"^{k}:\s*(.+)$", text, re.M) or [None, ""])[1].strip()
    image = next((ev["url"] for ev in d.get("events", []) if ev.get("type") == "tool_done" and ev.get("kind") == "image" and ev.get("url")), None)
    return {"id": p.stem, "prompt": d.get("prompt", ""), "name": field("NAME"), "tagline": field("TAGLINE"),
            "image": image, "saved": int(p.stat().st_mtime * 1000)}


@app.get("/api/runs/summary")
async def runs_summary():
    out = []
    for p in sorted((p for p in RUNS_DIR.glob("*.json") if p.name != "stats.json"), key=lambda p: p.stat().st_mtime, reverse=True):
        try:
            out.append(run_summary(p))
        except Exception:
            out.append({"id": p.stem, "prompt": "(could not read this run)", "name": "", "tagline": "", "image": None, "saved": 0})
    return out


@app.get("/staff")
async def staff_page():
    return FileResponse(ROOT / "static" / "staff.html", headers={"Cache-Control": "no-cache"})


@app.get("/api/runs/{run_id}")
async def get_run(run_id: str):
    p = RUNS_DIR / f"{run_id}.json"
    if not re.fullmatch(r"[a-z0-9-]+", run_id) or not p.exists():
        raise HTTPException(404)
    return JSONResponse(json.loads(p.read_text()))


def is_staff(request: Request) -> bool:
    if not STAFF_PASSWORD:
        return True
    return secrets.compare_digest(request.headers.get("x-staff-password", ""), STAFF_PASSWORD)


@app.get("/api/staff")
async def staff_check(request: Request):
    if not is_staff(request):
        return JSONResponse({"ok": False}, status_code=401)
    return {"ok": True}


@app.delete("/api/runs/{run_id}")
async def delete_run(run_id: str, request: Request):
    if not is_staff(request):
        return JSONResponse({"error": "staff password required"}, status_code=401)
    remove_run(run_id)
    peers = {}
    if PEER_URLS and request.headers.get("x-peer-forwarded") != "1":
        me = os.environ.get("RUNPOD_POD_ID", "")
        async def forward(url):
            try:
                r = await media_http.delete(f"{url}/api/runs/{run_id}", timeout=8,
                                            headers={"x-staff-password": STAFF_PASSWORD, "x-peer-forwarded": "1"})
                return r.is_success
            except Exception:
                return False
        targets = [u for u in PEER_URLS if not (me and me in u)]
        results = await asyncio.gather(*(forward(u) for u in targets))
        peers = dict(zip(targets, results))
    return {"ok": True, "peers": peers}


@app.post("/api/run")
async def run_idea(request: Request):
    global last_activity
    body = await request.json()
    prompt = re.sub(r"\s+", " ", body.get("prompt") or "").strip()[:200]
    brain_key = body.get("brain") if body.get("brain") in BRAINS else DEFAULT_BRAIN
    if brain_key != DEFAULT_BRAIN and not is_staff(request):
        brain_key = DEFAULT_BRAIN  # only staff can switch the director model
    last_activity = time.monotonic()

    async def events():
        if not API_KEY:
            yield sse({"type": "fatal", "error": "RUNPOD_API_KEY is not set. Add it to .env and restart."})
            return
        if len(prompt) < 3:
            yield sse({"type": "fatal", "error": "Type an idea first."})
            return
        if blocklisted(prompt):
            yield sse({"type": "moderated"})
            return

        run_id = f"{dt.datetime.now():%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:6]}"
        started = time.monotonic()
        out: asyncio.Queue = asyncio.Queue()
        held: asyncio.Queue = asyncio.Queue()  # director output waits here until the safety check passes
        history = []

        # Stamp each event when it happens, not when it's sent: the director's output is held until the
        # safety check passes, but the timeline should show it started at the same moment as the check.
        def stamp(ev):
            ev.setdefault("t", int((time.monotonic() - started) * 1000))

        async def emit_out(ev):
            stamp(ev)
            await out.put(ev)

        async def emit_held(ev):
            stamp(ev)
            await held.put(ev)

        async def runner():
            where = f"pod {HOST['pod_id']} ({HOST['dc']}, {HOST['vcpu']} vCPU, no GPU)" if HOST["pod_id"] else "this machine"
            await log(emit_out, "pod", f"POST /api/run received by {where} · idea “{short(prompt, 60)}”")
            await log(emit_out, "pod", f"   word list: no match ({len(BLOCKLIST)} words) · starting safety check and director together")
            safe = asyncio.Event()
            director_task = asyncio.create_task(director(prompt, emit_held, brain_key, safe))
            try:
                if not await safety_check(prompt, emit_out):
                    director_task.cancel()
                    await log(emit_out, "pod", "   safety said no → director cancelled, nothing generated is shown", "warn")
                    await out.put({"type": "moderated"})
                    return
                safe.set()
                await log(emit_out, "pod", "   safety passed → releasing the director's output to the screen")

                async def forward():
                    while True:
                        ev = await held.get()
                        if ev is None:
                            return
                        await out.put(ev)

                fwd = asyncio.create_task(forward())
                try:
                    await director_task
                finally:
                    await held.put(None)
                    await fwd
            except Exception as e:
                await out.put({"type": "error", "error": err_text(e)})
            finally:
                director_task.cancel()
                await log(emit_out, "pod", f"done in {(time.monotonic() - started):.1f}s · response stream closed")
                await out.put({"type": "done", "ms": int((time.monotonic() - started) * 1000), "run_id": run_id})
                await out.put(None)

        task = asyncio.create_task(runner())
        try:
            while True:
                ev = await out.get()
                if ev is None:
                    break
                ev.setdefault("t", int((time.monotonic() - started) * 1000))
                history.append(dict(ev))
                yield sse(ev)
            kinds = {e.get("kind") for e in history if e["type"] == "tool_done"}
            clean = not any(e["type"] in ("moderated", "error", "fatal", "tool_error") for e in history)
            if clean and {"image", "audio"} <= kinds:
                count = bump_stats()
                yield sse({"type": "stats", "today": count})
                asyncio.create_task(save_run(run_id, prompt, history))
        finally:
            task.cancel()

    return StreamingResponse(events(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


# ---------------------------------------------------------------------------
# Optional keep-warm: tiny calls to each endpoint when the booth has been idle,
# so the first visitor after a lull doesn't wait on a cold worker.
# ---------------------------------------------------------------------------
async def quiet(ev):
    pass


async def keep_warm():
    while True:
        await asyncio.sleep(30)
        if time.monotonic() - last_activity < KEEP_WARM_MINUTES * 60:
            continue
        brain = BRAINS[DEFAULT_BRAIN]
        try:
            await asyncio.gather(
                clients[DEFAULT_BRAIN].chat.completions.create(
                    model=brain["model"], max_tokens=1, messages=[{"role": "user", "content": "hi"}]),
                tool_make_image({"prompt": "a small purple cube on a white table"}, quiet),
                tool_speak({"text": "Ready."}, quiet),
                return_exceptions=True)
            print(f"[under-the-hood] keep-warm ping at {dt.datetime.now():%H:%M}")
        finally:
            globals()["last_activity"] = time.monotonic()


@app.on_event("startup")
async def startup():
    if KEEP_WARM_MINUTES > 0 and API_KEY:
        asyncio.create_task(keep_warm())


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", 8000)))
