# Under the hood: one idea in, every step on Runpod, live

A kiosk demo for the Runpod booth, built from Relay. A visitor types a one-line startup idea and gets a product name, a tagline, an image, and a voiceover. Most of the screen shows what happened on Runpod to make them:

- **What's happening:** a step-by-step walkthrough in plain English. The current step expands to explain what Runpod is doing.
- **Timeline:** one lane per model, showing time spent waiting (striped) and running (solid), so you can see three models working at once.
- **Logs:** every request, job ID, status change, token count, and cost, as it happens. The server prints the same lines, so they also appear in the pod's **Logs** tab in the Runpod console.
- **The code:** the real calls from `app.py`, condensed, with the line that's running highlighted.
- **The host:** the header shows the pod serving the page (ID, data center, vCPUs), read from the pod's own environment.

| Step | Model | How it's called |
| --- | --- | --- |
| 1. Safety check | GLM-5.3 (plus a local word list) | Public Endpoint `b1dd8hy2hqo1nb`, OpenAI-compatible |
| 2. Director streams the kit | GLM-5.3 by default, or Kimi K3.1 Pro Highspeed | Public Endpoint, OpenAI-compatible, `stream=True` |
| 3a. Image, started mid-stream | Pruna P-Image | Serverless job: `/run`, then `/status` |
| 3b. Voice, started mid-stream | Chatterbox Turbo | Serverless job: `/run`, then `/status` |

A run takes about 7 to 12 seconds and costs about 1.2 cents (measured 2026-12-01).

## What the logs show

The image and voice calls use `/run`, which returns a job ID straight away, and then check `/status` every quarter second. That makes the job's life visible: `IN_QUEUE` while it waits for a worker, `IN_PROGRESS` once a worker picks it up, and `COMPLETED` with Runpod's own `delayTime` (time in the queue) and `executionTime` (time running). With a warm worker the queue time is around 20 ms; when a worker has to start, or the endpoint is busy, it can be several seconds. Both happened in testing, and the timeline makes the difference obvious.

If the server stops waiting for a job (the time limit passes, or the duplicate voice job loses the race), it cancels the job with `/cancel` so it doesn't run later for nobody, and the log says so.

## Run it

```bash
cd runpod-booth-under-the-hood
cp .env.example .env            # paste your RUNPOD_API_KEY
uv venv && uv pip install -r requirements.txt
.venv/bin/python app.py         # http://localhost:8000
```

It's laid out for a 1920×1080 booth display and also works on an iPad in landscape (the logs and code share a panel, with a toggle) and in portrait (one scrolling column, result first).

## Booth screens

- `/` is the kiosk: type an idea, or tap a suggestion and edit it, then tap "Run it".
- `/replays` is for a TV nobody touches: it loops saved runs with their real logs and timings. Replays are muted unless you add `?attractAudio=1`.
- After 60 seconds idle, the kiosk replays saved runs too. A finished live run stays up for 90 seconds first. `?idle=30000` and `?hold=60000` change those.

## Staff

Set `STAFF_PASSWORD` in `.env`. Then:

- `?staff=1` shows a small panel: switch the director model, start the replay loop, or remove the replay on screen.
- `/staff`, on your phone, lists every saved replay with search and a Remove button (tap twice to confirm).
- With two servers, set `PEER_URLS` to both addresses (the same list on each) so removing a replay on one removes it on the other.

## Safety

The screen is public, so every idea is checked by a word list (`blocklist.txt`, one word per line) and by GLM-5.3 before anything generated is shown. If the model check takes over 6 seconds, the run goes ahead on the word list alone, and the log says so.

## Settings

| Setting | Default | What it does |
| --- | --- | --- |
| `DEFAULT_BRAIN` | `glm` | Director model: `glm` or `kimi`. GLM-5.3 was about twice as fast on 2026-12-01. |
| `POLL_SECONDS` | `0.25` | How often a job's status is checked. |
| `VOICE_HEDGE_AFTER` | `8` | Send the voice job again if it hasn't answered in this many seconds. |
| `TOOL_TIMEOUT`, `VOICE_TIMEOUT` | `30`, `20` | Give up on a job (and cancel it) after this many seconds. |
| `BOOTH_TZ` | unset | Time zone for the "runs today" counter (pods run on UTC). |
| `KEEP_WARM_MINUTES` | `0` | Ping the models when idle this long, so the next visitor doesn't wait on a cold worker. |
| `NEXT_STEP` | unset | A call to action shown with the finished kit, e.g. `Already have GPU machines on AWS? Runpod Hybrid Cloud lets you orchestrate them with Runpod.` Leave unset to hide it. |
| `NEXT_STEP_LINK` | unset | Optional short link shown under `NEXT_STEP`. |

## The 30-second talk track

> "Type any idea. This page is a small Python server on a Runpod Pod, and it doesn't run any models itself. Watch the left side: it calls a safety model and a writing model on Runpod Public Endpoints, and the moment the writer finishes the image brief, the server sends an image job to Serverless while the text keeps streaming. On the timeline, striped is waiting for a worker and solid is running. Those log lines are the same ones you'd see in the Runpod console. Four model calls, about a cent, and no GPUs deployed."

For visitors who already run GPUs on AWS, close with the next step on screen:

> "If you already have GPU machines on AWS, Runpod Hybrid Cloud lets you orchestrate them with Runpod. Want me to show you how that works?"
