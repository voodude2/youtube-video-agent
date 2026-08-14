#!/usr/bin/env python3
"""
Shorts Agent — the app
======================

    python app.py            # opens http://127.0.0.1:7860 in your browser

Everything the CLI does, behind a page: write a Short, read and fix the script
before paying for images and voice, watch the render stage by stage, redraw a
single shot, cut a Short out of a finished documentary, and edit the keys and
settings without opening .env in a text editor.

The pipeline is untouched — this is a driver for `modules/pipeline.py`, the
same one `main.py` uses. Anything that works here works from the terminal and
the other way round.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import shutil
import threading
import webbrowser
from pathlib import Path

from fastapi import Body, FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from config import (
    IMAGE_MODELS,
    PROJECTS_DIR,
    RANDOM_STYLE,
    ROOT,
    SHORTS_DEFAULT_SECONDS,
    SHORTS_MAX_SECONDS,
    STYLES,
    Config,
)
from modules import jobs, pipeline
from modules.jobs import Job, listener_for, runner

WEB = ROOT / "web"
HOST = os.getenv("APP_HOST", "127.0.0.1")
PORT = int(os.getenv("APP_PORT", 7860))

# `output/` is intentionally absent from GitHub because it may contain private
# media and paid generations. A clean download must therefore create it before
# the first Projects request instead of returning a 500 on an empty install.
PROJECTS_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="Shorts Agent")


# ─────────────────────────────────────────────────────────────────────────────
#  Projects
# ─────────────────────────────────────────────────────────────────────────────
def _slug_path(slug: str) -> Path:
    """Resolve a project slug, refusing anything that climbs out of output/."""
    root = (PROJECTS_DIR / slug).resolve()
    if not str(root).startswith(str(PROJECTS_DIR.resolve())) or not root.is_dir():
        raise HTTPException(404, f"No project “{slug}”")
    return root


def _summary(root: Path) -> dict | None:
    state_file = root / "project.json"
    if not state_file.exists():
        return None
    try:
        state = json.loads(state_file.read_text())
    except json.JSONDecodeError:
        return None

    blueprint = state.get("blueprint", {})
    cfg = state.get("config", {})
    timing = state.get("timing") or []
    video = root / "video.mp4"
    short = root / "short.mp4"

    return {
        "slug": root.name,
        "title": blueprint.get("title", root.name),
        "mode": cfg.get("mode", "long"),
        "orientation": cfg.get("orientation", "landscape"),
        "language": cfg.get("language", ""),
        "shots": len(blueprint.get("scenes", [])),
        "words": blueprint.get("word_count", 0),
        "seconds": (timing[-1]["end"] if timing else 0.0),
        "created_at": state.get("created_at", 0),
        "complete": blueprint.get("complete", False),
        "has_video": video.exists(),
        "has_short": short.exists(),
        "has_thumbnail": (root / "thumbnail.png").exists(),
        "images": sum(1 for _ in (root / "images").glob("scene_*.png"))
        if (root / "images").is_dir() else 0,
    }


@app.get("/api/projects")
def list_projects() -> list[dict]:
    items = [s for s in (_summary(p) for p in PROJECTS_DIR.iterdir() if p.is_dir()) if s]

    # Sorted defensively, because one malformed folder used to take the whole
    # list down: a project written with `created_at` as an empty string rather
    # than a timestamp raised TypeError comparing str to float, and every
    # project disappeared from the app behind a 500. A folder nobody can read
    # should cost that folder its place in the order, not the page.
    def when(summary: dict) -> float:
        try:
            return float(summary.get("created_at") or 0)
        except (TypeError, ValueError):
            return 0.0

    return sorted(items, key=when, reverse=True)


@app.get("/api/projects/{slug}")
def project_detail(slug: str) -> dict:
    root = _slug_path(slug)
    state = json.loads((root / "project.json").read_text())
    blueprint = state.get("blueprint", {})
    timing = {t["index"]: t for t in (state.get("timing") or [])}

    shots = []
    for scene in blueprint.get("scenes", []):
        index = scene["index"]
        entry = timing.get(index, {})
        shots.append({
            "index": index,
            "beat": scene.get("beat", ""),
            "role": scene.get("role", ""),
            "narration": scene.get("narration", ""),
            "visual": scene.get("visual", ""),
            "prompt": scene.get("raw_prompt", ""),
            "motion": scene.get("motion", ""),
            "transition": scene.get("transition", ""),
            "sfx": scene.get("sfx", ""),
            "start": entry.get("start"),
            "duration": entry.get("duration"),
            "has_image": (root / "images" / f"scene_{index:02d}.png").exists(),
            "has_audio": (root / "audio" / f"scene_{index:02d}.mp3").exists(),
        })

    qa_file = root / "qa.json"
    metadata_file = root / "youtube.txt"

    return {
        **(_summary(root) or {}),
        "config": state.get("config", {}),
        "hook_text": blueprint.get("hook_text", ""),
        "loop_note": blueprint.get("loop_note", ""),
        "logline": blueprint.get("logline", ""),
        "accuracy_note": blueprint.get("accuracy_note", ""),
        "metadata": blueprint.get("metadata", {}),
        "youtube_txt": metadata_file.read_text() if metadata_file.exists() else "",
        "checks": json.loads(qa_file.read_text()) if qa_file.exists() else [],
        "shots": shots,
    }


@app.put("/api/projects/{slug}/script")
def save_script(slug: str, payload: dict = Body(...)) -> dict:
    """
    Persist edited narration.

    The audio cache is keyed by the line's text, so a shot whose words changed
    is re-recorded on the next run and every shot that did not is reused. That
    is the whole point of stopping here: fix a sentence for the price of one
    sentence.
    """
    root = _slug_path(slug)
    project, cfg, blueprint = pipeline.open_project(root, refresh=False)

    edits = {int(item["index"]): item.get("narration", "") for item in payload.get("shots", [])}
    changed = 0
    for scene in blueprint.get("scenes", []):
        new = edits.get(scene["index"])
        if new is not None and new.strip() != scene["narration"].strip():
            scene["narration"] = new.strip()
            changed += 1

    if "hook_text" in payload:
        blueprint["hook_text"] = payload["hook_text"].strip()

    words = " ".join(s["narration"] for s in blueprint.get("scenes", []))
    blueprint["word_count"] = len(words.split())
    pipeline.save_script(project, blueprint)

    return {"changed": changed, "word_count": blueprint["word_count"]}


@app.get("/api/projects/{slug}/file/{name:path}")
def project_file(slug: str, name: str):
    root = _slug_path(slug)
    path = (root / name).resolve()
    if not str(path).startswith(str(root)) or not path.is_file():
        raise HTTPException(404, name)
    return FileResponse(path)


# Stills are generated at 2K and weigh about five megabytes each. Twenty-five
# of them on one page is a hundred and thirty megabytes of PNG for a strip of
# postage stamps, which is why the shot grid appeared to load blank. Thumbnails
# are built once, on demand, and cached next to the project.
THUMB_WIDTH = 320


@app.get("/api/projects/{slug}/thumb/{name:path}")
def project_thumb(slug: str, name: str):
    from PIL import Image

    root = _slug_path(slug)
    source = (root / name).resolve()
    if not str(source).startswith(str(root)) or not source.is_file():
        raise HTTPException(404, name)

    cache = root / ".thumbs" / f"{Path(name).stem}.jpg"
    if not cache.exists() or cache.stat().st_mtime < source.stat().st_mtime:
        cache.parent.mkdir(exist_ok=True)
        with Image.open(source) as img:
            img = img.convert("RGB")
            img.thumbnail((THUMB_WIDTH, THUMB_WIDTH * 2), Image.LANCZOS)
            img.save(cache, "JPEG", quality=82)

    return FileResponse(cache, media_type="image/jpeg")


@app.delete("/api/projects/{slug}")
def delete_project(slug: str) -> dict:
    root = _slug_path(slug)
    shutil.rmtree(root)
    return {"deleted": slug}


# ─────────────────────────────────────────────────────────────────────────────
#  Jobs
# ─────────────────────────────────────────────────────────────────────────────
def _apply_model(cfg: Config, model_id: str) -> None:
    """
    Pick an image model by id, and the backend that serves it.

    These two are not independent — asking for Imagen 4 through the `gemini`
    backend, or for Nano Banana Pro through `pollinations`, fails in a way that
    reads as a quota problem. The catalogue knows which is which, so the form
    only ever has to offer one dropdown.
    """
    for entry in IMAGE_MODELS:
        if entry["id"] != model_id:
            continue
        cfg.image_backend = entry["backend"]
        # Each backend reads its own field: the Gemini path uses `image_model`,
        # the Imagen path `imagen_model`. Setting only one of them silently
        # leaves the other backend on whatever the environment last said.
        if entry["backend"] == "imagen":
            cfg.imagen_model = entry["id"]
        elif entry["id"]:
            cfg.image_model = entry["id"]
        return

    if model_id == "pollinations":
        cfg.image_backend = "pollinations"


def _apply(cfg: Config, params: dict) -> Config:
    """Overlay whatever the form actually filled in. Blanks mean 'leave it'."""
    if params.get("style_preset"):
        cfg.apply_style(params["style_preset"])   # also sets its finishing

    for name in ("language", "voice_id", "tts_backend", "music",
                 "caption_style", "motion_intensity", "register", "tone"):
        value = params.get(name)
        if value not in (None, ""):
            setattr(cfg, name, value)

    if params.get("image_model") is not None and params["image_model"] != "":
        _apply_model(cfg, params["image_model"])
    if params.get("patch_image_model"):
        cfg.patch_image_model = params["patch_image_model"]

    if params.get("draft"):
        cfg.profile = "draft"
    # Explicit switches win over the style's own preferences — the style set
    # them a moment ago, and the person is looking at the form now.
    for flag in ("parallax", "micro_animation", "blinks", "sfx", "loudness", "bubbles",
                 "free_media", "footage", "fact_check", "research"):
        if flag in params and params[flag] is not None:
            setattr(cfg, flag, bool(params[flag]))
    return cfg


def _new_video(job: Job) -> None:
    """Write, and optionally produce, a Short or a documentary."""
    params = job.params
    topic, brief = params["topic"].strip(), params.get("brief", "")

    if params.get("format", "short") == "short":
        cfg = Config.short(
            topic=topic,
            seconds=float(params.get("seconds") or SHORTS_DEFAULT_SECONDS),
            brief=brief,
        )
    else:
        cfg = Config(
            topic=topic,
            brief=brief,
            minutes=float(params.get("minutes") or 5.0),
            orientation="vertical" if params.get("vertical") else "landscape",
        )
    _apply(cfg, params)

    listener = listener_for(job)
    project, blueprint = pipeline.plan(cfg, on_event=listener)
    job.project = project.root.name
    job.title = blueprint["title"]

    if params.get("review"):
        job.detail = "Script ready — review it, then render"
        return

    result = pipeline.produce(project, cfg, blueprint, on_event=listener)
    if result.video:
        job.video = result.video.name


def _produce(job: Job) -> None:
    root = _slug_path(job.params["slug"])
    project, cfg, blueprint = pipeline.open_project(root, overrides=job.params.get("overrides"))
    job.project = project.root.name
    job.title = blueprint.get("title", project.root.name)

    for index in job.params.get("redo", []):
        for name in project.redo_shot(int(index)):
            job.write(f"   – cleared {name}")
    for index in job.params.get("redo_motion", []):
        for name in project.redo_motion(int(index)):
            job.write(f"   – cleared {name}")

    result = pipeline.produce(
        project, cfg, blueprint,
        stop_after=job.params.get("stop_after") or None,
        on_event=listener_for(job),
    )
    if result.video:
        job.video = result.video.name


def _cut(job: Job) -> None:
    root = _slug_path(job.params["slug"])
    project, cfg, blueprint = pipeline.open_project(root, refresh=False)
    job.project = project.root.name
    job.title = f"Short from “{blueprint.get('title', project.root.name)}”"

    indices = [int(i) for i in job.params["indices"]]
    job.stage, job.stage_index, job.detail = "render", len(pipeline.STAGE_ORDER), "Cutting"
    out = pipeline.cut_short(project, cfg, indices)
    job.video = Path(out).name


def _upscale(job: Job) -> None:
    """
    Enlarge, smooth or reframe a video that already exists.

    Deliberately not in `NEEDS_CONFIRMATION`: nothing here touches an API. It
    costs time on this machine and nothing else, which is the whole reason it
    is worth having as a button rather than a command.
    """
    from modules import reframe, upscale

    params = job.params
    source = Path(params["source"])
    if not source.is_absolute():
        source = PROJECTS_DIR / source
    if not source.exists():
        raise FileNotFoundError(f"No such video: {source}")

    stem = source.stem.replace(" ", "-")[:40]
    out_dir = PROJECTS_DIR / "upscaled"
    out_dir.mkdir(parents=True, exist_ok=True)
    current = source

    # Reframe first. Cropping to 9:16 throws away two thirds of the width, so
    # enlarging beforehand would spend most of its work on pixels about to be
    # discarded — and the crop of a 4K master is often already big enough that
    # no enlargement is needed at all.
    if params.get("vertical"):
        job.stage, job.stage_index, job.stage_total = "reframe", 1, 3
        target = out_dir / f"{stem}-vertical.mp4"
        current = reframe.to_vertical(current, target,
                                      scale=not params.get("model"))

    model = params.get("model") or ""
    if model:
        job.stage, job.stage_index, job.stage_total = "upscale", 2, 3
        target = out_dir / f"{stem}-up.mp4"
        scale = int(params.get("scale") or 2)
        if model == "lanczos":
            current = upscale.lanczos(current, target, scale=scale)
        else:
            if not upscale.have_model(model):
                raise RuntimeError(
                    f"Model not downloaded. {upscale.describe_download(model)}")
            current = upscale.realesrgan(current, target, name=model, scale=scale)

    if params.get("fps60"):
        job.stage, job.stage_index, job.stage_total = "interpolate", 3, 3
        target = out_dir / f"{stem}-60fps.mp4"
        upscale.interpolate(current, target, fps=60)
        current = target

    final = out_dir / f"{stem}-final.mp4"
    if current != final:
        shutil.copy2(current, final)
    job.video = str(final.relative_to(PROJECTS_DIR))
    print(f"\n✅ {final}")


BUILDERS = {"short": _new_video, "produce": _produce, "cut": _cut,
            "upscale": _upscale}

# Jobs that call paid APIs. They will not start without an explicit `confirm`
# in the request body, and the page only sends one after a dialog a person has
# to dismiss. A page this dense in buttons is one stray click away from
# spending real credits on a five-minute documentary, and a render, once
# started, cannot be interrupted safely.
NEEDS_CONFIRMATION = {"short", "produce"}


@app.post("/api/jobs")
def create_job(payload: dict = Body(...)) -> dict:
    kind = payload.get("kind", "short")
    if kind not in BUILDERS:
        raise HTTPException(400, f"Unknown job kind {kind!r}")

    if kind == "short" and not payload.get("topic", "").strip():
        raise HTTPException(400, "A Short needs a topic")

    if kind in NEEDS_CONFIRMATION and not payload.get("confirm"):
        raise HTTPException(
            428, "This job calls paid APIs. Resend with confirm: true.",
        )

    titles = {
        "short": payload.get("topic", "")[:70] or "New video",
        "produce": f"Rendering {payload.get('slug', '')}",
        "cut": f"Cutting a Short from {payload.get('slug', '')}",
    }
    job = Job(kind=kind, title=titles[kind], params=payload)
    runner.submit(job, BUILDERS[kind])
    return job.snapshot()


@app.get("/api/jobs")
def list_jobs() -> list[dict]:
    return runner.listing()


@app.get("/api/jobs/{job_id}")
def job_detail(job_id: str) -> dict:
    job = runner.get(job_id)
    if not job:
        raise HTTPException(404, job_id)
    _, lines = job.log_since(max(0, job.log_length - 400))
    return {**job.snapshot(), "log": lines}


@app.post("/api/jobs/{job_id}/cancel")
def cancel_job(job_id: str) -> dict:
    job = runner.get(job_id)
    if not job:
        raise HTTPException(404, job_id)
    if not job.cancel():
        raise HTTPException(
            409, "That job has already started. A render cannot be interrupted "
                 "safely — let it finish; every asset it produces is cached.",
        )
    return job.snapshot()


@app.get("/api/jobs/{job_id}/stream")
async def stream_job(job_id: str):
    """
    Server-sent events: state on every tick, log lines as they appear.

    Polled rather than pushed. The producer is a worker thread inside a
    blocking library, and a half-second poll of two in-memory lists is both
    simpler and cheaper than threading a pub/sub bus through MoviePy.
    """
    job = runner.get(job_id)
    if not job:
        raise HTTPException(404, job_id)

    async def events():
        cursor = 0
        last: dict | None = None
        while True:
            cursor, lines = job.log_since(cursor)
            if lines:
                yield f"event: log\ndata: {json.dumps(lines)}\n\n"

            state = job.snapshot()
            if state != last:
                yield f"event: state\ndata: {json.dumps(state)}\n\n"
                last = state

            if job.status in ("done", "failed", "cancelled"):
                yield "event: end\ndata: {}\n\n"
                return
            await asyncio.sleep(0.5)

    return StreamingResponse(events(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache",
                                      "X-Accel-Buffering": "no"})


# ─────────────────────────────────────────────────────────────────────────────
#  Settings (.env)
# ─────────────────────────────────────────────────────────────────────────────
ENV_PATH = ROOT / ".env"
SECRET = re.compile(r"KEY|TOKEN|SECRET", re.I)

# What the Settings tab offers as fields. Everything else in .env is preserved
# untouched — this is a form over the settings worth changing often, not a
# replacement for the file.
SETTINGS_FIELDS = [
    {"key": "GEMINI_API_KEY", "label": "Gemini API key (optional)", "group": "Keys"},
    {"key": "ELEVENLABS_API_KEY", "label": "ElevenLabs API key (required voice)", "group": "Keys"},
    {"key": "ELEVENLABS_VOICE_ID", "label": "Voice id", "group": "Voice"},
    {"key": "TTS_BACKEND", "label": "TTS backend", "group": "Voice",
     "options": ["elevenlabs", "gemini"]},
    {"key": "SHORTS_VOICE_SPEED", "label": "Shorts voice speed", "group": "Voice"},
    {"key": "IMAGE_MODEL", "label": "Image model", "group": "Images",
     "options": [m["id"] for m in IMAGE_MODELS if m["id"]]},
    {"key": "PATCH_IMAGE_MODEL", "label": "Animation patches", "group": "Images",
     "options": [m["id"] for m in IMAGE_MODELS if m["backend"] == "gemini" and m["id"]]},
    {"key": "IMAGE_BACKEND", "label": "Image backend", "group": "Images",
     "options": ["gemini", "imagen", "pollinations"]},
    {"key": "STYLE_PRESET", "label": "Default style", "group": "Look",
     "options": [RANDOM_STYLE, *STYLES]},
    {"key": "SHORTS_SECONDS", "label": "Default Short length (s)", "group": "Shorts pacing"},
    {"key": "SHORTS_WPM", "label": "Words per minute", "group": "Shorts pacing"},
    {"key": "SHORTS_SECONDS_PER_SCENE", "label": "Seconds per shot", "group": "Shorts pacing"},
    {"key": "SHORTS_SCENE_GAP", "label": "Gap between shots (s)", "group": "Shorts pacing"},
    {"key": "SHORTS_MOTION", "label": "Motion intensity", "group": "Shorts pacing",
     "options": ["subtle", "medium", "strong"]},
    {"key": "SAFE_BOTTOM", "label": "Safe area — bottom", "group": "Safe area"},
    {"key": "SAFE_SIDE", "label": "Safe area — sides", "group": "Safe area"},
    {"key": "DEBUG_SAFE_AREA", "label": "Burn in safe-area outline", "group": "Safe area",
     "options": ["false", "true"]},
    {"key": "LOUDNESS", "label": "Normalise to -14 LUFS", "group": "Sound",
     "options": ["true", "false"]},
    {"key": "MUSIC_TRACK", "label": "Music bed (path)", "group": "Sound"},
    {"key": "SHORTS_MUSIC_VOLUME", "label": "Shorts music level", "group": "Sound"},
]


def _read_env() -> dict[str, str]:
    values: dict[str, str] = {}
    if not ENV_PATH.exists():
        return values
    for line in ENV_PATH.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        key, _, value = stripped.partition("=")
        # Trailing comments are common in this file and are not part of a value.
        values[key.strip()] = value.split("#")[0].strip().strip('"').strip("'")
    return values


def _secret_is_configured(value: str) -> bool:
    """Treat the safe values in .env.example as empty, not as live keys."""
    cleaned = value.strip().lower()
    return bool(cleaned) and not cleaned.startswith(("your_", "example", "placeholder"))


def _effective_defaults() -> dict[str, str]:
    """
    What each setting is actually worth when .env says nothing.

    Reading `os.environ` alone is not enough and is worse than useless: the
    fallbacks live in config.py, so an unset SHORTS_WPM would show as blank
    rather than as the 175 it really is, and the page would imply there is no
    value where there is a deliberate one.
    """
    from config import PACING, SAFE_AREAS

    short, defaults = PACING["short"], Config.short("")
    safe = SAFE_AREAS["vertical"]
    return {
        "SHORTS_SECONDS": f"{SHORTS_DEFAULT_SECONDS:g}",
        "SHORTS_WPM": f"{short.wpm:g}",
        "SHORTS_SECONDS_PER_SCENE": f"{short.seconds_per_scene:g}",
        "SHORTS_SCENE_GAP": f"{short.scene_gap:g}",
        "SHORTS_VOICE_SPEED": f"{short.voice_speed:g}",
        "SHORTS_MOTION": defaults.motion_intensity,
        "SHORTS_MUSIC_VOLUME": f"{defaults.music_volume:g}",
        "SAFE_BOTTOM": f"{safe['bottom']:g}",
        "SAFE_SIDE": f"{safe['side']:g}",
        "DEBUG_SAFE_AREA": "false",
        "LOUDNESS": str(defaults.loudness).lower(),
        "STYLE_PRESET": defaults.style_preset,
        "TTS_BACKEND": defaults.tts_backend,
        "IMAGE_BACKEND": defaults.image_backend,
        "IMAGE_MODEL": defaults.image_model,
        "PATCH_IMAGE_MODEL": defaults.patch_image_model,
        "ELEVENLABS_VOICE_ID": defaults.voice_id,
        "MUSIC_TRACK": defaults.music,
    }


@app.get("/api/settings")
def get_settings() -> dict:
    values = _read_env()
    defaults = _effective_defaults()
    fields = []
    for field in SETTINGS_FIELDS:
        secret = bool(SECRET.search(field["key"]))
        value = values.get(field["key"], "")
        configured = _secret_is_configured(value)
        fields.append({
            **field,
            "value": "" if secret else value,
            "secret": secret,
            "set": configured,
            "default": "" if secret else defaults.get(field["key"], ""),
        })
    return {"fields": fields, "path": str(ENV_PATH)}


@app.put("/api/settings")
def put_settings(payload: dict = Body(...)) -> dict:
    """
    Rewrite .env, preserving comments, order and anything not in the form.

    A settings page that regenerates the file from its own field list quietly
    deletes every hand-written line and comment the first time it is saved.
    """
    updates = {k: str(v).strip() for k, v in payload.get("values", {}).items()
               if str(v).strip() != ""}
    if not updates:
        return {"written": 0}

    lines = ENV_PATH.read_text(encoding="utf-8").splitlines() if ENV_PATH.exists() else []
    seen: set[str] = set()

    for i, line in enumerate(lines):
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        key = stripped.partition("=")[0].strip()
        if key in updates:
            # A trailing comment describes the value it sits next to — "# Nano
            # Banana Pro", "# 5:26 → ~5:00". Carrying it across a change turns
            # it into a lie about the new value, so it goes with the old one.
            # Comments on their own line are untouched.
            old = stripped.partition("=")[2].split("#")[0].strip()
            comment = ""
            if old == updates[key] and "#" in stripped.partition("=")[2]:
                comment = "  #" + stripped.partition("=")[2].split("#", 1)[1]
            lines[i] = f"{key}={updates[key]}{comment}"
            seen.add(key)

    added = [k for k in updates if k not in seen]
    if added:
        lines += ["", "# ── Added from the app ───────────────────────────────"]
        lines += [f"{k}={updates[k]}" for k in added]

    ENV_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    for key, value in updates.items():
        os.environ[key] = value

    return {"written": len(updates), "added": added,
            "note": "Pacing and safe-area values are read when a run starts, "
                    "so they apply to the next job. API keys need a restart."}


# Which ElevenLabs labels suit a documentary read. Voices are not ranked by
# quality — they are ranked by fit. The default this project shipped with was a
# young casual voice tagged for social media, which is a perfectly good voice
# doing the wrong job.
_NARRATOR_USE = {"narrative_story", "informative_educational", "entertainment_tv"}
_NARRATOR_AGE = {"middle_aged", "old"}


def _voice_fit(labels: dict) -> int:
    """Higher is more likely to suit an armchair documentary."""
    score = 0
    if labels.get("use_case") in _NARRATOR_USE:
        score += 3
    if labels.get("age") in _NARRATOR_AGE:
        score += 2
    if labels.get("descriptive") in {"deep", "mature", "formal", "classy", "calm"}:
        score += 2
    if labels.get("descriptive") in {"hyped", "excited", "sassy", "cute", "anxious"}:
        score -= 3
    if labels.get("use_case") in {"social_media", "characters_animation"}:
        score -= 2
    return score


@app.get("/api/voices")
def voices() -> dict:
    """
    The account's voices, best-suited first, each with its own preview.

    The preview files are ElevenLabs' own and cost nothing to play, so a voice
    can be auditioned as many times as it takes. That matters: picking a
    narrator from a list of names is guesswork, and the wrong one is a whole
    re-recording away from being fixed.
    """
    import requests

    key = _read_env().get("ELEVENLABS_API_KEY") or os.getenv("ELEVENLABS_API_KEY", "")
    if not _secret_is_configured(key):
        return {"voices": [], "error": "No ELEVENLABS_API_KEY set."}

    try:
        response = requests.get(
            "https://api.elevenlabs.io/v2/voices?page_size=100",
            headers={"xi-api-key": key}, timeout=30,
        )
        response.raise_for_status()
    except Exception as exc:  # noqa: BLE001
        return {"voices": [], "error": f"Could not reach ElevenLabs: {exc}"}

    current = _read_env().get("ELEVENLABS_VOICE_ID", "")
    items = []
    for voice in response.json().get("voices", []):
        labels = voice.get("labels") or {}
        items.append({
            "id": voice["voice_id"],
            "name": voice.get("name", "").split(" - ")[0],
            "blurb": ", ".join(
                str(labels[k]) for k in ("descriptive", "accent", "age", "use_case")
                if labels.get(k)
            ).replace("_", " "),
            "preview": voice.get("preview_url", ""),
            "fit": _voice_fit(labels),
            "current": voice["voice_id"] == current,
        })

    items.sort(key=lambda v: (-v["fit"], v["name"]))
    return {"voices": items, "current": current}


@app.post("/api/videos")
async def upload_video(file: UploadFile = File(...)) -> dict:
    """
    Take a video from the browser and put it where the upscaler can see it.

    Streamed to disk in chunks rather than read into memory: the files this is
    for are the ones worth upscaling, and a 2 GB episode read with `.read()`
    is 2 GB of resident Python.
    """
    name = Path(file.filename or "upload.mp4").name
    if Path(name).suffix.lower() not in {".mp4", ".mov", ".mkv", ".webm", ".m4v"}:
        raise HTTPException(400, "Video files only (.mp4, .mov, .mkv, .webm)")

    inbox = PROJECTS_DIR / "uploads"
    inbox.mkdir(parents=True, exist_ok=True)
    target = inbox / name
    stem, suffix, n = target.stem, target.suffix, 2
    while target.exists():
        target = inbox / f"{stem}-{n}{suffix}"
        n += 1

    size = 0
    with target.open("wb") as out:
        while chunk := await file.read(1 << 22):
            out.write(chunk)
            size += len(chunk)

    from modules import upscale

    meta = upscale._probe(target)
    return {
        "path": str(target.relative_to(PROJECTS_DIR)),
        "label": f"uploads / {target.name}",
        "width": meta.get("width", 0),
        "height": meta.get("height", 0),
        "fps": round(meta.get("fps", 0), 2),
        "seconds": round(meta.get("duration", 0), 1),
        "mb": round(size / 1048576, 1),
    }


@app.get("/api/videos")
def list_videos() -> list[dict]:
    """Every finished video the upscaler could be pointed at."""
    from modules import upscale

    found: list[dict] = []
    seen: set[Path] = set()

    for path in sorted(PROJECTS_DIR.rglob("*.mp4")):
        if path in seen or "upscaled" in path.parts:
            continue
        seen.add(path)
        try:
            meta = upscale._probe(path)
        except Exception:  # noqa: BLE001 — an unreadable file is just skipped
            continue
        if not meta.get("width"):
            continue
        found.append({
            "path": str(path.relative_to(PROJECTS_DIR)),
            "label": (path.parent.name + " / " if path.parent != PROJECTS_DIR
                      else "") + path.name,
            "width": meta["width"],
            "height": meta["height"],
            "fps": round(meta["fps"], 2),
            "seconds": round(meta["duration"], 1),
            "mb": round(path.stat().st_size / 1048576, 1),
        })

    found.sort(key=lambda v: v["label"].lower())
    return found


@app.get("/api/options")
def options() -> dict:
    short, long = Config.short(""), Config()
    return {
        "styles": [
            {"name": RANDOM_STYLE, "label": "Surprise me",
             "blurb": "A different look each time, chosen when the project is created"},
            *[{"name": name, "label": s.label, "blurb": s.blurb,
               "flat": not s.parallax}
              for name, s in STYLES.items()],
        ],
        "image_models": [
            {**m, "value": m["id"] or "pollinations"} for m in IMAGE_MODELS
        ],
        "seconds": {"default": SHORTS_DEFAULT_SECONDS, "max": SHORTS_MAX_SECONDS},
        "minutes": {"default": long.minutes, "max": 20},
        "defaults": {
            "language": short.language,
            "style_preset": short.style_preset,
            "voice_id": short.voice_id,
            "tts_backend": short.tts_backend,
            "image_model": short.image_model,
            "motion_intensity": short.motion_intensity,
        },
        "pacing": {
            "short": {"seconds_per_scene": short.pacing.seconds_per_scene,
                      "wpm": short.pacing.wpm,
                      "speaking_fraction": short.pacing.speaking_fraction},
            "long": {"seconds_per_scene": long.pacing.seconds_per_scene,
                     "wpm": long.pacing.wpm,
                     "speaking_fraction": long.pacing.speaking_fraction},
        },
        "stages": [{"name": n, "label": l} for n, l in pipeline.STAGES],
    }


# ─────────────────────────────────────────────────────────────────────────────
#  The page
# ─────────────────────────────────────────────────────────────────────────────
@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return (WEB / "index.html").read_text(encoding="utf-8")


app.mount("/static", StaticFiles(directory=WEB), name="static")


def main() -> None:
    import uvicorn

    url = f"http://{HOST}:{PORT}"
    print("=" * 68)
    print("  📱  Shorts Agent")
    print("=" * 68)
    print(f"  {url}")
    print(f"  Projects  {PROJECTS_DIR}")
    print("=" * 68)

    if os.getenv("APP_OPEN", "true").lower() == "true":
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()

    uvicorn.run(app, host=HOST, port=PORT, log_level="warning")


if __name__ == "__main__":
    main()
