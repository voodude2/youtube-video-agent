# Documentary Agent

Say the subject. Get a finished ~5-minute documentary, ready to upload.

```bash
python main.py --topic "The two federal agents who stole from the Silk Road case they were building"
```

Out comes `output/<slug>/`:

| File | What it is |
|------|-----------|
| `video.mp4` | 1920×1080 / 30fps, narrated, captioned, graded |
| `captions.srt` | word-aligned subtitles for the YouTube upload |
| `script.md` | the treatment: character sheets, narration with timecodes, shot list |
| `youtube.txt` | title, description, chapter timestamps, tags, pinned comment |
| `thumbnail.png` | 16:9 thumbnail in the film's own style |
| `images/`, `audio/`, `project.json` | every intermediate asset, so re-runs are cheap |

---

## How it works

**1 · Gemini writes the film.** Two passes. First an outline: title, logline,
style bible, colour logic, motif bank, *locked character sheets* for the
recurring leads, and an act structure with real timecodes. Then, act by act,
the shot list — narration, image prompt, camera move, transition, lower third,
and the occasional comic speech bubble. Each act is written knowing what the
previous one already said, so the narration reads as one continuous piece
instead of five disconnected chunks.

**2 · Gemini draws it.** Each lead is rendered once as a turnaround sheet
(front / three-quarter / profile). Every scene they appear in is then generated
*with that sheet attached as a reference image* — which is what keeps a face
consistent across twenty-five shots. Scenes without people inherit a style
anchor from the first finished still, so palette and linework hold together.

**3 · ElevenLabs narrates shot by shot.** Not one long voiceover chopped up
afterwards: each shot's line is its own audio file, and its *real* measured
duration becomes that shot's screen time. Add the beat between shots and the
longer breath on an act turn, and the timeline builds itself. Picture and voice
cannot drift apart because the picture is cut from the voice.

**4 · Forced alignment times every word.** Not transcription — we already know
what was said, so re-guessing it is exactly how captions drift out of step.
stable-ts aligns the *known script text* to the audio, which can only ever
return the words the script contains. Word counts match the script exactly,
every shot.

**4½ · The small movements.** The writer names one thing per shot that would be
moving if this were footage — and it picks from that shot's own subject matter,
so a control room gets a twitching pressure needle and a finger on the scram
button, a courtroom gets a gavel coming down, a desk gets fingers on keys, a
face gets a blink.

Each one is built the same way: Gemini locates that element, regenerates *only
that crop* in its new state, and feathers it back in. The result is two frames
that differ nowhere except the thing that moved. Three rhythms drive them —
`blink` (at rest, a quick return every few seconds), `loop` (continuous, for
typing), `once` (a single action partway through, cut in hard so it reads as an
action rather than a dissolve).

Two guards keep it honest: a variant that changed almost nothing is discarded
as a no-op, and one that changed almost everything is discarded as a re-render.
A shot with no usable element simply gets none.

On top: screens flicker, dust drifts, held subjects breathe, and the whole
frame carries a sub-pixel film weave. Meanwhile ElevenLabs renders one concrete
sound per shot — keys, a relay click, a distant explosion — plus a room tone,
mixed well under the narration.

**5 · MoviePy cuts it.** Each still is first turned into a shallow 3D set:
Depth Anything V2 estimates depth, the picture is sliced into layers, and the
gaps behind each layer are filled in. Then the camera moves — push-in,
pull-out, drift, pan — and the near layers slide and grow faster than the far
ones. That difference is what makes a still stop looking like a still. Moves
are eased with a smoothstep, at comic-panel speed. Then the finishing:
halftone screen, chromatic aberration, film grain, vignette. Crossfades where
time passes, dips to black on act breaks. Title card, location and name lower
thirds, speech bubbles, phrase captions on a gradient scrim.

---

## Setup

The beginner path is one click:

- **macOS:** double-click `Install.command`, then `Start.command`.
- **Windows:** double-click `Install.bat`, then `Start.bat`.
- **Linux:** run `./install.sh`, then `./start.sh`.
- **Any platform:** run `python3 installer.py` once, then `python app.py` from
  the created environment.

The installer creates `.venv`, installs every dependency, and creates `.env`
without ever overwriting existing keys. See `installation.txt` for the full
beginner guide, optional services, current cost examples, and troubleshooting.
Use Python 3.10-3.13; Python 3.12 is recommended for the widest AI-package
compatibility. The launchers prefer a supported Python automatically.
On Windows or Linux it detects NVIDIA automatically and installs an official
CUDA-enabled PyTorch wheel; on Apple Silicon, the animation upscaler uses
MLX/Metal. Rendering, captions, camera motion, upscale and frame interpolation
all run on the user's own computer.

Manual fallback:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env      # then add the keys you want to use
```

### Security and privacy

- Keep real credentials only in `.env`. The repository ignores `.env`, all
  `.env.*` backups, credential files, private keys, local agent settings, and
  downloaded model weights. Only the placeholder-only `.env.example` belongs
  in Git.
- `output/`, generated images/audio, and raw video files are intentionally
  excluded. They can contain paid generations, copyrighted source footage,
  narration, personal filenames, and large intermediate assets.
- Before every push, inspect `git diff --cached --name-only` and verify ignored
  secrets with `git check-ignore -v .env .env.backup output/`.
- If a credential is ever committed, rotate it immediately. Removing it in a
  later commit does not remove it from Git history.

See [SECURITY.md](SECURITY.md) for the disclosure process and the repository's
safe-publishing checklist.

Required and optional integrations:

- **`ELEVENLABS_API_KEY`** — required for the natural narration workflow shown
  in the tutorial. It can also generate music and sound effects. Captions are
  aligned locally with Whisper and do not consume ElevenLabs credits.
- **`GEMINI_API_KEY`** — optional in the ChatGPT/Codex workflow, because
  ChatGPT can write the script and generate the scene images itself. Add Gemini
  only when you want the local web app to write scripts or create Gemini images
  autonomously. Script writing has a free tier. **Image generation does not**:
  every Gemini image model — the ones
  marketed as *Nano Banana* (`gemini-2.5-flash-image`), *Nano Banana Pro*
  (`gemini-3-pro-image`) and the newer `gemini-3.1-flash-image` we default to —
  returns `429 RESOURCE_EXHAUSTED` with `limit: 0` until billing is enabled on
  the Google Cloud project behind the key. Until then the agent automatically
  falls back to the free Pollinations endpoint, which works but has no
  reference-image support — so character consistency is weaker. Enable billing
  at [aistudio.google.com](https://aistudio.google.com) to use those models.

---

## The app

```bash
python app.py
```

Opens `http://127.0.0.1:7860`. Everything the CLI does, without the CLI:

- **New Short** — topic, length, style. It stops after the script by default,
  so you read and fix the narration *before* anything is drawn or recorded.
  That checkbox is where the money is.
- **Queue** — one job at a time, stage by stage, with the same output the
  terminal would have shown, live.
- **Projects** — play the result, read the checks, edit any line of narration,
  redraw a single shot.
- **Long → Short** — click shots out of a finished documentary. Costs nothing:
  every still, voice line and depth map is reused.
- **Settings** — the parts of `.env` worth changing often. Comments and
  hand-written lines are preserved.

Anything that calls a paid API asks first, and the server refuses a job that
arrives without that confirmation.

---

## Shorts

A Short is not a short documentary, and it is not produced like one. It has its
own writer, its own clock and its own rules about the first second.

```bash
python main.py --shorts --topic "Why undersea cables keep getting cut" --seconds 40
```

|  | Documentary | Short |
|---|---|---|
| Words per minute | 135 | 175 |
| Seconds per shot | 12 | 2.6 |
| Silence between shots | 0.30s | 0.05s |
| Black after the last word | 1.6s | 0.25s |
| Fade up on shot one | 1.0s | none |
| Structure | cold open + 4–6 acts | hook → turn → escalation → payoff → button |

**The writing.** One Gemini call, not seven — forty seconds of narration is one
paragraph of thought, and writing it act by act produces five disconnected
sentences. The first line states the claim outright; the last one closes it
*and* rhymes with the first, because Shorts are watched on loop and a clip that
ends on a full stop ends. Same restrained voice as the documentaries: the
channel's authority is why the format works, and hype spends it.

**The frame.** The player draws its own interface over the video — title and
channel along the bottom fifth, the like/comment/share rail up the right. Every
overlay is bound to a safe rectangle inside that, and `DEBUG_SAFE_AREA=true`
burns the outline into a render so you can check it. The hook sits in the upper
third from frame one; the captions sit on the floor of the safe area.

**The cut.** Transitions happen *inside* the incoming shot rather than between
two of them — a snap zoom that settles, a whip that arrives smeared from one
side, a single bright frame. At most three per clip; past that they stop being
punctuation.

**The mix.** Normalised to −14 LUFS, which is what YouTube plays everything
back at. Without it a clip is simply quiet next to the one before it in the
feed, and there is no volume knob in a feed.

**Checks.** Every render is inspected afterwards: runtime under 59s, no shot
too brief to read, captions inside the safe area, loudness on target, a hook, a
loop, a title that fits. Written to `qa.json` and shown in the app.

---

## Usage

```bash
# The normal case
python main.py --topic "How the Concorde's economics killed it"

# Feed it your own research, notes, or a full treatment to follow
python main.py --topic "Silk Road corruption" --brief notes.md

# Fast 720p preview while you iterate on the writing
python main.py --topic "…" --draft

# Just the script — read it before spending on images and voice
python main.py --topic "…" --script-only

# Pick up where a run stopped (nothing already paid for is regenerated)
python main.py --resume output/the-rogue-agents-of-silk-road

# A 9:16 cut for Shorts, with word-pop captions
python main.py --topic "…" --minutes 1 --vertical
```

### Flags

| Flag | Default | Notes |
|------|---------|-------|
| `--shorts` | off | Native vertical Short — its own writer and pacing |
| `--seconds` | `40` | Short runtime, capped at 59 |
| `--minutes` | `5` | Documentary runtime — word budget and shot count |
| `--brief` | — | File path or inline text; treated as authoritative |
| `--draft` | off | 1280×720 @ 24fps, cheap images, fast encode |
| `--vertical` | off | 9:16 instead of 16:9 |
| `--style` | `comic_noir` | also `photo_doc`, `archival` |
| `--captions` | `documentary` | also `shorts`, `none` |
| `--motion` | `subtle` | also `medium`, `strong` |
| `--parallax` | off | opt into depth-based 2.5D motion |
| `--no-parallax` | off | explicitly force the default flat Ken Burns motion |
| `--layers` | `4` | depth layers per still — more is smoother and slower |
| `--voice` | George | any ElevenLabs voice id |
| `--music` | — | path to a bed; ducked to 6% under the voice |
| `--no-bubbles`, `--no-grain` | off | turn off the comic furniture |
| `--fx` | off | opt into regenerated micro-animation patches |
| `--no-fx` | off | explicitly force the default camera-only motion |
| `--no-sfx` | off | narration only, no diegetic sound |
| `--script-only`, `--no-render` | off | stop early |

Everything above also has an `.env` equivalent — see `.env.example`.

Depth and micro-animation are deliberately off by default. Clean camera
movement plus transitions are faster, spend no image-patch credits, and do not
stretch illustrated faces or pull a character across estimated depth layers.
Enable either effect only after a short preview looks clean.

---

## Tuning the output

- **Runtime lands short or long?** `NARRATION_WPM` in `.env`. The word budget
  is derived from it; the *actual* runtime comes from the real narration, so a
  5-minute target typically lands within about fifteen seconds.
- **Too many / too few shots?** `SECONDS_PER_SCENE` (default 12).
- **Tuning a Short?** None of the above applies to it. `SHORTS_WPM`,
  `SHORTS_SECONDS_PER_SCENE`, `SHORTS_SCENE_GAP` and `SHORTS_TAIL` are its own,
  and the two formats cannot reach each other's values.
- **Pacing feels rushed?** `SCENE_GAP` and `ACT_GAP` are the silences between
  shots and between acts.
- **Wrong look?** `--style photo_doc` for photographic realism, or write your
  own grammar into `STYLE_PRESETS` in `config.py`.
- **Don't like a shot?** Delete `output/<slug>/images/scene_07.png` and
  `--resume`. Only that one is regenerated. Same for a line of narration: edit
  it in `project.json` and resume — the voice cache notices the text changed
  and re-records just that shot.

---

## Cost per 5-minute video

Roughly, at list prices: ~25 stills plus 2 character sheets from Gemini, ~750
words of ElevenLabs narration, and a handful of cheap text calls. Whisper and
the render run locally and cost nothing but time — about 10 minutes of encoding
at 1080p on an M-series Mac, or 3 with `--draft`.

---

## Layout

```
app.py                   the web app — routes over the same pipeline
main.py                  the CLI — flags over the same pipeline
config.py                render profiles, models, pacing tables, safe areas
web/                     one page, no build step
modules/
  pipeline.py            the production line, one stage at a time
  jobs.py                background jobs, stage tracking, log capture
  script_writer.py       Gemini: outline → shot lists → metadata → script.md
  shorts_writer.py       Gemini: the whole Short in one call
  image_generator.py     Gemini images, character sheets, reference passing
  audio_generator.py     per-shot TTS, the timeline, music ducking
  transcriber.py         Whisper word alignment
  video_editor.py        motion, entries, finishing, captions, safe area
  loudness.py            two-pass ffmpeg loudnorm to −14 LUFS
  qa.py                  what to check before uploading
  shorts.py              re-cut a Short out of a finished film
  project.py             project folders, state, caching
  font_manager.py        typeface fetching
legacy/                  probe scripts from the earlier Shorts version
```
