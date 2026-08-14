"""
Footage
-------
Real moving pictures, where real moving pictures exist.

Every shot in this pipeline is a still with a camera move over it. That is the
right answer for a pharaoh's workshop and the wrong one for a train pulling
out of a station, which somebody has already filmed and released under a
licence that says go ahead.

Three sources:

  commons  — Wikimedia Commons. No key, no cost, no signup. Public domain and
             Creative Commons, and unusually well stocked in exactly this
             channel's subjects: machines, science, places, archive. Attribution
             is collected for the description either way.
  pexels   — better production values and more of it, but needs a free key
             (pexels.com/api). Off unless PEXELS_API_KEY is set.
  pixabay  — a comparable catalogue on a comparable licence, deeper on
             horizontal and documentary subjects, thinner on portrait. Free key
             at pixabay.com/api; off unless PIXABAY_API_KEY is set.

Which of the two keyed libraries wins a tie is FOOTAGE_SOURCE_ORDER, because it
is a matter of taste rather than of fact.

Nothing here downloads from YouTube or anywhere else that has not licensed the
work for reuse. A Short built from somebody's unlicensed footage is a copyright
claim waiting to land on the channel, whatever it cost to make.
"""

from __future__ import annotations

import os
import re
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import requests
from dotenv import load_dotenv

# The keys live in .env, and this module is reachable without config having
# been imported first — a tool or a test can pull it in on its own and would
# otherwise find no keys and quietly return nothing.
load_dotenv(Path(__file__).resolve().parent.parent / ".env")

COMMONS_API = "https://commons.wikimedia.org/w/api.php"
PEXELS_API = "https://api.pexels.com/videos/search"
PEXELS_PHOTOS = "https://api.pexels.com/v1/search"
PIXABAY_VIDEOS = "https://pixabay.com/api/videos/"
PIXABAY_PHOTOS = "https://pixabay.com/api/"

# Wikimedia's policy asks for a descriptive agent with a way to reach whoever
# is running it, and enforces it with 429s. Set FOOTAGE_CONTACT to your own
# address or repository; the default is honest about being unset.
UA = {"User-Agent": os.getenv(
    "FOOTAGE_UA",
    "youtube-agent/1.0 (documentary short generator; "
    + os.getenv("FOOTAGE_CONTACT", "contact not configured") + ")",
)}

# One request at a time, spaced out. Wikimedia serves this for free and rate
# limits anyone who forgets that; a burst of parallel probes earns a 429 for
# everything that follows, which is exactly what happened.
_gate = threading.Semaphore(1)
_last_call = [0.0]
POLITE_GAP = float(os.getenv("FOOTAGE_GAP", 1.2))


def _polite(method, url: str, **kwargs):
    """One request, spaced from the last, retried patiently on a 429."""
    for attempt in range(4):
        with _gate:
            wait = POLITE_GAP - (time.monotonic() - _last_call[0])
            if wait > 0:
                time.sleep(wait)
            response = method(url, **kwargs)
            _last_call[0] = time.monotonic()

        if response.status_code != 429:
            return response

        pause = float(response.headers.get("Retry-After") or 0) or (4 * (attempt + 1))
        if attempt == 3:
            return response
        time.sleep(min(pause, 30))

    return response

# Anything shorter cannot fill a beat; anything enormous is a download nobody
# needs for two and a half seconds of screen time.
MIN_SECONDS = 2.0
MAX_BYTES = 60 * 1024 * 1024

# Enough to fill the render frame after cropping, and no more. Anything above
# this is bytes spent on pixels the encode throws away — but anything below it
# is an upscale, which is worse. The frame is 1080x1920 or 1920x1080, so the
# figure depends on which way up the edit is; 1280 flat meant every vertical
# clip arrived at 720x1280 and got stretched.
MIN_HEIGHT = int(os.getenv("FOOTAGE_MIN_HEIGHT", 0))


def _min_height(vertical: bool) -> int:
    return MIN_HEIGHT or (1920 if vertical else 1080)


@dataclass
class Clip:
    source: str            # commons | pexels | pixabay
    title: str
    url: str
    width: int
    height: int
    seconds: float
    licence: str
    credit: str
    page: str = ""
    kind: str = "video"    # video | image
    path: Path | None = field(default=None)

    @property
    def vertical(self) -> bool:
        return self.height >= self.width

    def attribution(self) -> str:
        bits = [self.title.removeprefix("File:")]
        if self.credit:
            bits.append(f"by {self.credit}")
        if self.licence:
            bits.append(f"({self.licence})")
        if self.page:
            bits.append(self.page)
        return " ".join(bits)


def _clean(html: str) -> str:
    return re.sub(r"<[^>]+>", "", html or "").strip()


def search_commons(query: str, limit: int = 6) -> list[Clip]:
    """Licensed video from Wikimedia Commons. No key required."""
    try:
        response = _polite(
            requests.get, COMMONS_API, headers=UA, timeout=30,
            params={
                "action": "query", "format": "json", "generator": "search",
                "gsrsearch": f"{query} filetype:video", "gsrlimit": limit,
                "gsrnamespace": 6, "prop": "imageinfo",
                "iiprop": "url|size|mime|extmetadata|duration",
            },
        )
        response.raise_for_status()
        pages = (response.json().get("query") or {}).get("pages", {})
    except Exception as exc:  # noqa: BLE001
        print(f"      ⚠️  Commons search failed: {str(exc)[:80]}")
        return []

    clips = []
    for page in pages.values():
        info = (page.get("imageinfo") or [{}])[0]
        meta = info.get("extmetadata") or {}
        url = info.get("url", "")
        if not url or not str(info.get("mime", "")).startswith("video"):
            continue
        clips.append(Clip(
            source="commons",
            title=page.get("title", ""),
            url=url,
            width=int(info.get("width") or 0),
            height=int(info.get("height") or 0),
            seconds=float(info.get("duration") or 0),
            licence=_clean(meta.get("LicenseShortName", {}).get("value", "")),
            credit=_clean(meta.get("Artist", {}).get("value", ""))[:60],
            page=info.get("descriptionurl", ""),
        ))
    return clips


def search_pexels(query: str, limit: int = 6, vertical: bool = True) -> list[Clip]:
    """Stock video from Pexels. Needs a free key; returns [] without one."""
    key = os.getenv("PEXELS_API_KEY", "")
    if not key:
        return []

    try:
        response = _polite(
            requests.get, PEXELS_API, headers={**UA, "Authorization": key}, timeout=30,
            params={"query": query, "per_page": limit,
                    "orientation": "portrait" if vertical else "landscape"},
        )
        response.raise_for_status()
        videos = response.json().get("videos", [])
    except Exception as exc:  # noqa: BLE001
        print(f"      ⚠️  Pexels search failed: {str(exc)[:80]}")
        return []

    clips = []
    for video in videos:
        # Smallest file that still clears the frame, not the largest available.
        # Pexels serves the master with no transcodes, so "biggest wins" meant
        # 60-90 MB downloads for two seconds of screen time — and three good
        # clips were skipped outright for exceeding the size cap when a 1080p
        # version of the same shot was sitting right there in the list.
        files = sorted(video.get("video_files", []),
                       key=lambda f: (f.get("height") or 0))
        floor = _min_height(vertical)
        best = next((f for f in files if (f.get("height") or 0) >= floor), None)
        best = best or (files[-1] if files else None)
        if not best:
            continue
        clips.append(Clip(
            source="pexels",
            title=(video.get("url", "").rstrip("/").rsplit("/", 1)[-1] or "pexels"),
            url=best.get("link", ""),
            width=int(best.get("width") or 0),
            height=int(best.get("height") or 0),
            seconds=float(video.get("duration") or 0),
            licence="Pexels licence",
            credit=(video.get("user") or {}).get("name", ""),
            page=video.get("url", ""),
        ))
    return clips


# Licences that a monetised YouTube upload can carry without argument.
#
# The one deliberately left out is share-alike. CC BY-SA requires derivative
# works to be released under the same licence, and a Short with a CC BY-SA clip
# cut into it is arguably a derivative — which would put the whole upload under
# CC BY-SA rather than YouTube's standard licence. Whether that argument would
# ever be made is not the point; there is plenty of public-domain and CC BY
# footage, so there is no reason to find out.
#
# Not legal advice. `FOOTAGE_ALLOW_SHARE_ALIKE=true` turns the filter off for
# anyone who has decided otherwise.
SAFE_LICENCE = re.compile(
    r"public domain|^cc0|^cc[ -]?by(?![ -]?sa)|pexels|pixabay|no restrictions",
    re.IGNORECASE,
)


def usable_licence(licence: str) -> bool:
    if os.getenv("FOOTAGE_ALLOW_SHARE_ALIKE", "false").lower() == "true":
        return True
    return bool(SAFE_LICENCE.search(licence or ""))


def search_pixabay(query: str, limit: int = 6, vertical: bool = True,
                   photos: bool = False) -> list[Clip]:
    """
    Pixabay video or stills. Needs a free key; returns [] without one.

    Its licence is closest to Pexels': commercial use allowed, attribution not
    required, and the same handful of sensible restrictions.

    The video endpoint accepts `orientation` and then ignores it — vertical,
    horizontal and unset return byte-identical hits, and roughly one in thirty
    of them is actually portrait. So the videos are asked for in bulk and left
    to `find` to sort out; only the photo endpoint honours the parameter.
    """
    key = os.getenv("PIXABAY_API_KEY", "")
    if not key:
        return []

    url = PIXABAY_PHOTOS if photos else PIXABAY_VIDEOS
    params = {"key": key, "q": query, "safesearch": "true",
              "per_page": max(3, limit) if photos else max(limit, 40)}
    if photos:
        params["orientation"] = "vertical" if vertical else "horizontal"

    try:
        response = _polite(requests.get, url, headers=UA, timeout=30, params=params)
        response.raise_for_status()
        hits = response.json().get("hits", [])
    except Exception as exc:  # noqa: BLE001
        print(f"      ⚠️  Pixabay search failed: {str(exc)[:80]}")
        return []

    clips = []
    for hit in hits:
        credit = hit.get("user", "")
        page = hit.get("pageURL", "")
        if photos:
            clips.append(Clip(
                source="pixabay", kind="image",
                title=f"pixabay-{hit.get('id')}",
                url=hit.get("largeImageURL") or hit.get("webformatURL", ""),
                width=int(hit.get("imageWidth") or 0),
                height=int(hit.get("imageHeight") or 0),
                seconds=0.0, licence="Pixabay licence", credit=credit, page=page,
            ))
            continue

        # Smallest stream that still clears the frame, same rule as Pexels.
        # Taking the biggest meant 4K masters downloaded for two seconds of
        # screen time, several of them over the size cap.
        streams = sorted((v for v in (hit.get("videos") or {}).values() if v.get("url")),
                         key=lambda v: (v.get("height") or 0))
        if not streams:
            continue
        tallest = streams[-1]
        floor = _min_height((tallest.get("height") or 0) >= (tallest.get("width") or 0))
        best = next((v for v in streams if (v.get("height") or 0) >= floor), tallest)
        clips.append(Clip(
            source="pixabay", kind="video",
            title=f"pixabay-{hit.get('id')}",
            url=best["url"],
            width=int(best.get("width") or 0),
            height=int(best.get("height") or 0),
            seconds=float(hit.get("duration") or 0),
            licence="Pixabay licence", credit=credit, page=page,
        ))
    return clips


def search_pexels_photos(query: str, limit: int = 6, vertical: bool = True) -> list[Clip]:
    """Stills from Pexels, using the same key as its video search."""
    key = os.getenv("PEXELS_API_KEY", "")
    if not key:
        return []

    try:
        response = _polite(
            requests.get, PEXELS_PHOTOS, headers={**UA, "Authorization": key},
            timeout=30,
            params={"query": query, "per_page": limit,
                    "orientation": "portrait" if vertical else "landscape"},
        )
        response.raise_for_status()
        photos = response.json().get("photos", [])
    except Exception as exc:  # noqa: BLE001
        print(f"      ⚠️  Pexels photo search failed: {str(exc)[:80]}")
        return []

    clips = []
    for photo in photos:
        src = photo.get("src") or {}
        clips.append(Clip(
            source="pexels", kind="image",
            title=(photo.get("url", "").rstrip("/").rsplit("/", 1)[-1] or "pexels"),
            url=src.get("original") or src.get("large2x") or src.get("large", ""),
            width=int(photo.get("width") or 0),
            height=int(photo.get("height") or 0),
            seconds=0.0, licence="Pexels licence",
            credit=photo.get("photographer", ""), page=photo.get("url", ""),
        ))
    return clips


def find_image(query: str, want_vertical: bool = True) -> list[Clip]:
    """A still from the free libraries, for when no footage fits."""
    clips = (search_pexels_photos(query, vertical=want_vertical)
             + search_pixabay(query, vertical=want_vertical, photos=True))
    usable = [c for c in clips
              if c.width >= 800 and c.height >= 800 and usable_licence(c.licence)]
    return sorted(usable, key=lambda c: (
        0 if c.vertical == want_vertical else 1, -min(c.height, 3000),
        _source_rank(c.source),
    ))


# Which library to reach for when two clips are otherwise equally suitable.
# A matter of taste, so it is a setting rather than a line of code: set
# FOOTAGE_SOURCE_ORDER to a comma-separated list to reorder it.
SOURCE_ORDER = [s.strip().lower() for s in os.getenv(
    "FOOTAGE_SOURCE_ORDER", "pexels,pixabay,commons").split(",") if s.strip()]


def _source_rank(source: str) -> int:
    try:
        return SOURCE_ORDER.index(source)
    except ValueError:
        return len(SOURCE_ORDER)


def find(query: str, want_vertical: bool = True) -> list[Clip]:
    """
    Search every available source and rank what comes back.

    Ranking is by usefulness for this edit, not by quality: something long
    enough to cover a beat, tall enough not to be cropped to nothing, and big
    enough to hold up on a phone.
    """
    clips = (search_pexels(query, vertical=want_vertical)
             + search_pixabay(query, vertical=want_vertical)
             + search_commons(query))

    usable, blocked = [], 0
    for clip in clips:
        if clip.seconds < MIN_SECONDS or not (clip.width and clip.height):
            continue
        if not usable_licence(clip.licence):
            blocked += 1
            continue
        usable.append(clip)

    if blocked:
        print(f"      ⚖️  {blocked} clip(s) skipped — share-alike licence")

    def rank(clip: Clip) -> tuple:
        return (
            0 if (clip.vertical == want_vertical) else 1,
            -min(clip.height, _min_height(want_vertical)),
            _source_rank(clip.source),
        )

    return sorted(usable, key=rank)


# Commons stores the master upload — routinely 60 to 200 MB for a minute of
# 1080p — and generates smaller transcodes beside it at a predictable path.
# Downloading the master to show two and a half seconds of it is absurd, and
# on the first real search every single candidate was skipped for size.
_COMMONS_FILE = re.compile(
    r"https://upload\.wikimedia\.org/wikipedia/commons/(\w)/(\w{2})/(.+)$"
)
TRANSCODE_HEIGHTS = (720, 1080, 480)


def _candidate_urls(clip: Clip) -> list[str]:
    """Smaller versions first, the original last."""
    clean = clip.url.split("?")[0]
    match = _COMMONS_FILE.match(clean) if clip.source == "commons" else None
    if not match:
        return [clip.url]

    prefix, pair, name = match.groups()
    base = f"https://upload.wikimedia.org/wikipedia/commons/transcoded/{prefix}/{pair}/{name}"
    return [f"{base}/{name}.{h}p.webm" for h in TRANSCODE_HEIGHTS] + [clean]


def download(clip: Clip, out_dir: Path) -> Path | None:
    """Fetch a clip to disk. Returns None rather than raising."""
    out_dir.mkdir(parents=True, exist_ok=True)
    safe = re.sub(r"[^a-zA-Z0-9]+", "-", clip.title)[:40].strip("-").lower()
    suffix = ".webm" if clip.kind == "video" else (
        Path(clip.url.split("?")[0]).suffix or ".jpg")
    path = out_dir / f"{clip.source}-{safe}{suffix}"

    if path.exists() and path.stat().st_size > 32768:
        clip.path = path
        return path

    last = ""
    for url in _candidate_urls(clip):
        try:
            with _polite(requests.get, url, headers=UA, stream=True, timeout=180) as response:
                if response.status_code != 200:
                    last = f"HTTP {response.status_code}"
                    continue
                size = int(response.headers.get("Content-Length") or 0)
                if size > MAX_BYTES:
                    last = f"{size // 1048576} MB"
                    continue
                with open(path, "wb") as handle:
                    for chunk in response.iter_content(1 << 20):
                        handle.write(chunk)
                break
        except Exception as exc:  # noqa: BLE001
            last = str(exc)[:60]
            path.unlink(missing_ok=True)
    else:
        print(f"      ⚠️  no usable file for {clip.title[:38]} ({last})")
        return None

    if path.stat().st_size < 32768:
        path.unlink(missing_ok=True)
        return None

    clip.path = path
    return path
