"""
Usage
=====
Count what a run actually called, and say so at the end.

"Free mode" turned out to mean free of *scene images* — the thumbnail was
still generated, the script still cost seven structured calls on a long film,
and the fact check still made a grounded search request, which is billed at a
different and higher rate than ordinary text. None of that was visible
anywhere, so a run that felt free arrived on the bill as about a dollar.

It used to refuse to price any of it, on the grounds that prices change and a
number invented here would be worse than no number. That was the right
instinct and the wrong conclusion: the counts were never the problem, the
made-up rates were. Every Gemini response carries exact token counts and the
pipeline was discarding them, so the only available answer was a guess.

Now `modules.gemini` meters the client, this module keeps the real token
totals, and `modules.pricing` multiplies them by rates copied from Google's
published page with the date they were read. Nothing is estimated. A model
that is not in the rate table is reported as unpriced rather than guessed at,
which is the same principle as before — just applied to the part that is
genuinely unknown instead of to all of it.
"""

from __future__ import annotations

import threading
from collections import Counter

_lock = threading.Lock()
_calls: Counter = Counter()
# model -> [calls, input, text output, image output, audio output] tokens
_tokens: dict[str, list[int]] = {}

# What each kind of call is, in a phrase, for the summary.
KINDS = {
    "image": "image generations",
    "image_grid": "contact sheets (4 shots each)",
    "text": "text calls",
    "grounded": "grounded search calls — billed separately and higher",
    "vision": "vision calls",
    "tts": "narration lines",
    "sfx": "sound effects",
    "music": "music beds",
    "stock": "stock downloads (free)",
}


def record(kind: str, n: int = 1) -> None:
    with _lock:
        _calls[kind] += n


def record_call(model: str, usage_metadata) -> None:
    """One metered Gemini call, with the token counts it actually reported."""
    from modules import pricing

    text_in, text_out, image_out, audio_out = pricing.split_tokens(usage_metadata)
    with _lock:
        row = _tokens.setdefault(model or "(unknown)", [0, 0, 0, 0, 0])
        row[0] += 1
        row[1] += text_in
        row[2] += text_out
        row[3] += image_out
        row[4] += audio_out


def reset() -> None:
    with _lock:
        _calls.clear()
        _tokens.clear()


def tally() -> dict[str, int]:
    with _lock:
        return dict(_calls)


def spend() -> tuple[float, bool]:
    """(dollars, everything_priced) for the run so far."""
    from modules import pricing

    total, complete = 0.0, True
    with _lock:
        rows = dict(_tokens)
    for model, (_, text_in, text_out, image_out, audio_out) in rows.items():
        rates = pricing.RATES.get(pricing._base(model))
        if rates is None:
            complete = False
            continue
        total += (text_in * rates.text_in
                  + text_out * rates.text_out
                  + image_out * rates.image_out
                  + audio_out * rates.audio_out) / 1_000_000
    return total, complete


def report() -> None:
    """Print what this run called. Nothing is priced; the counts are the point."""
    counts = tally()
    if not counts:
        return

    print("\n🧾  API calls this run")
    for kind, label in KINDS.items():
        if counts.get(kind):
            print(f"   {counts[kind]:4d}  {label}")

    extra = {k: v for k, v in counts.items() if k not in KINDS}
    for kind, count in extra.items():
        print(f"   {count:4d}  {kind}")

    paid = sum(v for k, v in counts.items() if k != "stock")
    print(f"\n   {paid} billable call(s).")

    _report_spend()


def _report_spend() -> None:
    """What the metered calls actually cost, per model, from real token counts."""
    from modules import pricing

    with _lock:
        rows = dict(_tokens)
    if not rows:
        return

    print(f"\n💵  Cost — token counts from the API, rates read {pricing.READ_ON}")
    unpriced = []
    for model, (calls, text_in, text_out, image_out, audio_out) in sorted(rows.items()):
        rates = pricing.RATES.get(pricing._base(model))
        if rates is None:
            unpriced.append(f"{model} ({calls} call(s))")
            continue
        dollars = (text_in * rates.text_in
                   + text_out * rates.text_out
                   + image_out * rates.image_out
                   + audio_out * rates.audio_out) / 1_000_000
        detail = f"{text_in:,} in"
        if text_out:
            detail += f" · {text_out:,} text out"
        if image_out:
            detail += f" · {image_out:,} image out"
        if audio_out:
            detail += f" · {audio_out:,} audio out"
        print(f"   ${dollars:7.4f}  {model:30} {calls:3} call(s)   {detail}")

    total, complete = spend()
    print(f"   {'':-<7}")
    print(f"   ${total:7.4f}  TOTAL")
    for name in unpriced:
        print(f"      ⚠️  {name} is not in the rate table — not counted above")
    if not complete:
        print(f"      add it to modules/pricing.py, or check {pricing.SOURCE}")
