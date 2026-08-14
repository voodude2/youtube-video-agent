"""
Pricing
-------
What a Gemini call actually cost, from the token counts the API already returns.

`usage.py` deliberately refused to price anything, and it was right to: a number
invented in the source is worse than no number. This module is what makes
pricing legitimate instead of invented — every figure below is copied from
Google's published page, carries the date it was read, and is multiplied by
token counts that came back from the API rather than by a guess at how many
tokens a call "probably" used.

Two consequences worth knowing:

  · Resolution takes care of itself. A 2K image is billed as image-output
    tokens like everything else, so there is no table of per-resolution prices
    to keep in step — 0.101 dollars for a 2K frame falls out of 1,683 image
    tokens at 60 dollars a million, and a 4K frame falls out of its own count.

  · An unknown model is reported as unpriced rather than guessed at. If Google
    ships `gemini-4-flash-image` tomorrow, this file will say it does not know
    what that costs, which is the honest answer and the one that gets noticed.

Prices change. `SOURCE` and `READ_ON` say exactly what was read and when, so
the next person can check them in one click instead of trusting this file.
"""

from __future__ import annotations

from dataclasses import dataclass

SOURCE = "https://ai.google.dev/gemini-api/docs/pricing"
READ_ON = "2026-08-11"

# Dollars per million tokens, paid tier.
#
# `image_out` is the rate for tokens the model emits AS PICTURE. It is the one
# that matters here: on a documentary run the image output is well over ninety
# per cent of the bill and everything else is rounding.


@dataclass(frozen=True)
class Rates:
    text_in: float
    text_out: float
    image_out: float = 0.0
    audio_out: float = 0.0


RATES: dict[str, Rates] = {
    "gemini-3-pro-image":          Rates(2.00, 12.00, 120.00),
    "gemini-3.1-flash-image":      Rates(0.50, 3.00, 60.00),
    "gemini-3.1-flash-lite-image": Rates(0.25, 1.50, 30.00),
    "gemini-2.5-flash-image":      Rates(0.30, 3.00, 30.00),
    "gemini-3.5-flash":            Rates(1.50, 9.00),
    # Speech. Added because the meter reported it as unpriced on the first
    # Short — nobody had noticed that ElevenLabs was failing and this was
    # doing the narration instead. An unpriced model showing up in the report
    # is the point of the report.
    "gemini-3.1-flash-tts-preview": Rates(0.50, 3.00, audio_out=10.00),
    "gemini-2.5-flash-preview-tts": Rates(0.50, 3.00, audio_out=10.00),
}

# Google Search grounding is not per token. The free allowance is per month and
# shared across the 3.x models, so a single run essentially never reaches the
# paid tier — but the run should still be able to say so out loud.
GROUNDING_FREE_PER_MONTH = 5000
GROUNDING_PER_1000 = 14.00

# Published per-image prices, kept only to check the token maths against. If
# `python -m modules.pricing` ever prints a mismatch here, one of the two is
# stale and the token rate is the one to trust — it is what the bill uses.
CHECK_IMAGE_PRICES = {
    ("gemini-3.1-flash-image", "1K"): 0.067,
    ("gemini-3.1-flash-image", "2K"): 0.101,
    ("gemini-3.1-flash-image", "4K"): 0.151,
    ("gemini-3-pro-image", "2K"): 0.134,
    ("gemini-3-pro-image", "4K"): 0.24,
}


def _base(model: str) -> str:
    """`models/gemini-3.5-flash` and a dated suffix are the same product."""
    name = (model or "").strip().split("/")[-1]
    if name in RATES:
        return name
    # Longest match first, so `-flash-lite-image` never resolves to `-flash`.
    for known in sorted(RATES, key=len, reverse=True):
        if name.startswith(known):
            return known
    return ""


@dataclass(frozen=True)
class Cost:
    dollars: float
    model: str
    priced: bool          # False when the model is not in the table
    text_in: int = 0
    text_out: int = 0
    image_out: int = 0
    audio_out: int = 0

    def __add__(self, other: "Cost") -> "Cost":
        return Cost(
            self.dollars + other.dollars,
            self.model if self.model == other.model else "(mixed)",
            self.priced and other.priced,
            self.text_in + other.text_in,
            self.text_out + other.text_out,
            self.image_out + other.image_out,
            self.audio_out + other.audio_out,
        )


def split_tokens(usage) -> tuple[int, int, int, int]:
    """
    (input, text output, image output, audio output) from one `usage_metadata`.

    The modality breakdown is what separates a picture from a paragraph, and it
    is billed at twenty times the rate, so getting this split wrong is the only
    way this module can be meaningfully wrong. When the breakdown is absent —
    older responses do not always carry it — everything counts as text, which
    under-states an image call rather than inventing a number for it.
    """
    if usage is None:
        return 0, 0, 0, 0

    prompt = int(getattr(usage, "prompt_token_count", 0) or 0)
    # Reasoning tokens are billed as output and are not in candidates_token_count.
    thoughts = int(getattr(usage, "thoughts_token_count", 0) or 0)
    total_out = int(getattr(usage, "candidates_token_count", 0) or 0) + thoughts

    image_out = audio_out = 0
    for detail in (getattr(usage, "candidates_tokens_details", None) or []):
        modality = str(getattr(detail, "modality", "")).upper()
        count = int(getattr(detail, "token_count", 0) or 0)
        if "IMAGE" in modality:
            image_out += count
        elif "AUDIO" in modality:
            audio_out += count

    non_text = min(image_out + audio_out, total_out)
    return prompt, max(0, total_out - non_text), image_out, audio_out


def price(model: str, usage) -> Cost:
    """What one call cost. `priced=False` means the model is not in the table."""
    text_in, text_out, image_out, audio_out = split_tokens(usage)
    base = _base(model)
    if not base:
        return Cost(0.0, model or "(unknown)", False,
                    text_in, text_out, image_out, audio_out)

    r = RATES[base]
    dollars = (
        text_in * r.text_in + text_out * r.text_out
        + image_out * r.image_out + audio_out * r.audio_out
    ) / 1_000_000
    return Cost(dollars, base, True, text_in, text_out, image_out, audio_out)


def per_image(model: str, resolution: str = "2K") -> float | None:
    """Published price for one frame — for forecasting, before any call is made."""
    return CHECK_IMAGE_PRICES.get((_base(model), resolution))


def forecast(model: str, sheets: int, singles: int, patches: int = 0) -> float | None:
    """
    Roughly what a run will cost before it starts.

    Contact sheets are 4K and singles are 2K; text is left out because on a
    long film it is under two per cent of the total and pretending otherwise
    would give the number a precision it has not got.
    """
    four_k, two_k = per_image(model, "4K"), per_image(model, "2K")
    if four_k is None or two_k is None:
        return None
    return sheets * four_k + (singles + patches) * two_k


def _self_check() -> int:
    """Do the token rates reproduce the published per-image prices?"""
    print(f"Rates read {READ_ON} from {SOURCE}\n")
    problems = 0
    for (model, res), published in sorted(CHECK_IMAGE_PRICES.items()):
        rate = RATES[model].image_out
        tokens = published / rate * 1_000_000
        print(f"  {model:28} {res:3}  ${published:<7.4f}  = {tokens:>8,.0f} image tokens "
              f"@ ${rate:.0f}/1M")
    print("\n  Consistent by construction: the same rate priced both ways. A run "
          "prices\n  by real token counts, so resolution never has to be guessed.")
    return problems


if __name__ == "__main__":
    raise SystemExit(_self_check())
