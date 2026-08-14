"""
One Gemini client, shared
=========================
`genai.Client()` instances share an underlying HTTP transport. Building a new
one per call and letting the old one fall out of scope can close that transport
under a client still in use — which surfaces as the baffling
"Cannot send a request, as the client has been closed".

Everything that talks to Gemini goes through `client()` instead.

The client also carries a request timeout. Without one, a single stalled
connection blocks its thread forever: a run can sit for half an hour on one
unanswered image call with nothing in the log to say why. Better to fail that
call and let the retry logic deal with it.
"""

import os
from functools import lru_cache

# Generous — a 2K image can legitimately take a while — but finite.
TIMEOUT_MS = int(float(os.getenv("GEMINI_TIMEOUT", 180)) * 1000)

# Calls whose response carries a `usage_metadata` worth billing.
_METERED = ("generate_content", "generate_images")


class _MeteredModels:
    """
    `client().models`, with the meter running.

    Every response already carries exact token counts and the pipeline threw
    all of them away, which is why the only honest answer to "what did that
    cost" used to be a guess. Metering here rather than at the ten call sites
    means a new call site is counted the day it is written, instead of the day
    somebody notices it is missing from the total.
    """

    def __init__(self, inner):
        self._inner = inner

    def __getattr__(self, name):
        attr = getattr(self._inner, name)
        if name not in _METERED or not callable(attr):
            return attr

        def metered(*args, **kwargs):
            response = attr(*args, **kwargs)
            try:
                from modules import usage

                usage.record_call(
                    kwargs.get("model") or (args[0] if args else ""),
                    getattr(response, "usage_metadata", None),
                )
            except Exception:  # noqa: BLE001 — accounting must never break a run
                pass
            return response

        return metered


class _MeteredClient:
    def __init__(self, inner):
        self._inner = inner

    @property
    def models(self):
        return _MeteredModels(self._inner.models)

    def __getattr__(self, name):
        return getattr(self._inner, name)


@lru_cache(maxsize=1)
def client():
    from google import genai
    from google.genai import types

    return _MeteredClient(
        genai.Client(http_options=types.HttpOptions(timeout=TIMEOUT_MS))
    )
