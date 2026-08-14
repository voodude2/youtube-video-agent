"""
Fact check
==========
Read the finished narration back against the web and say which claims do not
hold up.

The writer is told never to invent a date, a name or an amount, and it obeys —
what it cannot do is know. It produces an `accuracy_note` asserting that its
own claims are documented, which is the writer marking its own work. On the
first real run that note said "documented public facts" about a clip that put
a strike in 1152 BC; grounded search puts it at circa 1159–1157.

So this is a second pass, with search switched on, that has no stake in the
script being right. It changes nothing on its own: it produces findings, the
findings go in `facts.json` and into the checks the app already shows, and a
person decides. An automated rewrite of a factual claim, on the strength of a
model's reading of a search result, would be a worse problem than the one it
solves.

Costs one grounded text call per run.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

from config import Config


@dataclass
class Finding:
    claim: str
    verdict: str          # supported | disputed | unverified
    note: str
    sources: list[str]

    @property
    def icon(self) -> str:
        return {"supported": "✅", "disputed": "❌", "unverified": "❔"}.get(
            self.verdict, "❔"
        )


PROMPT = """\
Below is the full narration of a short documentary. Check its factual claims
against current sources using search.

For every claim that carries a date, a number, a name, a place or a "first" —
anything a viewer could look up and find wrong — return one finding.

NARRATION:
{narration}

RULES
- Judge only what is asserted. Do not fault the script for what it leaves out,
  and do not rewrite it.
- `supported`: sources agree with the claim as stated.
- `disputed`: sources give a materially different figure, date or account. Say
  what they give instead. A rounding difference is not a dispute; 1152 against
  1159 is.
- `unverified`: you could not find sources either way. This is not a failure of
  the claim, and it must not be reported as one.
- Ignore stylistic phrasing, framing and adjectives entirely.
- Return a finding for EVERY checkable claim, including the ones that hold up —
  a claim marked `supported` is the useful half of this. Never return an empty
  list because everything was fine; that is indistinguishable from having
  checked nothing.
- Do not invent doubt. If sources agree, say `supported` and move on.
"""


def _schema():
    from pydantic import BaseModel, Field

    class _Finding(BaseModel):
        claim: str = Field(description="The claim as the narration states it.")
        verdict: str = Field(description="supported | disputed | unverified")
        note: str = Field(description="What the sources say. One sentence.")
        sources: list[str] = Field(description="Titles or domains, not full URLs.")

    class _Report(BaseModel):
        findings: list[_Finding]

    return _Report


def check(blueprint: dict, cfg: Config) -> list[Finding]:
    """Fact-check a finished script. Never raises — a failed check is not a run."""
    from google import genai
    from google.genai import types

    from modules.gemini import client

    narration = " ".join(
        s.get("narration", "") for s in blueprint.get("scenes", [])
    ).strip()
    if not narration:
        return []

    print(f"\n🔎  Fact-checking {len(narration.split())} words against search\n")

    # Two calls, and the split is the point. A grounded model answers in prose
    # with citations woven through it; asked for JSON at the same time it
    # returns prose anyway, or JSON with commentary around it, and the parse
    # fails — which it did on two runs out of three, silently enough to look
    # like "no claims found". So search does the checking and a second,
    # ungrounded call with a real schema does the shaping. The second one
    # invents nothing: it only has the first one's answer to work from.
    from modules import usage

    try:
        usage.record("grounded")
        response = client().models.generate_content(
            model=cfg.writer_model,
            contents=PROMPT.format(narration=narration),
            config=types.GenerateContentConfig(
                tools=[types.Tool(google_search=types.GoogleSearch())],
                temperature=0.0,
            ),
        )
    except Exception as exc:  # noqa: BLE001
        print(f"   ⚠️  could not fact-check: {str(exc)[:110]}")
        return []

    prose = (response.text or "").strip()
    if not prose:
        print("   ⚠️  the grounded check came back empty")
        return []

    try:
        shaped = client().models.generate_content(
            model=cfg.writer_model,
            contents=(
                "Convert this fact-check into structured findings. Copy its "
                "judgements exactly — do not re-evaluate anything, do not add "
                "claims it did not mention, and do not soften or sharpen a "
                f"verdict.\n\n{prose}"
            ),
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=_schema(),
                temperature=0.0,
            ),
        )
        data = json.loads(shaped.text)
    except Exception as exc:  # noqa: BLE001
        print(f"   ⚠️  could not structure the fact-check: {str(exc)[:110]}")
        return []

    # The model, asked for source names, hands back the opaque redirect URLs
    # the grounding tool gave it — useless to anyone reading the report. The
    # real titles are in the response's own metadata, so take them from there
    # and ignore what it claimed.
    titles: list[str] = []
    for candidate in response.candidates or []:
        meta = getattr(candidate, "grounding_metadata", None)
        for chunk in (getattr(meta, "grounding_chunks", None) or []):
            web = getattr(chunk, "web", None)
            name = (getattr(web, "title", "") or getattr(web, "domain", "")).strip()
            if name and name not in titles:
                titles.append(name)

    findings = []
    for item in data.get("findings", []):
        verdict = str(item.get("verdict", "")).lower().strip()
        if verdict not in ("supported", "disputed", "unverified"):
            verdict = "unverified"
        claimed = [s for s in (item.get("sources") or [])
                   if not str(s).startswith("http")]
        findings.append(Finding(
            claim=str(item.get("claim", ""))[:220],
            verdict=verdict,
            note=str(item.get("note", ""))[:300],
            sources=[str(s)[:80] for s in (claimed or titles)][:4],
        ))

    return findings


RESEARCH = """\
Research this subject for a short documentary, using search.

SUBJECT: {topic}

Return a factual brief the writer can rely on. Concretely:
- What happened, in order, with dates and figures.
- The specific numbers, names and places a script would want to cite.
- The single most surprising documented fact — the thing that makes this worth
  telling at all.
- Anything widely repeated about this that is wrong, so the script does not
  repeat it.
- How settled the record is: where sources agree, and where they do not.

Prose, no headings, under 400 words. Only what sources support — if something
is contested, say so rather than picking a side. If the subject is recent,
prefer what is established over what is still being reported.
"""


def research(topic: str, cfg: Config) -> str:
    """
    Gather grounded source material before a word of script is written.

    `--brief` has always existed and has always meant "the producer did the
    reading". That is the right shape for a subject you know, and useless for
    a recent one, where the writer's own knowledge stops at its cutoff and it
    has no way to know that it stopped.

    Returns a brief to hand the writer, or "" if search is unavailable. One
    grounded text call.
    """
    from google.genai import types

    from modules.gemini import client

    if not topic.strip():
        return ""

    from modules import usage

    print(f"\n🔎  Researching: {topic[:70]}\n")
    try:
        usage.record("grounded")
        response = client().models.generate_content(
            model=cfg.writer_model,
            contents=RESEARCH.format(topic=topic.strip()),
            config=types.GenerateContentConfig(
                tools=[types.Tool(google_search=types.GoogleSearch())],
                temperature=0.2,
            ),
        )
    except Exception as exc:  # noqa: BLE001 — a missing brief is not a failed run
        print(f"   ⚠️  could not research this one: {str(exc)[:110]}")
        return ""

    brief = (response.text or "").strip()
    if not brief:
        # Silence here used to look like success — the header printed, nothing
        # followed, and the writer went ahead ungrounded with no sign of it.
        print("   ⚠️  search came back empty — writing this one unresearched")
        return ""

    sources = []
    for candidate in response.candidates or []:
        meta = getattr(candidate, "grounding_metadata", None)
        for chunk in (getattr(meta, "grounding_chunks", None) or []):
            web = getattr(chunk, "web", None)
            title = (getattr(web, "title", "") or "").strip()
            if title and title not in sources:
                sources.append(title)

    print(f"   ✅ {len(brief.split())} words from {len(sources) or 'unknown'} source(s)")
    if sources:
        print(f"      {', '.join(sources[:5])}")
    return brief


def report(findings: list[Finding], path: Path | None = None) -> int:
    """Print the findings, save them, and return how many are disputed."""
    disputed = [f for f in findings if f.verdict == "disputed"]

    if not findings:
        # Ambiguous by construction, so say so rather than implying a clean
        # bill: an empty result means the check returned nothing, and that is
        # not the same as the script being right.
        print("   ⚠️  the check returned nothing — treat this as unchecked, "
              "not as verified")
        return 0
    for finding in findings:
        if finding.verdict == "supported":
            continue                      # the interesting ones are the others
        print(f"   {finding.icon} {finding.claim}")
        print(f"      {finding.note}")
        if finding.sources:
            print(f"      sources: {', '.join(finding.sources)}")

    supported = sum(1 for f in findings if f.verdict == "supported")
    print(f"\n   {supported} supported · {len(disputed)} disputed · "
          f"{len(findings) - supported - len(disputed)} unverified")

    if path:
        path.write_text(
            json.dumps([asdict(f) for f in findings], indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    return len(disputed)
