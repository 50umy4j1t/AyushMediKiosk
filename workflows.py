"""The speech Workflow: agent text -> clean speakable text -> Sarvam TTS.

    python workflows.py --say "नमस्ते" --lang hi-IN
    python workflows.py --say "..." --dry-run          # no API call, shows the plan
    python workflows.py --prerender                    # build the fixed prompt audio
    python workflows.py --prerender --langs hi-IN,en-IN,ta-IN
    python workflows.py --prerender --dry-run          # cost estimate first

Three steps, each a plain Python callable:

    strip markdown -> chunk -> synthesize

WHY A WORKFLOW AND NOT A FUNCTION
AgentOS turns it into `POST /workflows/speak/runs` for free, persists every
run so a bad utterance can be replayed step by step, and gives the pipeline
somewhere obvious to grow -- a translate step, or a Condition that skips
synthesis in touch-only mode. The browser calls it after each agent reply and
plays the returned audio_url.

THE CHUNK STEP IS A SPENDING GUARD, NOT BOOKKEEPING
Sarvam's free tier allows 30 TTS requests per minute. One runaway agent reply
split into fifty chunks would exhaust that in a single turn and take the kiosk
offline mid-demo. The chunk step refuses to spend more than MAX_CHUNKS
requests on one utterance.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from agno.workflow import Step, Workflow
from agno.workflow.types import StepInput, StepOutput

import config
import db
import ontology
import speech

# One utterance should never cost more than this many TTS requests. A kiosk
# question is a sentence or two; anything past this is a runaway reply, and
# truncating it is better than losing the voice channel for the next minute.
MAX_CHUNKS = 8

# Sarvam TTS pricing, for --dry-run estimates. Rs 30 per 10,000 characters.
RUPEES_PER_10K_CHARS = 30.0


def _meta(step_input: StepInput) -> dict:
    """Run-level context, delivered to every step via additional_data.

    Arrives as a dict in-process, but as a raw JSON STRING when the workflow
    is driven over `POST /workflows/speak/runs` (AgentOS form-encodes the body
    and does not decode this field). Handle both, or every HTTP-driven run
    dies on the first `.get`.
    """
    data = step_input.additional_data or {}
    if isinstance(data, str):
        try:
            data = json.loads(data)
        except (ValueError, TypeError):
            return {}
    return data if isinstance(data, dict) else {}


# --- Steps ---------------------------------------------------------------


def strip_markdown_step(step_input: StepInput) -> StepOutput:
    """Agent markdown -> plain text a voice can actually read.

    Also spells out bare integers, because every Indic TTS engine mangles
    digit strings and a kiosk misreading a token number or a dose is worse
    than one that is slow.
    """
    raw = step_input.get_input_as_string() or ""
    language = _meta(step_input).get("language_code", config.DEFAULT_LANGUAGE)

    plain = speech.strip_markdown(raw)
    plain = speech.spell_numbers(plain, language)

    return StepOutput(
        content=plain,
        success=bool(plain.strip()),
        error=None if plain.strip() else "nothing speakable left after cleaning",
    )


def chunk_step(step_input: StepInput) -> StepOutput:
    """Split to the provider's 2500-char limit, and refuse to overspend."""
    previous = step_input.previous_step_content
    # A failed upstream step hands its error message down as content. Chunking
    # and then SPEAKING that error is far worse than staying silent.
    if not isinstance(previous, str) or not previous.strip():
        return StepOutput(content={"text": "", "chunks": []}, success=False,
                          error="no usable text from the previous step")
    text = previous.strip()

    chunks = speech.chunk_for_tts(text)
    truncated = False
    if len(chunks) > MAX_CHUNKS:
        chunks = chunks[:MAX_CHUNKS]
        text = " ".join(chunks)
        truncated = True

    return StepOutput(content={
        "text": text,
        "chunks": chunks,
        "count": len(chunks),
        "characters": len(text),
        "truncated": truncated,
    })


def synthesize_step(step_input: StepInput) -> StepOutput:
    """Synthesize (or reuse cached audio) and return a URL the page can play."""
    data = step_input.previous_step_content or {}
    if not isinstance(data, dict) or not data.get("text"):
        return StepOutput(content={"audio_url": None}, success=False,
                          error="nothing to synthesize")

    meta = _meta(step_input)
    language = meta.get("language_code", config.DEFAULT_LANGUAGE)
    voice = meta.get("voice", config.DEFAULT_VOICE)
    text = data["text"]

    if meta.get("dry_run"):
        return StepOutput(content={
            "audio_url": None, "text": text, "language_code": language,
            "voice": voice, "cached": False, "dry_run": True,
            "would_cost_requests": data.get("count"),
            "would_cost_rupees": round(
                len(text) / 10_000 * RUPEES_PER_10K_CHARS, 3),
        })

    try:
        path, cached = speech.synthesize_to_cache(text, language, voice=voice)
    except Exception as exc:
        # Speech is an enhancement, never a blocker: the kiosk still shows the
        # question on screen and still accepts a touch answer. Fail loudly in
        # the response, quietly in the UI.
        return StepOutput(content={"audio_url": None, "text": text},
                          success=False, error=f"tts failed: {exc}")

    return StepOutput(content={
        "audio_url": f"/media/tts/{path.name}",
        "text": text,
        "language_code": language,
        "voice": voice,
        "cached": cached,
        # A cached hit costs zero requests -- worth surfacing, it is the whole
        # reason the kiosk survives the rate limit.
        "requests_spent": 0 if cached else data.get("count", 1),
        "truncated": data.get("truncated", False),
        "bytes": path.stat().st_size,
    })


speak = Workflow(
    id=config.WORKFLOW_ID,
    name="Speak",
    description="Turn an agent reply into kiosk speech: strip markdown, chunk "
                "to the TTS limit, synthesize with caching.",
    db=db.agno_db(),
    steps=[
        Step(name="Strip markdown", executor=strip_markdown_step),
        Step(name="Chunk", executor=chunk_step),
        Step(name="Synthesize", executor=synthesize_step),
    ],
)


def say(text: str, language_code: str = config.DEFAULT_LANGUAGE, *,
        voice: str = config.DEFAULT_VOICE, dry_run: bool = False) -> dict:
    """Run the workflow in-process. Used by api.py and the CLI."""
    output = speak.run(
        input=text,
        additional_data={"language_code": language_code, "voice": voice,
                         "dry_run": dry_run},
    )
    content = output.content
    return content if isinstance(content, dict) else {"audio_url": None,
                                                      "text": str(content)}


# --- Prerender -----------------------------------------------------------


def _prompt_text(english: str, hindi: str, language: str) -> str:
    """Text for one prompt in one language.

    English and Hindi are hand-authored in ontology.py. Everything else is
    machine-translated once here, at build time, and written into the manifest
    so it can be reviewed and corrected by someone who speaks the language --
    rather than being generated fresh, unreviewed, in front of a patient.
    """
    if language.startswith("en"):
        return english
    if language.startswith("hi"):
        return hindi
    return speech.translate(english, language, source_language_code="en-IN")


def prerender(languages: list[str], *, mode: str = "ayush",
              voice: str = config.DEFAULT_VOICE, dry_run: bool = False) -> int:
    """Build the fixed prompt audio that ships with the kiosk.

    Roughly 95% of what a kiosk says is a fixed script. Rendering it once at
    build time means the interview's own prompts need no network at runtime,
    cost nothing per patient, and survive a Sarvam outage. Only genuinely
    dynamic text -- the agent's follow-up questions, the read-back
    confirmation -- goes through TTS live.
    """
    prompts = ontology.all_prompts(mode)
    config.ensure_dirs()

    total_chars = 0
    plan: list[tuple[str, str, str]] = []      # (key, language, text)
    for language in languages:
        for key, english, hindi in prompts:
            text = english if language.startswith("en") else hindi
            total_chars += len(text)           # estimate before translation
            plan.append((key, language, text))

    est = total_chars / 10_000 * RUPEES_PER_10K_CHARS
    print(f"prompts   : {len(prompts)} per language")
    print(f"languages : {', '.join(languages)}")
    print(f"requests  : {len(plan)}")
    print(f"characters: ~{total_chars:,}")
    print(f"est. cost : ~Rs {est:.0f}  (Rs {RUPEES_PER_10K_CHARS:.0f} per 10k chars)")
    if est > 100:
        print("  NOTE: this exceeds the Rs 100 signup credit. Narrow --langs.")
    if extra := [l for l in languages if not l.startswith(("en", "hi"))]:
        # Only English and Hindi prompt text is authored; the rest go through
        # /translate first, which is billed separately and is NOT in the figure
        # above. Say so rather than letting the estimate read as the total.
        print(f"  NOTE: {len(extra)} language(s) need translation first "
              f"({', '.join(extra)}) -- billed separately, not counted above.")
    if dry_run:
        print("\n--dry-run: nothing synthesized, nothing spent.")
        return 0

    manifest_path = config.PRERENDER_DIR / "manifest.json"
    manifest: dict = {"prompts": {}}
    if manifest_path.exists():
        try:
            manifest = json.loads(manifest_path.read_text("utf-8"))
        except Exception:
            manifest = {"prompts": {}}
    manifest.setdefault("prompts", {})

    built = reused = failed = 0
    for index, (key, english, hindi) in enumerate(prompts, start=1):
        entry = manifest["prompts"].setdefault(key, {})
        for language in languages:
            try:
                text = _prompt_text(english, hindi, language)
                directory = config.PRERENDER_DIR / language
                path, cached = speech.synthesize_to_cache(
                    text, language, voice=voice, directory=directory)
            except Exception as exc:
                print(f"  FAIL {key} [{language}]: {exc}")
                failed += 1
                continue

            entry[language] = {
                "text": text,
                "file": f"{language}/{path.name}",
            }
            reused += cached
            built += not cached
        print(f"[{index}/{len(prompts)}] {key}")

    manifest["voice"] = voice
    manifest["model"] = config.SARVAM_TTS_MODEL
    manifest["languages"] = sorted(
        {lang for entry in manifest["prompts"].values() for lang in entry}
    )
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\nbuilt {built}   reused {reused}   failed {failed}")
    print(f"manifest: {manifest_path}")
    return 1 if failed else 0


# --- CLI -----------------------------------------------------------------


def _arg(name: str, default: str | None = None) -> str | None:
    argv = sys.argv
    if name in argv:
        index = argv.index(name)
        if index + 1 < len(argv):
            return argv[index + 1]
    return default


def main() -> int:
    args = set(sys.argv[1:])
    dry_run = "--dry-run" in args

    if "--prerender" in args:
        raw = _arg("--langs", "hi-IN,en-IN") or ""
        languages = [lang.strip() for lang in raw.split(",") if lang.strip()]
        if unknown := [l for l in languages if l not in config.LANGUAGE_CODES]:
            print(f"unsupported language(s): {unknown}")
            print(f"supported: {', '.join(config.LANGUAGE_CODES)}")
            return 2
        return prerender(languages, mode=_arg("--mode", "ayush") or "ayush",
                         dry_run=dry_run)

    text = _arg("--say")
    if not text:
        print(__doc__)
        return 2

    language = _arg("--lang", config.DEFAULT_LANGUAGE) or config.DEFAULT_LANGUAGE
    if language not in config.LANGUAGE_CODES:
        print(f"unsupported language {language!r}; "
              f"supported: {', '.join(config.LANGUAGE_CODES)}")
        return 2

    result = say(text, language, voice=_arg("--voice", config.DEFAULT_VOICE)
                 or config.DEFAULT_VOICE, dry_run=dry_run)
    print(json.dumps(result, ensure_ascii=False, indent=2))

    if result.get("audio_url"):
        print(f"\nfile: {config.TTS_CACHE_DIR / Path(result['audio_url']).name}")
        print("cached (no HTTP call)" if result.get("cached") else
              f"synthesized, {result.get('requests_spent')} request(s) spent")
    return 0 if result.get("audio_url") or dry_run else 1


if __name__ == "__main__":
    raise SystemExit(main())
