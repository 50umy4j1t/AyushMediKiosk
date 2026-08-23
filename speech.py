"""Speech in and speech out, behind one seam.

    transcribe(audio, mime)        -> TranscriptResult
    synthesize(text, language)     -> mp3 bytes
    synthesize_to_cache(...)       -> (Path, was_cached)

Only Sarvam is implemented. The seam exists because the problem statement
names Bhashini, and because the open-weight route (SraVaani for ASR,
Indic-Parler for TTS) is a documented migration -- see README.

WHAT LIVES HERE RATHER THAN IN A PROVIDER ADAPTER
Text normalisation, chunking, and the audio cache are provider-independent and
are most of the code. Keeping them above the adapter is what makes swapping
providers a config change rather than a rewrite.

THE CONFIDENCE GATE IS A SAFETY FEATURE, NOT A POLISH FEATURE
A 2026 audit of ASR on real Indian clinical interviews (arXiv 2512.10967)
measured Sarvam inserting text that was never spoken in ~39% of Hindi
utterances, and found patient speech harder than clinician speech -- exactly
this system's population. `TranscriptResult.trustworthy` is what stops an
invented symptom entering a patient's record unread. Callers must check it.

Honest limitation: Sarvam's REST API exposes `language_probability` (how sure
it is of the LANGUAGE), not a transcription confidence. It is a proxy, not a
measure of correctness. The real mitigation is reading the transcript back to
the patient for confirmation -- this gate only catches the worst cases.
"""

from __future__ import annotations

import hashlib
import io
import os
import re
from dataclasses import dataclass, field
from pathlib import Path

import config

# --- Result types --------------------------------------------------------


@dataclass
class TranscriptResult:
    text: str = ""
    language: str | None = None
    confidence: float | None = None      # language-detection proxy; see docstring
    segments: list | None = None         # None where the provider has none
    provider: str = ""
    duration_s: float | None = None
    error: str | None = None
    warnings: list[str] = field(default_factory=list)

    @property
    def trustworthy(self) -> bool:
        """False when this must be confirmed by the patient before being recorded."""
        return not self.error and bool(self.text.strip()) and not self.warnings


# --- Text preparation (provider-independent) -----------------------------

_MD_FENCE = re.compile(r"```.*?```", re.S)
_MD_INLINE_CODE = re.compile(r"`([^`]*)`")
_MD_IMAGE = re.compile(r"!\[[^\]]*\]\([^)]*\)")
_MD_LINK = re.compile(r"\[([^\]]*)\]\([^)]*\)")
_MD_HEADING = re.compile(r"^\s{0,3}#{1,6}\s*", re.M)
_MD_QUOTE = re.compile(r"^\s{0,3}>\s?", re.M)
_MD_BULLET = re.compile(r"^\s*[-*+]\s+", re.M)
_MD_ORDERED = re.compile(r"^\s*\d+[.)]\s+", re.M)
_MD_RULE = re.compile(r"^\s*([-*_])\s*(\1\s*){2,}$", re.M)
_MD_TABLE_SEP = re.compile(r"^\s*\|?[\s:|-]+\|[\s:|-]*$", re.M)
_MD_EMPHASIS = re.compile(r"(\*{1,3}|_{1,3}|~{2})(?=\S)(.*?)(?<=\S)\1", re.S)
_BARE_URL = re.compile(r"https?://\S+|www\.\S+")
_EMOJI = re.compile(
    "[\U0001F300-\U0001FAFF\U00002600-\U000027BF\U0001F000-\U0001F02F"
    "\U0000FE00-\U0000FE0F\U00002190-\U000021FF\U00002B00-\U00002BFF]+"
)


def strip_markdown(text: str) -> str:
    """Markdown (and other on-screen furniture) -> speakable plain text.

    Order matters: fences before inline code, images before links, table
    separators before the pipe pass. Emphasis runs last so its markers are
    still paired when we reach it.
    """
    if not text:
        return ""

    out = _MD_FENCE.sub(" ", text)
    out = _MD_IMAGE.sub(" ", out)
    out = _MD_LINK.sub(r"\1", out)          # keep the label, drop the URL
    out = _MD_TABLE_SEP.sub(" ", out)
    out = _MD_RULE.sub(" ", out)
    out = _MD_HEADING.sub("", out)
    out = _MD_QUOTE.sub("", out)
    out = _MD_BULLET.sub("", out)
    out = _MD_ORDERED.sub("", out)
    out = _MD_INLINE_CODE.sub(r"\1", out)
    out = _MD_EMPHASIS.sub(r"\2", out)
    out = _BARE_URL.sub(" ", out)           # nobody wants a URL read aloud
    out = _EMOJI.sub(" ", out)

    # Table rows become sentences rather than a wall of pipes.
    out = re.sub(r"^\s*\|(.+)\|\s*$",
                 lambda m: ", ".join(c.strip() for c in m.group(1).split("|") if c.strip()),
                 out, flags=re.M)
    out = out.replace("|", ", ")

    # A heading followed by its body needs a full stop, or TTS runs them together.
    out = re.sub(r"\n{2,}", ". ", out)
    out = re.sub(r"\s*\n\s*", ". ", out)
    out = re.sub(r"\s+", " ", out)
    out = re.sub(r"(?:\.\s*){2,}", ". ", out)
    out = re.sub(r"\s+([.,;:?!।])", r"\1", out)
    # A line ending in ':' followed by a inserted '.' reads as a stumble.
    out = re.sub(r"([:;,])\s*\.", r"\1", out)
    return out.strip(" .,;:")


# Hindi numerals 0-99. Indic TTS mispronounces digit strings, so we spell them.
_HI_ONES = ("शून्य", "एक", "दो", "तीन", "चार", "पाँच", "छह", "सात", "आठ", "नौ",
            "दस", "ग्यारह", "बारह", "तेरह", "चौदह", "पंद्रह", "सोलह", "सत्रह",
            "अठारह", "उन्नीस", "बीस", "इक्कीस", "बाईस", "तेईस", "चौबीस", "पच्चीस",
            "छब्बीस", "सत्ताईस", "अट्ठाईस", "उनतीस", "तीस", "इकतीस", "बत्तीस",
            "तैंतीस", "चौंतीस", "पैंतीस", "छत्तीस", "सैंतीस", "अड़तीस", "उनतालीस",
            "चालीस", "इकतालीस", "बयालीस", "तैंतालीस", "चौंतालीस", "पैंतालीस",
            "छियालीस", "सैंतालीस", "अड़तालीस", "उनचास", "पचास", "इक्यावन",
            "बावन", "तिरेपन", "चौवन", "पचपन", "छप्पन", "सत्तावन", "अट्ठावन",
            "उनसठ", "साठ", "इकसठ", "बासठ", "तिरेसठ", "चौंसठ", "पैंसठ", "छियासठ",
            "सड़सठ", "अड़सठ", "उनहत्तर", "सत्तर", "इकहत्तर", "बहत्तर", "तिहत्तर",
            "चौहत्तर", "पचहत्तर", "छिहत्तर", "सतहत्तर", "अठहत्तर", "उन्यासी",
            "अस्सी", "इक्यासी", "बयासी", "तिरासी", "चौरासी", "पचासी", "छियासी",
            "सत्तासी", "अठासी", "नवासी", "नब्बे", "इक्यानवे", "बानवे", "तिरानवे",
            "चौरानवे", "पंचानवे", "छियानवे", "सत्तानवे", "अट्ठानवे", "निन्यानवे")

_EN_ONES = ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight",
            "nine", "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen",
            "sixteen", "seventeen", "eighteen", "nineteen")
_EN_TENS = ("", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy",
            "eighty", "ninety")


def _en_number(n: int) -> str:
    if n < 20:
        return _EN_ONES[n]
    if n < 100:
        tens, ones = divmod(n, 10)
        return _EN_TENS[tens] + (f" {_EN_ONES[ones]}" if ones else "")
    hundreds, rest = divmod(n, 100)
    head = f"{_EN_ONES[hundreds]} hundred"
    return f"{head} {_en_number(rest)}" if rest else head


def spell_numbers(text: str, language_code: str) -> str:
    """Replace standalone integers with words.

    Every Indic TTS engine on the market mishandles digit strings, and a kiosk
    reading a token number or a dose wrongly is worse than one that is slow.
    Only bare integers are touched -- decimals, dates and anything glued to a
    unit ('500mg') are left alone, because rewriting those does more harm.
    Languages without a table here pass through unchanged, by design.
    """
    if language_code.startswith("hi"):
        table = lambda n: _HI_ONES[n] if n < 100 else None       # noqa: E731
    elif language_code.startswith("en"):
        table = lambda n: _en_number(n) if n < 1000 else None    # noqa: E731
    else:
        return text

    def repl(match: re.Match) -> str:
        word = table(int(match.group(0)))
        return word if word else match.group(0)

    # Blocked when the number is part of a decimal ("12.5"), a date or ratio
    # ("2026-08-23", "1/2"), a percentage, or a dose ("500mg"). NOT blocked by
    # a sentence-final full stop -- "your token is 47." must still be spoken as
    # words, and an earlier version of this pattern silently skipped exactly
    # that case because it could not tell a decimal point from a full stop.
    return re.sub(
        r"(?<![\d.,:/-])\d{1,3}(?!\d|[.,:/]\d|%|\s*(?:mg|ml|kg|g|mcg))",
        repl, text)


# Devanagari danda and double danda are sentence terminators. Omitting them
# would make every Hindi paragraph one unsplittable "sentence".
_SENTENCE_END = re.compile(r"(?<=[.!?।॥])\s+")


def chunk_for_tts(text: str, limit: int = config.SARVAM_TTS_MAX_CHARS) -> list[str]:
    """Split text into pieces the TTS endpoint will accept.

    bulbul:v3 rejects anything over 2500 characters outright, so this is a
    provider limit, not a tuning knob. Splits on sentence boundaries; a single
    over-long sentence is broken on whitespace rather than mid-word.
    """
    text = (text or "").strip()
    if not text:
        return []
    if len(text) <= limit:
        return [text]

    chunks: list[str] = []
    current = ""
    for sentence in _SENTENCE_END.split(text):
        if len(sentence) > limit:
            if current:
                chunks.append(current.strip())
                current = ""
            piece = ""
            for word in sentence.split():
                # A single token longer than the limit has no whitespace to
                # break on -- slice it, or we would emit an over-limit chunk
                # and the request would simply be rejected.
                while len(word) > limit:
                    if piece:
                        chunks.append(piece.strip())
                        piece = ""
                    chunks.append(word[:limit])
                    word = word[limit:]
                if len(piece) + len(word) + 1 > limit:
                    chunks.append(piece.strip())
                    piece = word
                else:
                    piece = f"{piece} {word}".strip()
            current = piece
            continue

        if len(current) + len(sentence) + 1 > limit:
            chunks.append(current.strip())
            current = sentence
        else:
            current = f"{current} {sentence}".strip()

    if current.strip():
        chunks.append(current.strip())
    return [c for c in chunks if c]


# --- Sarvam adapter ------------------------------------------------------

_client = None


def _sarvam():
    """Lazily build the Sarvam client.

    Lazy so that importing this module (or running the ontology self-check)
    works with no key present. The key is read from the environment and never
    logged or echoed.
    """
    global _client
    if _client is None:
        # SARVAM_KEY is the name used here; SARVAM_API_KEY is accepted too
        # because Sarvam's own docs use that spelling.
        key = os.getenv("SARVAM_KEY") or os.getenv("SARVAM_API_KEY")
        if not key:
            raise RuntimeError(
                "SARVAM_KEY is not set. Export it, or copy .env.example to "
                ".env and add it there."
            )
        from sarvamai import SarvamAI
        _client = SarvamAI(api_subscription_key=key)
    return _client


def key_present() -> bool:
    """Whether a Sarvam key is configured. Never returns or logs the value."""
    return bool(os.getenv("SARVAM_KEY") or os.getenv("SARVAM_API_KEY"))


def _sarvam_transcribe(audio: bytes, mime: str, language: str) -> TranscriptResult:
    import base64  # noqa: F401  (kept local; only the SDK path is used below)

    suffix = {"audio/webm": "webm", "audio/ogg": "ogg", "audio/wav": "wav",
              "audio/x-wav": "wav", "audio/mpeg": "mp3", "audio/mp4": "m4a",
              "audio/flac": "flac"}.get(mime.split(";")[0].strip(), "webm")

    # The SDK infers the upload filename from .name; a BytesIO without one is
    # rejected by the multipart encoder.
    buffer = io.BytesIO(audio)
    buffer.name = f"utterance.{suffix}"

    response = _sarvam().speech_to_text.transcribe(
        file=buffer,
        model=config.SARVAM_STT_MODEL,
        language_code=language,
    )

    return TranscriptResult(
        text=(getattr(response, "transcript", "") or "").strip(),
        language=getattr(response, "language_code", None),
        confidence=getattr(response, "language_probability", None),
        segments=None,                       # not offered on the REST path
        provider="sarvam",
    )


def _is_rate_limit(exc: Exception) -> bool:
    text = f"{type(exc).__name__} {exc}".lower()
    return ("429" in text or "rate limit" in text or "too many requests" in text
            or "quota" in text)


def _sarvam_synthesize(text: str, language_code: str, speaker: str) -> bytes:
    import base64
    import time

    audio = b""
    for chunk in chunk_for_tts(text):
        # bulbul:v3 allows 30 requests/minute on the free tier. A bulk
        # prerender walks straight into that, so back off and retry rather
        # than losing the chunk -- a half-rendered prompt set is worse than a
        # slow one, and the credit is already spent either way.
        for attempt in range(5):
            try:
                response = _sarvam().text_to_speech.convert(
                    text=chunk,
                    model=config.SARVAM_TTS_MODEL,
                    language_code=language_code,
                    speaker=speaker,
                    speech_sample_rate=config.SARVAM_SAMPLE_RATE,
                    output_audio_codec=config.SARVAM_AUDIO_CODEC,
                )
                break
            except Exception as exc:
                if not _is_rate_limit(exc) or attempt == 4:
                    raise
                time.sleep(2 ** attempt * 2)      # 2s, 4s, 8s, 16s
        # Sarvam returns a LIST of base64 strings, not raw bytes. Joining
        # before decoding is required -- decoding each separately and
        # concatenating produces corrupt audio.
        audio += base64.b64decode("".join(response.audios))
    return audio


# --- Public API ----------------------------------------------------------

# Rough upper bound on human speech. Sarvam's failure mode is inserting words
# that were never said, and a transcript far longer than the audio could
# possibly contain is the cheapest way to catch it.
_MAX_CHARS_PER_SECOND = 28


def transcribe(audio: bytes, mime: str = "audio/webm", *,
               language: str = "unknown",
               duration_s: float | None = None) -> TranscriptResult:
    """Transcribe one utterance.

    `language="unknown"` asks Sarvam to auto-detect, which is what lets the
    kiosk answer in whatever language the patient chose to speak. Open-weight
    models cannot do this -- they need an explicit code -- which is why the
    kiosk also carries a language selector.

    Always check `.trustworthy` before recording the text against a patient.
    """
    if not audio:
        return TranscriptResult(error="no audio received", provider=config.SPEECH_PROVIDER)

    if config.SPEECH_PROVIDER != "sarvam":
        return TranscriptResult(
            error=f"speech provider {config.SPEECH_PROVIDER!r} is not implemented; "
                  "only 'sarvam' is available",
            provider=config.SPEECH_PROVIDER,
        )

    try:
        result = _sarvam_transcribe(audio, mime, language)
    except Exception as exc:
        return TranscriptResult(error=str(exc), provider="sarvam")

    result.duration_s = duration_s

    if not result.text:
        result.warnings.append("empty transcript")
    if result.confidence is not None and result.confidence < config.STT_MIN_CONFIDENCE:
        result.warnings.append(
            f"low language confidence ({result.confidence:.2f} < "
            f"{config.STT_MIN_CONFIDENCE:.2f})"
        )
    if duration_s and duration_s > 0:
        rate = len(result.text) / duration_s
        if rate > _MAX_CHARS_PER_SECOND:
            result.warnings.append(
                f"transcript implausibly long for {duration_s:.1f}s of audio "
                f"({rate:.0f} chars/s) -- possible hallucination"
            )
    return result


def synthesize(text: str, language_code: str = config.DEFAULT_LANGUAGE, *,
               voice: str = config.DEFAULT_VOICE) -> bytes:
    """Text -> mp3 bytes. Chunks internally; the caller passes whole text."""
    if config.SPEECH_PROVIDER != "sarvam":
        raise NotImplementedError(
            f"speech provider {config.SPEECH_PROVIDER!r} is not implemented"
        )
    speaker = config.voice_for(voice, "sarvam")
    return _sarvam_synthesize(text, language_code, speaker)


def translate(text: str, target_language_code: str,
              source_language_code: str = "en-IN") -> str:
    """Translate a fixed prompt into another supported language.

    Used only by --prerender. English and Hindi prompt text is hand-authored in
    ontology.py; the other nine languages are machine-translated once, at build
    time, and the result is written into the manifest so a clinician can review
    and correct it. Nothing here runs during a patient's visit.
    """
    if target_language_code == source_language_code:
        return text
    response = _sarvam().text.translate(
        input=text,
        source_language_code=source_language_code,
        target_language_code=target_language_code,
        mode="formal",              # clinical prompts, not chat
        numerals_format="native",
    )
    return (getattr(response, "translated_text", "") or "").strip() or text


def cache_key(text: str, language_code: str, voice: str) -> str:
    raw = f"{config.SPEECH_PROVIDER}|{config.SARVAM_TTS_MODEL}|{language_code}|{voice}|{text}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:32]


def synthesize_to_cache(text: str, language_code: str = config.DEFAULT_LANGUAGE, *,
                        voice: str = config.DEFAULT_VOICE,
                        directory: Path | None = None) -> tuple[Path, bool]:
    """Synthesize unless we already have this exact audio. Returns (path, cached).

    Not an optimisation. Sarvam's free tier allows 30 TTS requests per minute,
    and a kiosk that speaks every turn will hit that during a demo. Caching
    also makes "say that again" free, and is what lets --prerender ship the
    fixed prompts as files.
    """
    config.ensure_dirs()
    directory = directory or config.TTS_CACHE_DIR
    directory.mkdir(parents=True, exist_ok=True)

    key = cache_key(text, language_code, voice)
    path = directory / f"{key}.{config.SARVAM_AUDIO_CODEC}"
    if path.exists() and path.stat().st_size > 0:
        return path, True

    audio = synthesize(text, language_code, voice=voice)
    path.write_bytes(audio)

    # Record it so the cache is inspectable and the demo can prove no second
    # HTTP call happened.
    try:
        import db
        conn = db.connect()
        try:
            conn.execute(
                "INSERT OR REPLACE INTO tts_cache "
                "(hash, text, language_code, speaker, model, path, bytes, created_at) "
                "VALUES (?,?,?,?,?,?,?,?)",
                (key, text[:500], language_code, voice, config.SARVAM_TTS_MODEL,
                 str(path), len(audio), db.now()),
            )
            conn.commit()
        finally:
            conn.close()
    except Exception:
        pass  # the audio file is the source of truth; the row is bookkeeping

    return path, False


def _sdk_literals(method, param: str) -> set[str]:
    """Pull the accepted values for a parameter out of the SDK's type hints."""
    import inspect
    import typing

    annotation = inspect.signature(method).parameters[param].annotation
    values: set[str] = set()
    for arg in typing.get_args(annotation):
        if typing.get_origin(arg) is typing.Literal:
            values.update(typing.get_args(arg))
    return values


def _check_against_sdk() -> int:
    """Confirm every configured language, voice and codec is one the SDK allows.

    Offline -- it reads the SDK's own type annotations, spends nothing, and
    needs no API key.
    """
    try:
        from sarvamai import SarvamAI
        convert = SarvamAI(api_subscription_key="offline-check").text_to_speech.convert
    except Exception as exc:
        print(f"SKIP sdk check ({exc})")
        return 0

    failures = 0
    checks = (
        ("language_code", set(config.LANGUAGE_CODES), "configured languages"),
        ("speaker", {config.voice_for(h, "sarvam") for h in config.VOICES}, "voices"),
        ("output_audio_codec", {config.SARVAM_AUDIO_CODEC}, "codec"),
        ("model", {config.SARVAM_TTS_MODEL}, "tts model"),
    )
    for param, ours, label in checks:
        allowed = _sdk_literals(convert, param)
        if not allowed:
            continue                       # SDK stopped annotating; nothing to check
        if unknown := ours - allowed:
            print(f"FAIL {label}: {sorted(unknown)} not accepted by the Sarvam SDK")
            failures += 1
    return failures


def _self_check() -> int:
    """python speech.py -- exercises everything that needs no network."""
    failures = 0

    messy = (
        "## Your summary\n\n"
        "Here is **what** I heard, with a [link](https://example.com/x) and `code`:\n\n"
        "- Chest pain for *2* days\n"
        "- Fever 🤒\n\n"
        "| Test | Value |\n|---|---|\n| Hb | 9.1 |\n\n"
        "```\nnot spoken\n```\n"
        "See https://example.com for more."
    )
    spoken = strip_markdown(messy)
    for banned in ("**", "##", "```", "|", "http", "[", "🤒", "- "):
        if banned in spoken:
            print(f"FAIL strip_markdown left {banned!r} in: {spoken!r}")
            failures += 1
    if "not spoken" in spoken:
        print("FAIL strip_markdown kept fenced code")
        failures += 1
    if "what I heard" not in spoken:
        print(f"FAIL strip_markdown lost the text: {spoken!r}")
        failures += 1

    long_text = ("यह एक लंबा वाक्य है। " * 400).strip()
    chunks = chunk_for_tts(long_text)
    if not chunks or any(len(c) > config.SARVAM_TTS_MAX_CHARS for c in chunks):
        print(f"FAIL chunking produced an over-limit chunk: "
              f"{[len(c) for c in chunks][:5]}")
        failures += 1
    if len(chunks) < 2:
        print("FAIL long Devanagari text was not split (danda not handled?)")
        failures += 1
    rejoined = "".join(chunks).replace(" ", "")
    if rejoined != long_text.replace(" ", ""):
        print("FAIL chunking lost or altered text")
        failures += 1

    one_word = "क" * (config.SARVAM_TTS_MAX_CHARS + 500)
    if any(len(c) > config.SARVAM_TTS_MAX_CHARS for c in chunk_for_tts(one_word)):
        print("FAIL a single over-long token was not hard-split")
        failures += 1

    if spell_numbers("टोकन 47", "hi-IN") != "टोकन सैंतालीस":
        print(f"FAIL hindi numbers: {spell_numbers('टोकन 47', 'hi-IN')!r}")
        failures += 1
    if spell_numbers("token 47", "en-IN") != "token forty seven":
        print(f"FAIL english numbers: {spell_numbers('token 47', 'en-IN')!r}")
        failures += 1
    for keep in ("500mg", "12.5", "2026-08-23", "50%", "1/2"):
        if spell_numbers(keep, "en-IN") != keep:
            print(f"FAIL number spelling touched {keep!r} -> "
                  f"{spell_numbers(keep, 'en-IN')!r}")
            failures += 1
    # Sentence-final numbers must still be spoken as words.
    if spell_numbers("Your token is 47.", "en-IN") != "Your token is forty seven.":
        print(f"FAIL sentence-final number: "
              f"{spell_numbers('Your token is 47.', 'en-IN')!r}")
        failures += 1

    a = cache_key("नमस्ते", "hi-IN", "kiosk_female")
    if a == cache_key("नमस्ते", "en-IN", "kiosk_female"):
        print("FAIL cache key ignores language")
        failures += 1
    if a == cache_key("नमस्ते", "hi-IN", "kiosk_male"):
        print("FAIL cache key ignores voice")
        failures += 1

    # Validate our config against what the provider SDK actually accepts.
    # This is free, offline, and catches a typo'd speaker or an unsupported
    # language now rather than as a 400 in front of a demo audience.
    failures += _check_against_sdk()

    print(f"spoken form: {spoken[:90]}...")
    print(f"chunks     : {len(chunks)} (max {max(len(c) for c in chunks)} chars)")
    print("OK" if not failures else f"{failures} FAILURE(S)")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(_self_check())
