"""Central configuration for MediKiosk (SIH 2026 PS 26047).

Every path derives from this file's location, so the app runs correctly no
matter which directory you launch it from.

Two constants below are not preferences -- they are limits published by the
providers, and the code is wrong if it ignores them:

    SARVAM_TTS_MAX_CHARS   bulbul:v3 rejects longer text outright, so anything
                           longer must be split on sentence boundaries.
    STT_MIN_CONFIDENCE     a measured guard, not a stylistic one. Sarvam's
                           insertion rate on real Indian clinical audio is
                           ~39% in Hindi (arXiv 2512.10967) -- it invents words
                           that were never spoken. Nothing below this threshold
                           may become part of a patient's record unread.
"""

import os
import sys
from pathlib import Path


def _force_utf8_console() -> None:
    """Make stdout/stderr UTF-8 capable.

    The Windows console defaults to cp1252, which cannot encode Devanagari --
    so merely printing a Hindi prompt raises UnicodeEncodeError and takes the
    process down. For an app whose entire point is Indian languages that is a
    correctness bug, not a cosmetic one, so it is fixed once here rather than
    left to whoever remembers to set PYTHONIOENCODING.
    """
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            try:
                reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass


_force_utf8_console()

# --- Paths ---------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
TMP_DIR = BASE_DIR / "tmp"
WEB_DIR = BASE_DIR / "web"

DB_FILE = str(TMP_DIR / "medikiosk.db")      # the clinical record
AGNO_DB_FILE = str(TMP_DIR / "agno.db")      # agent sessions + workflow runs

MEDIA_DIR = TMP_DIR / "media"
TTS_CACHE_DIR = MEDIA_DIR / "tts"            # runtime-synthesised, disposable
UPLOAD_DIR = TMP_DIR / "uploads"             # scanned documents

# Pre-rendered prompt audio. Lives under web/ (not tmp/) because it is built
# once and shipped -- it is what lets the fixed script speak with no network.
PRERENDER_DIR = WEB_DIR / "audio"

# --- Models --------------------------------------------------------------
# Default is gemini, and that was decided by measurement, not preference.
#
# gemma4:31b-cloud is the only locally-available model with tools + vision +
# long context (`ollama show`), so it was the obvious pick. In practice it
# will not call a tool unless explicitly told to: across repeated identical
# runs of "chest pain and I can't breathe" it produced a caring reply, claimed
# in its own words to be recording the history, and called nothing -- leaving
# an emergency presentation with no red flag and no record at all. It calls
# tools correctly when asked to directly, so this is instruction-following,
# not plumbing. gemini-3.5-flash handled the same turn correctly first time.
#
# Ollama remains fully supported (set MEDIKIOSK_PROVIDER=ollama) and is the
# rate-limit fallback. Safety does NOT depend on this choice: the red-flag
# scan in api.py runs on every patient message regardless of model.
PROVIDER = os.getenv("MEDIKIOSK_PROVIDER", "gemini").strip().lower()
if PROVIDER not in {"ollama", "gemini"}:
    raise ValueError(f"MEDIKIOSK_PROVIDER must be 'ollama' or 'gemini', got {PROVIDER!r}")
OLLAMA_CHAT_MODEL = os.getenv("MEDIKIOSK_OLLAMA_CHAT", "gemma4:31b-cloud")
GEMINI_CHAT_MODEL = os.getenv("MEDIKIOSK_GEMINI_CHAT", "gemini-3.5-flash")

# MedGemma has vision but NO tool support, so it can never be a tool-using
# agent -- it is consulted through a plain function wrapper. The Q2_K quant is
# lossy; treat its output as a hint for the physician, never as a finding.
MEDGEMMA_MODEL = os.getenv(
    "MEDIKIOSK_MEDGEMMA", "hf.co/unsloth/medgemma-4b-it-GGUF:Q2_K_XL"
)

# --- Speech --------------------------------------------------------------
SPEECH_PROVIDER = os.getenv("MEDIKIOSK_SPEECH", "sarvam").strip().lower()

SARVAM_TTS_MODEL = os.getenv("MEDIKIOSK_SARVAM_TTS", "bulbul:v3")
SARVAM_STT_MODEL = os.getenv("MEDIKIOSK_SARVAM_STT", "saaras:v3")

# Hard provider limit for bulbul:v3 (v2 is 1500). Chunk above this.
SARVAM_TTS_MAX_CHARS = 2500
# mp3, not wav: multi-chunk wav needs the 44-byte RIFF header stripped from
# every chunk after the first. mp3 frames concatenate as-is.
SARVAM_AUDIO_CODEC = "mp3"
SARVAM_SAMPLE_RATE = 24000

# Reject a transcript below this and ask the patient to repeat. See module
# docstring -- this is what stops hallucinated symptoms entering the record.
STT_MIN_CONFIDENCE = float(os.getenv("MEDIKIOSK_STT_MIN_CONFIDENCE", "0.60"))

# Voices are OPAQUE HANDLES resolved per provider. Application code says
# "kiosk_female"; it must never pass a raw speaker name, pitch or pace,
# because none of those carry meaning across engines.
VOICES = {
    "kiosk_female": {"sarvam": "ritu"},
    "kiosk_male": {"sarvam": "shubh"},
}
DEFAULT_VOICE = "kiosk_female"

# The 11 languages bulbul:v3 can SPEAK. Sarvam STT understands 23, but a kiosk
# that cannot answer in the language it just understood is worse than one that
# never offered it -- so the speakable set is the supported set.
# (code, endonym shown on the touch UI, English name)
SUPPORTED_LANGUAGES = [
    ("hi-IN", "हिन्दी", "Hindi"),
    ("en-IN", "English", "English"),
    ("bn-IN", "বাংলা", "Bengali"),
    ("mr-IN", "मराठी", "Marathi"),
    ("te-IN", "తెలుగు", "Telugu"),
    ("ta-IN", "தமிழ்", "Tamil"),
    ("gu-IN", "ગુજરાતી", "Gujarati"),
    ("kn-IN", "ಕನ್ನಡ", "Kannada"),
    ("ml-IN", "മലയാളം", "Malayalam"),
    ("pa-IN", "ਪੰਜਾਬੀ", "Punjabi"),
    ("od-IN", "ଓଡ଼ିଆ", "Odia"),
]
LANGUAGE_CODES = [code for code, _, _ in SUPPORTED_LANGUAGES]
DEFAULT_LANGUAGE = "hi-IN"

# Languages the KIOSK UI is actually translated into. The picker offers only
# these, because a language whose buttons silently fall back to English is
# worse than one that is not offered -- the patient taps their own script and
# gets an English screen. The agent still CONVERSES in any of the 11 above
# (speech auto-detect handles that); this list gates the on-screen chrome.
# To add one: translate its block in web/i18n.json, then add the code here.
UI_LANGUAGES = ["hi-IN", "en-IN", "bn-IN"]

# --- Kiosk ---------------------------------------------------------------
KIOSK_ID = os.getenv("MEDIKIOSK_ID", "kiosk-01")
DEPARTMENT = os.getenv("MEDIKIOSK_DEPARTMENT", "Ayurveda OPD")

AGENT_ID = "kiosk"
AGENT_NAME = "MediKiosk Intake"
WORKFLOW_ID = "speak"
OS_PORT = int(os.getenv("MEDIKIOSK_PORT", "8047"))

# --- Vitals --------------------------------------------------------------
# Hardware is not in hand. "mock" keeps the kiosk card, the DB rows and the
# FHIR Observations genuinely exercised; "serial" is the drop-in for later.
VITALS_SOURCE = os.getenv("MEDIKIOSK_VITALS", "mock").strip().lower()
# Defaults match the sketch in heartrate.py: an Arduino UNO + MAX30102 at
# 9600 baud emitting "READY", "ERROR", or "<bpm>,<spo2>" per line.
SERIAL_PORT = os.getenv("MEDIKIOSK_SERIAL_PORT", "COM5")
SERIAL_BAUD = int(os.getenv("MEDIKIOSK_SERIAL_BAUD", "9600"))


def ensure_dirs() -> None:
    """Create every directory the app writes into."""
    for path in (TMP_DIR, MEDIA_DIR, TTS_CACHE_DIR, UPLOAD_DIR, PRERENDER_DIR):
        path.mkdir(parents=True, exist_ok=True)


def voice_for(handle: str, provider: str | None = None) -> str:
    """Resolve an opaque voice handle to a provider-specific speaker name."""
    provider = provider or SPEECH_PROVIDER
    try:
        return VOICES[handle][provider]
    except KeyError:
        raise ValueError(
            f"No {provider!r} voice for handle {handle!r}. "
            f"Known handles: {', '.join(sorted(VOICES))}"
        ) from None


def describe() -> str:
    """One-line summary of the active configuration, for startup banners."""
    chat = OLLAMA_CHAT_MODEL if PROVIDER == "ollama" else GEMINI_CHAT_MODEL
    return (
        f"provider={PROVIDER} chat={chat} speech={SPEECH_PROVIDER} "
        f"tts={SARVAM_TTS_MODEL} stt={SARVAM_STT_MODEL} "
        f"langs={len(SUPPORTED_LANGUAGES)} vitals={VITALS_SOURCE}"
    )
