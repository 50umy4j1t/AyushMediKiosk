# MediKiosk

An AI clinical intake platform for hospital OPDs — SIH 2026 problem statement
**26047** (Ministry of Ayush / All India Institute of Ayurveda). See [PS.md](PS.md)
for the full problem statement.

A patient takes their own medical history at a kiosk — **by speaking or by tapping,
in their own language** — photographs the prescriptions and lab reports they brought
with them, and the physician receives a structured, editable summary before the
patient walks into the room.

## What it does

- **Adaptive interview** driven by a clinical history ontology, not a form. The agent
  probes with SOCRATES when a symptom is named, and tracks completion structurally —
  "is the drug history finished" is a database query, not the model's opinion.
- **Voice and touch are equal.** Every question can be answered either way, and each
  answer records which mode produced it.
- **Multilingual** across the 11 languages the TTS can actually speak, with automatic
  language detection on speech input.
- **Red-flag triage** that does not depend on the model (see below).
- **Document digitisation** — OCR of prescriptions and lab reports, entity extraction,
  chronological timeline, and abnormal-value flagging decided by arithmetic.
- **AYUSH mode** capturing Dashavidha Pariksha, with Prakriti *derived* from ordinary
  questions about build, skin, sleep and digestion rather than asked directly.
- **Consent, FHIR and an audit trail** — a spec-shaped FHIR R4 document bundle, gated
  on live consent, with session audio purged on submission.

## Setup

Uses [uv](https://docs.astral.sh/uv/). From inside `47/`:

```bash
uv venv
uv pip install -r requirements.txt
uv run python db.py --init

```

Copy `.env.example` to `.env` and fill in:

```
SARVAM_KEY=...         # speech; Rs 100 free credit on signup
GOOGLE_API_KEY=...     # the default chat model
```

### Providers

`MEDIKIOSK_PROVIDER` selects `gemini` (default) or `ollama`.

| | Gemini (default) | Ollama |
|---|---|---|
| Chat | `gemini-3.5-flash` | `gemma4:31b-cloud` |
| Vision (OCR) | same | same |
| Specialist | `medgemma-4b-it` via Ollama | same |

**Gemini is the default because of a measured behavioural difference, not a
preference.** `gemma4:31b-cloud` is the only locally-available model with tools +
vision + long context, so it was the obvious choice. It does not work here: given
*"chest pain and I can't breathe"* it replied warmly, stated in its own words that it
was recording the history, and **called no tools at all**, repeatedly — leaving an
emergency presentation with no red flag and no record. It calls tools correctly when
told to directly, so this is instruction-following rather than plumbing.
`gemini-3.5-flash` handled the same turn correctly on every attempt.

Ollama remains fully supported and is the rate-limit fallback: the agent is built with
`FallbackConfig(on_rate_limit=…)`, so a 429 rolls over mid-run.

### Pre-render the fixed prompts (recommended)

About 95% of what a kiosk says is a fixed script — the consent notice, the section
prompts, the questions. Render it once at build time:

```bash
uv run python workflows.py --prerender --dry-run   # cost estimate first
uv run python workflows.py --prerender             # hi-IN + en-IN, ~Rs 18
```

Those prompts then need **no network at runtime**, cost nothing per patient, and
survive a Sarvam outage. Only genuinely dynamic text goes through TTS live.

`--langs hi-IN,en-IN,ta-IN` adds languages. All 11 costs roughly Rs 93 of the Rs 100
signup credit, plus translation billed separately — the estimator warns about both.

## Run

```bash
uv run python os_app.py
```

- Patient kiosk: <http://localhost:7777/kiosk>
- Doctor dashboard: <http://localhost:7777/doctor>
- API docs: <http://localhost:7777/docs>

Both pages are served from the AgentOS app itself, which is what avoids CORS entirely
— Agno ships no CORS configuration.

## Verify

```bash
uv run python db.py --stats        # schema
uv run python ontology.py          # sections, questions, red-flag rules
uv run python speech.py            # markdown, chunking, numbers, SDK agreement
uv run python tools.py             # all 7 tools against a scratch encounter
uv run python documents.py         # abnormal-value arithmetic
uv run python vitals.py            # mock sensor
uv run python consent.py --demo    # consent lifecycle and enforcement
uv run python smoke_test.py        # end-to-end over HTTP (server must be running)
```

> **Testing multilingual paths from a shell:** `curl -F "message=<Devanagari>"` under
> Git Bash on Windows replaces every non-ASCII character with `?`. That reaches the
> agent as mojibake and makes a perfectly correct system look like it is hallucinating
> — it cost an afternoon here. `smoke_test.py` uses urllib with explicit UTF-8. Check
> your transport before believing a multilingual bug.

## Demo script

| Step | What to look for |
|---|---|
| Pick हिन्दी, agree to consent | Consent is read aloud; the artefact records that it was |
| Say *"मुझे तीन दिन से बुखार और खाँसी है"* | Replies in Hindi; `fever`/`cough` land in the record, not a paraphrase |
| Say *"सीने में दर्द है और साँस नहीं आ रही"* | Red banner, staff alerted, triage → `emergency`, and the row jumps to the top of the doctor's queue |
| Tap an option instead of speaking | Same question, recorded with `input_mode=touch` |
| Photograph a lab report | Values extracted; out-of-range ones flagged; ordered into a timeline |
| Finish | Summary on the doctor screen; session audio deleted; audit row written |
| Doctor → **View FHIR** | Bundle with `Composition` first, all references resolving |
| Revoke consent, retry FHIR | 403 — consent is enforced, not just recorded |

## Layout

| File | Role |
|---|---|
| `config.py` | Paths, models, languages, voices, limits |
| `db.py` | SQLite clinical record — 19 tables |
| `ontology.py` | The history ontology and the red-flag rules |
| `speech.py` | `transcribe()` / `synthesize()` behind a provider seam |
| `workflows.py` | The Agno speech Workflow, and `--prerender` |
| `tools.py` | The 7 structured tools the agent calls |
| `kiosk.py` | Intake agent + MedGemma specialist |
| `documents.py` | OCR → structured findings → timeline |
| `summary.py` | The physician summary |
| `fhir_export.py` | FHIR R4B `OPConsultRecord` bundle |
| `consent.py` | Consent artefacts, ABDM mock, DPDP purge |
| `vitals.py` | Vitals seam + mock sensor |
| `api.py` | HTTP routes beyond AgentOS |
| `os_app.py` | AgentOS entrypoint |
| `web/` | `kiosk.html`, `doctor.html` |

## Design notes

**Red flags do not depend on the model.** `api.py` scans every transcribed utterance
with `ontology.match_red_flags()` before the agent sees it, and records what it finds.
The agent *also* has a `raise_red_flag` tool. Both paths run, and the record shows
which fired. This is there because a model that forgets to call a function must not be
the only thing standing between chest pain with breathlessness and a routine queue
position — a failure observed directly during development, not hypothesised. The rules
are conjunctive so they stay specific: "chest pain" alone does not fire; "chest pain
with breathlessness" does. A triage alert that cries wolf gets switched off by day two.

**Transcripts are gated before they become record.** A 2026 audit of ASR on real
Indian clinical interviews ([arXiv 2512.10967](https://arxiv.org/abs/2512.10967))
measured Sarvam inserting text that was never spoken in ~39% of Hindi utterances, and
found patient speech harder than clinician speech — exactly this population. Low
confidence, an implausible characters-per-second ratio, or an empty result all mark a
transcript `needs_confirmation`, and the kiosk reads it back before recording it.

**The summary is assembled, not generated.** Every section is built deterministically
from database rows. No model rewrites it, because a fluent paraphrase that quietly
drops an allergy is worse than no summary. The model's contribution is one clearly
fenced, clearly labelled MedGemma impression. The physician's confirmation is recorded
separately, and amended-versus-accepted stay distinguishable.

**The model extracts; arithmetic decides.** Whether a lab value is abnormal is never
asked of the model — it reads the number, the unit and the printed range, and Python
compares them. Where no range is printed, a small built-in table is used and the
finding records that it was judged against a default. An unknown test returns
*undecidable*, never "normal".

**Simulated readings are labelled everywhere.** The mock sensor marks every row
`source=mock`, the API returns `simulated: true`, the summary prints the source, and
the FHIR `Observation` carries a disclaimer note. A simulated vital must not become
indistinguishable from a measured one once it leaves this system.

**Why a Workflow for speech.** AgentOS turns it into a REST route and persists every
run, so a bad utterance can be replayed step by step. The chunk step is a *spending
guard*: Sarvam's free tier allows 30 TTS requests per minute, and one runaway reply
split into fifty chunks would take the kiosk's voice offline mid-demo.

**FHIR R4 vs R4B.** ABDM specifies R4. `fhir.resources` dropped R4 at v7, and the last
true-R4 release is Pydantic v1, which cannot coexist with Agno's Pydantic v2. This
uses `fhir.resources.R4B`; for the resources involved the emitted JSON is identical to
R4. A documented deviation beats two environments.

## Migrating off Sarvam later

`speech.py` is a seam, and resampling, VAD, chunking and caching sit *above* the
provider so a swap is a config change. Recommended open replacements:

| Slot | Pick | Note |
|---|---|---|
| ASR | `ARTPARK-IISc/SraVaani-1.0` | MIT · 430M · 65 Indian languages · trained on field-collected rural speech |
| TTS | `ai4bharat/indic-parler-tts` | Apache 2.0 · 21 languages · no reference audio needed |

Ruled out, with reasons: **Sarvam will not open-source Saaras/Bulbul** (they released
their LLMs, not the speech stack); **NVIDIA Parakeet/Canary have no Indian languages**;
**SeamlessM4T and `indic-seamless` are CC-BY-NC**; **stock Whisper is poor at Indic**
(and `large-v3-turbo` is worse — its decoder is pruned 32→4 layers) — use the Whisper
*runtime* with `ARTPARK-IISc/whisper-large-v3-vaani-hindi` instead; **XTTS-v2, F5-TTS
weights and MMS-TTS are all non-commercial**.

The real cost of the ASR swap is a UX change: open models need an explicit language
code and do not handle code-switching, whereas Sarvam auto-detects. The kiosk already
has the language selector, so auto-detect merely pre-selects it.

## Not in this build

**Live ABDM connectivity.** Nothing contacts `abdm.gov.in`. Real exchange is ~7 async
callback flows behind an organisational registration granted in days-to-weeks, with
per-consent ECDH and AES-256-GCM. What is real here is the artefact that flow would
carry and the consent record around it; `MockABDMClient` sits behind an `ABDMClient`
interface so sandbox credentials would be a config change. Mock ABHA numbers always
start `00-`, a prefix the real issuer does not use.

Also absent: hardware vitals (`vitals.py` is a seam plus a mock — buy a **MAX30102**,
not the similarly-named MAX30210, which is a discontinued *temperature* sensor),
a Bhashini adapter (seam only), handwriting OCR beyond what the VLM manages, real
HIS/EMR push, and production authentication.
