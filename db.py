"""SQLite clinical record for MediKiosk.

    python db.py --init     create the schema (idempotent)
    python db.py --stats    row counts per table
    python db.py --reset    DESTRUCTIVE: drop the file and recreate

The schema is deliberately verbose. It is not a log of chat turns -- it *is*
the clinical history structure the problem statement asks for, and both the
physician summary and the FHIR bundle are projections of it. A question the
schema cannot answer is a question the physician cannot answer either.

File-backed from the start. The obvious prior art here used
sqlite3.connect(":memory:"), which silently discarded every patient record on
restart while a separate create_db.py wrote a file nothing ever read.
"""

import json
import sqlite3
import sys
from datetime import datetime, timezone
from typing import Any, Iterable

import config

# --- Vocabularies --------------------------------------------------------
# Kept as plain tuples rather than CHECK constraints: a kiosk that refuses to
# record an unanticipated answer is worse than one that records it oddly.

HISTORY_SECTIONS = (
    "chief_complaint", "hpi", "past_medical", "past_surgical",
    "drug", "allergy", "family", "personal", "ros", "ayush",
)
INPUT_MODES = ("voice", "touch")
TRIAGE_LEVELS = ("routine", "urgent", "emergency")
ENCOUNTER_STATUS = ("in_progress", "submitted", "seen", "cancelled")
DOC_TYPES = ("prescription", "lab_report", "discharge_summary", "imaging", "other")
FINDING_KINDS = ("diagnosis", "medication", "lab_value", "procedure")


SCHEMA = """
PRAGMA journal_mode = WAL;

-- ---------------------------------------------------------------- people
CREATE TABLE IF NOT EXISTS patients (
    id                     INTEGER PRIMARY KEY AUTOINCREMENT,
    abha_number            TEXT UNIQUE,          -- 14 digits, mocked
    abha_address           TEXT,                 -- name@sbx
    name                   TEXT NOT NULL,
    dob                    TEXT,
    age                    INTEGER,
    sex                    TEXT,                 -- male|female|other, FHIR-aligned
    gender                 TEXT,                 -- self-described, may differ
    phone                  TEXT,
    address_line           TEXT,
    district               TEXT,
    state                  TEXT,
    pincode                TEXT,
    preferred_language     TEXT,                 -- BCP-47, e.g. hi-IN
    occupation             TEXT,
    marital_status         TEXT,
    blood_group            TEXT,
    height_cm              REAL,
    weight_kg              REAL,
    emergency_contact_name TEXT,
    emergency_contact_phone TEXT,
    created_at             TEXT NOT NULL,
    updated_at             TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_patients_phone ON patients(phone);
CREATE INDEX IF NOT EXISTS idx_patients_name  ON patients(name);

-- ------------------------------------------------------------ the visit
CREATE TABLE IF NOT EXISTS encounters (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    patient_id      INTEGER NOT NULL REFERENCES patients(id) ON DELETE CASCADE,
    kiosk_id        TEXT,
    department      TEXT,
    visit_type      TEXT,                        -- new|followup
    token_number    TEXT,
    chief_complaint TEXT,
    language_used   TEXT,
    triage_level    TEXT DEFAULT 'routine',
    status          TEXT NOT NULL DEFAULT 'in_progress',
    session_id      TEXT,                        -- links to the agent session
    started_at      TEXT NOT NULL,
    completed_at    TEXT,
    submitted_at    TEXT,
    seen_at         TEXT
);
CREATE INDEX IF NOT EXISTS idx_enc_patient ON encounters(patient_id);
CREATE INDEX IF NOT EXISTS idx_enc_started ON encounters(started_at);
CREATE INDEX IF NOT EXISTS idx_enc_status  ON encounters(status);

-- --------------------------------------------------- the interview itself
-- One row per answered slot. EAV rather than a wide table so ontology.py can
-- grow new questions without a migration, and so "which sections are still
-- unanswered" stays a query rather than a judgement call.
CREATE TABLE IF NOT EXISTS history_items (
    id                INTEGER PRIMARY KEY AUTOINCREMENT,
    encounter_id      INTEGER NOT NULL REFERENCES encounters(id) ON DELETE CASCADE,
    section           TEXT NOT NULL,
    question_key      TEXT NOT NULL,
    question_text     TEXT,
    answer_text       TEXT,
    answer_structured TEXT,                      -- JSON
    input_mode        TEXT,                      -- voice|touch
    confidence        REAL,                      -- ASR confidence, NULL for touch
    language          TEXT,
    asked_at          TEXT NOT NULL,
    UNIQUE(encounter_id, question_key)
);
CREATE INDEX IF NOT EXISTS idx_hist_enc ON history_items(encounter_id, section);

-- SOCRATES: the structured pain/symptom probe behind the HPI.
CREATE TABLE IF NOT EXISTS hpi_socrates (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    encounter_id INTEGER NOT NULL REFERENCES encounters(id) ON DELETE CASCADE,
    complaint    TEXT,
    site         TEXT,
    onset        TEXT,
    character    TEXT,
    radiation    TEXT,
    associations TEXT,
    time_course  TEXT,
    exacerbating TEXT,
    relieving    TEXT,
    severity     INTEGER,                        -- 0-10
    recorded_at  TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_socrates_enc ON hpi_socrates(encounter_id);

CREATE TABLE IF NOT EXISTS symptoms (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    encounter_id   INTEGER NOT NULL REFERENCES encounters(id) ON DELETE CASCADE,
    name           TEXT NOT NULL,
    body_system    TEXT,
    duration_value REAL,
    duration_unit  TEXT,                         -- hours|days|weeks|months|years
    severity       TEXT,
    progression    TEXT,                         -- improving|stable|worsening
    notes          TEXT,
    recorded_at    TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_symptoms_enc ON symptoms(encounter_id);

-- ------------------------------------------------- longitudinal, per patient
CREATE TABLE IF NOT EXISTS conditions (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    patient_id   INTEGER NOT NULL REFERENCES patients(id) ON DELETE CASCADE,
    encounter_id INTEGER REFERENCES encounters(id) ON DELETE SET NULL,
    name         TEXT NOT NULL,
    icd10_code   TEXT,
    category     TEXT,                           -- chronic|past|family
    relation     TEXT,                           -- for family: mother|father|sibling|...
    onset_date   TEXT,
    status       TEXT,                           -- active|resolved|unknown
    source       TEXT,                           -- conversation|document
    notes        TEXT,
    recorded_at  TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_cond_patient ON conditions(patient_id, category);

CREATE TABLE IF NOT EXISTS surgeries (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    patient_id   INTEGER NOT NULL REFERENCES patients(id) ON DELETE CASCADE,
    encounter_id INTEGER REFERENCES encounters(id) ON DELETE SET NULL,
    procedure    TEXT NOT NULL,
    year         INTEGER,
    hospital     TEXT,
    notes        TEXT,
    recorded_at  TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_surg_patient ON surgeries(patient_id);

CREATE TABLE IF NOT EXISTS medications (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    patient_id   INTEGER NOT NULL REFERENCES patients(id) ON DELETE CASCADE,
    encounter_id INTEGER REFERENCES encounters(id) ON DELETE SET NULL,
    document_id  INTEGER,                        -- set when read off a scan
    source       TEXT,                           -- conversation|document
    name         TEXT NOT NULL,
    generic_name TEXT,
    strength     TEXT,
    dose         TEXT,
    route        TEXT,
    frequency    TEXT,
    timing       TEXT,                           -- before/after food, bedtime...
    start_date   TEXT,
    end_date     TEXT,
    prescriber   TEXT,
    is_current   INTEGER DEFAULT 1,
    notes        TEXT,
    recorded_at  TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_med_patient ON medications(patient_id, is_current);

CREATE TABLE IF NOT EXISTS allergies (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    patient_id  INTEGER NOT NULL REFERENCES patients(id) ON DELETE CASCADE,
    substance   TEXT NOT NULL,
    reaction    TEXT,
    severity    TEXT,                            -- mild|moderate|severe
    type        TEXT,                            -- drug|food|environment|other
    noted_on    TEXT,
    recorded_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_allergy_patient ON allergies(patient_id);

CREATE TABLE IF NOT EXISTS personal_history (
    id                    INTEGER PRIMARY KEY AUTOINCREMENT,
    encounter_id          INTEGER NOT NULL UNIQUE REFERENCES encounters(id) ON DELETE CASCADE,
    diet                  TEXT,                  -- veg|non-veg|mixed|vegan
    appetite              TEXT,
    sleep_hours           REAL,
    sleep_quality         TEXT,
    bowel_habit           TEXT,
    micturition           TEXT,
    tobacco_use           TEXT,
    tobacco_quantity      TEXT,
    tobacco_years         REAL,
    alcohol_use           TEXT,
    alcohol_quantity      TEXT,
    physical_activity     TEXT,
    occupational_exposure TEXT,
    menstrual_history     TEXT,                  -- JSON
    obstetric_history     TEXT,                  -- JSON
    notes                 TEXT,
    recorded_at           TEXT NOT NULL
);

-- ------------------------------------------------------- AYUSH assessment
-- Dashavidha Pariksha (ten-fold examination) plus the Trividha and Ashtavidha
-- frames. This is the depth the problem statement says OPD time makes
-- impossible to capture by hand -- so it gets first-class columns, not a
-- catch-all JSON blob.
CREATE TABLE IF NOT EXISTS ayush_assessment (
    id                INTEGER PRIMARY KEY AUTOINCREMENT,
    encounter_id      INTEGER NOT NULL UNIQUE REFERENCES encounters(id) ON DELETE CASCADE,

    -- Prakriti (constitution): scores let the dominant dosha be derived
    -- rather than asserted, and keep dual-dosha types representable.
    prakriti_vata     INTEGER,
    prakriti_pitta    INTEGER,
    prakriti_kapha    INTEGER,
    prakriti_dominant TEXT,

    vikriti           TEXT,                      -- current imbalance
    sara              TEXT,                      -- tissue excellence
    samhanana         TEXT,                      -- compactness of body
    pramana           TEXT,                      -- body measurements
    satmya            TEXT,                      -- suitability/adaptation
    sattva            TEXT,                      -- mental strength
    ahara_shakti      TEXT,                      -- intake capacity
    abhyavarana_shakti TEXT,                     -- ingestion capacity
    jarana_shakti     TEXT,                      -- digestion capacity
    vyayama_shakti    TEXT,                      -- exercise tolerance
    vaya              TEXT,                      -- age/stage of life

    agni              TEXT,                      -- sama|vishama|tikshna|manda
    koshtha           TEXT,                      -- mridu|madhya|krura

    -- Trividha Pariksha
    darshana          TEXT,                      -- inspection
    sparshana         TEXT,                      -- palpation
    prashna           TEXT,                      -- interrogation

    -- Ashtavidha Pariksha
    nadi              TEXT,                      -- pulse
    mutra             TEXT,                      -- urine
    mala              TEXT,                      -- stool
    jihva             TEXT,                      -- tongue
    shabda            TEXT,                      -- voice
    sparsha           TEXT,                      -- skin/touch
    drik              TEXT,                      -- eyes
    akriti            TEXT,                      -- general build

    ahara_notes       TEXT,                      -- diet
    vihara_notes      TEXT,                      -- lifestyle
    nidana            TEXT,                      -- causative factors
    samprapti         TEXT,                      -- pathogenesis
    recorded_at       TEXT NOT NULL
);

-- ---------------------------------------------------------------- vitals
CREATE TABLE IF NOT EXISTS vitals (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    encounter_id    INTEGER NOT NULL REFERENCES encounters(id) ON DELETE CASCADE,
    source          TEXT,                        -- sensor|mock|manual
    heart_rate_bpm  INTEGER,
    spo2_percent    REAL,
    temperature_c   REAL,
    systolic_mmhg   INTEGER,
    diastolic_mmhg  INTEGER,
    respiratory_rate INTEGER,
    device          TEXT,
    quality         TEXT,                        -- good|unstable|no_finger
    raw             TEXT,                        -- JSON, the sensor frame verbatim
    measured_at     TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_vitals_enc ON vitals(encounter_id);

-- -------------------------------------------------------------- documents
CREATE TABLE IF NOT EXISTS documents (
    id               INTEGER PRIMARY KEY AUTOINCREMENT,
    encounter_id     INTEGER NOT NULL REFERENCES encounters(id) ON DELETE CASCADE,
    patient_id       INTEGER NOT NULL REFERENCES patients(id) ON DELETE CASCADE,
    filename         TEXT,
    mime_type        TEXT,
    stored_path      TEXT,
    doc_type         TEXT,
    doc_date         TEXT,                       -- for the chronological timeline
    issuing_facility TEXT,
    ocr_text         TEXT,
    ocr_engine       TEXT,
    ocr_confidence   REAL,
    uploaded_at      TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_doc_enc  ON documents(encounter_id);
CREATE INDEX IF NOT EXISTS idx_doc_date ON documents(doc_date);

CREATE TABLE IF NOT EXISTS document_findings (
    id                 INTEGER PRIMARY KEY AUTOINCREMENT,
    document_id        INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    kind               TEXT NOT NULL,            -- diagnosis|medication|lab_value|procedure
    name               TEXT NOT NULL,
    value              TEXT,
    unit               TEXT,
    ref_low            REAL,
    ref_high           REAL,
    is_abnormal        INTEGER,                  -- decided by arithmetic, not the model
    abnormal_direction TEXT,                     -- high|low
    observed_date      TEXT,
    raw_snippet        TEXT,                     -- provenance: what the OCR actually saw
    loinc_code         TEXT
);
CREATE INDEX IF NOT EXISTS idx_finding_doc ON document_findings(document_id, kind);

-- ------------------------------------------------------------- red flags
CREATE TABLE IF NOT EXISTS red_flags (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    encounter_id    INTEGER NOT NULL REFERENCES encounters(id) ON DELETE CASCADE,
    symptom         TEXT,
    rule_matched    TEXT,                        -- which rule, or 'agent'
    detected_by     TEXT,                        -- rules|agent
    severity        TEXT,
    message         TEXT,
    raised_at       TEXT NOT NULL,
    acknowledged_by TEXT,
    acknowledged_at TEXT
);
CREATE INDEX IF NOT EXISTS idx_flag_enc ON red_flags(encounter_id);

-- --------------------------------------------------------------- summary
CREATE TABLE IF NOT EXISTS summaries (
    id               INTEGER PRIMARY KEY AUTOINCREMENT,
    encounter_id     INTEGER NOT NULL REFERENCES encounters(id) ON DELETE CASCADE,
    markdown         TEXT,
    structured       TEXT,                       -- JSON
    model            TEXT,
    generated_at     TEXT NOT NULL,
    -- The summary is a DRAFT. These columns are the audit trail proving a
    -- human reviewed it; the problem statement is explicit that this is
    -- "never an autonomous diagnosis".
    physician_edited INTEGER DEFAULT 0,
    physician_text   TEXT,
    confirmed_by     TEXT,
    confirmed_at     TEXT
);
CREATE INDEX IF NOT EXISTS idx_summary_enc ON summaries(encounter_id);

-- -------------------------------------------------- consent & compliance
CREATE TABLE IF NOT EXISTS consents (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    patient_id   INTEGER REFERENCES patients(id) ON DELETE CASCADE,
    encounter_id INTEGER REFERENCES encounters(id) ON DELETE CASCADE,
    artefact_id  TEXT,                           -- ABDM-shaped consent artefact id
    purpose      TEXT,
    scope        TEXT,                           -- JSON: HI types, date range
    granted      INTEGER DEFAULT 0,
    method       TEXT,                           -- touch|voice
    language     TEXT,
    audio_played INTEGER DEFAULT 0,              -- was it explained aloud?
    granted_at   TEXT,
    expires_at   TEXT,
    revoked_at   TEXT
);
CREATE INDEX IF NOT EXISTS idx_consent_enc ON consents(encounter_id);

-- The DPDP Act evidence trail. Append-only by convention.
CREATE TABLE IF NOT EXISTS audit_log (
    id        INTEGER PRIMARY KEY AUTOINCREMENT,
    actor     TEXT,
    action    TEXT NOT NULL,
    entity    TEXT,
    entity_id TEXT,
    detail    TEXT,
    at        TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_audit_at ON audit_log(at);

-- ------------------------------------------------------------- tts cache
-- Keyed by content hash. At 30 requests/minute on Sarvam's free tier this is
-- not an optimisation -- it is what stops the kiosk rate-limiting itself.
CREATE TABLE IF NOT EXISTS tts_cache (
    hash          TEXT PRIMARY KEY,
    text          TEXT,
    language_code TEXT,
    speaker       TEXT,
    model         TEXT,
    path          TEXT,
    bytes         INTEGER,
    created_at    TEXT NOT NULL
);
"""


def now() -> str:
    """UTC ISO-8601 timestamp. One format everywhere, so ordering is sane."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def connect() -> sqlite3.Connection:
    """Open the clinical DB with sane defaults."""
    config.ensure_dirs()
    conn = sqlite3.connect(config.DB_FILE, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    # OFF by default in sqlite3; without this the REFERENCES above are decoration.
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def init(conn: sqlite3.Connection | None = None) -> None:
    """Create the schema. Safe to run repeatedly."""
    own = conn is None
    conn = conn or connect()
    try:
        conn.executescript(SCHEMA)
        conn.commit()
    finally:
        if own:
            conn.close()


# --- Small helpers -------------------------------------------------------

def insert(conn: sqlite3.Connection, table: str, **values: Any) -> int:
    """INSERT one row, JSON-encoding dict/list values. Returns the new id."""
    clean = {k: (json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else v)
             for k, v in values.items() if v is not None}
    cols = ", ".join(clean)
    marks = ", ".join("?" * len(clean))
    cur = conn.execute(f"INSERT INTO {table} ({cols}) VALUES ({marks})", tuple(clean.values()))
    conn.commit()
    return int(cur.lastrowid or 0)


def rows(conn: sqlite3.Connection, sql: str, params: Iterable[Any] = ()) -> list[dict]:
    """Run a SELECT and return plain dicts."""
    return [dict(r) for r in conn.execute(sql, tuple(params)).fetchall()]


def audit(conn: sqlite3.Connection, action: str, *, actor: str = "kiosk",
          entity: str | None = None, entity_id: Any = None,
          detail: Any = None) -> None:
    """Append to the DPDP evidence trail."""
    insert(conn, "audit_log", actor=actor, action=action, entity=entity,
           entity_id=str(entity_id) if entity_id is not None else None,
           detail=detail, at=now())


_agno_db = None


def agno_db():
    """The single SqliteDb that Agno uses for sessions and workflow runs.

    Shared deliberately. Two SqliteDb objects over the same file derive the
    same registry id, and Agno then warns that one is shadowing the other --
    which in practice means agent sessions and workflow runs quietly disagree
    about which store they are writing to. Agno is imported lazily so this
    module stays dependency-free for the stdlib-only paths.
    """
    global _agno_db
    if _agno_db is None:
        from agno.db.sqlite import SqliteDb
        config.ensure_dirs()
        _agno_db = SqliteDb(db_file=config.AGNO_DB_FILE)
    return _agno_db


def _tables(conn: sqlite3.Connection) -> list[str]:
    return [r["name"] for r in conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table' "
        "AND name NOT LIKE 'sqlite_%' ORDER BY name")]


def main() -> int:
    args = set(sys.argv[1:])

    if "--reset" in args:
        from pathlib import Path
        target = Path(config.DB_FILE)
        # Confirm out loud: this deletes real patient records.
        print(f"--reset: deleting {target} and every record in it")
        for suffix in ("", "-wal", "-shm"):
            p = target.with_name(target.name + suffix)
            if p.exists():
                p.unlink()
                print(f"  removed {p.name}")

    conn = connect()
    try:
        if "--stats" in args:
            print(f"db: {config.DB_FILE}")
            names = _tables(conn)
            if not names:
                print("  (no tables -- run: python db.py --init)")
                return 1
            width = max(len(n) for n in names)
            for name in names:
                count = conn.execute(f"SELECT COUNT(*) FROM {name}").fetchone()[0]
                print(f"  {name.ljust(width)}  {count}")
            return 0

        init(conn)
        print(f"schema ready: {config.DB_FILE}")
        print(f"  {len(_tables(conn))} tables")
        return 0
    finally:
        conn.close()


if __name__ == "__main__":
    sys.exit(main())
