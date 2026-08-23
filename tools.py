"""Structured tools the intake agent calls.

Each Pydantic model here is a CONTRACT: Agno turns it into the JSON schema the
model must fill, and the returned dict rides in `response.tools[]` where the
kiosk page reads it. Changing a field changes both sides at once, which is the
point of declaring it in one place.

TOOL COUNT IS DELIBERATELY SMALL
Mid-size open models degrade quickly as the tool list grows, so related writes
are batched into one call (save_answers takes a list, record_clinical takes
four lists) rather than exposed as a dozen separate functions.

ENCOUNTER RESOLUTION
Tools never take an encounter_id -- the model would hallucinate one. They read
`run_context.session_id`, which Agno injects and strips from the schema, and
look the encounter up. The kiosk creates the encounter at session start; if a
tool is reached without one (someone poking the agent through os.agno.com),
an anonymous encounter is opened rather than dropping the data on the floor.
"""

from __future__ import annotations

import sqlite3
from typing import Any, List, Optional

from agno.run import RunContext
from agno.tools import tool
from pydantic import BaseModel, Field

import db
import ontology


# --- Encounter plumbing --------------------------------------------------

def _session_id(run_context: RunContext | None) -> str:
    return (getattr(run_context, "session_id", None) or "no-session")


def _current_encounter(conn: sqlite3.Connection, run_context: RunContext | None,
                       *, create: bool = True) -> int | None:
    """Find (or open) the encounter this conversation is writing to."""
    session = _session_id(run_context)
    row = conn.execute(
        "SELECT id FROM encounters WHERE session_id = ? "
        "AND status = 'in_progress' ORDER BY id DESC LIMIT 1", (session,)
    ).fetchone()
    if row:
        return int(row["id"])
    if not create:
        return None

    # Anonymous walk-in. The identify step normally fills the patient in first;
    # this keeps a stray run from losing clinical content.
    import config
    patient_id = db.insert(conn, "patients", name="Unidentified patient",
                           created_at=db.now(), updated_at=db.now())
    encounter_id = db.insert(conn, "encounters", patient_id=patient_id,
                             kiosk_id=config.KIOSK_ID, department=config.DEPARTMENT,
                             session_id=session, status="in_progress",
                             started_at=db.now())
    db.audit(conn, "encounter.auto_created", entity="encounters",
             entity_id=encounter_id, detail=f"session={session}")
    return encounter_id


# --- Contracts -----------------------------------------------------------

class HistoryAnswer(BaseModel):
    section: str = Field(
        description=f"One of: {', '.join(s.key for s in ontology.SECTIONS)}")
    question_key: str = Field(description="Ontology question key, e.g. 'cc_main'")
    answer_text: str = Field(description="What the patient said, in their own words")
    input_mode: str = Field(default="voice", description="'voice' or 'touch'")


class SocratesProbe(BaseModel):
    complaint: str = Field(description="The complaint this probe is about")
    site: Optional[str] = Field(None, description="Where it is felt")
    onset: Optional[str] = Field(None, description="When and how it began")
    character: Optional[str] = Field(None, description="Sharp, dull, burning, cramping")
    radiation: Optional[str] = Field(None, description="Where it spreads")
    associations: Optional[str] = Field(None, description="Accompanying symptoms")
    time_course: Optional[str] = Field(None, description="Constant or intermittent")
    exacerbating: Optional[str] = Field(None, description="What makes it worse")
    relieving: Optional[str] = Field(None, description="What makes it better")
    severity: Optional[int] = Field(None, description="0-10 as stated by the patient")


class MedicationItem(BaseModel):
    name: str
    strength: Optional[str] = Field(None, description="e.g. '500 mg'")
    dose: Optional[str] = Field(None, description="e.g. '1 tablet'")
    frequency: Optional[str] = Field(None, description="e.g. 'twice a day'")
    timing: Optional[str] = Field(None, description="e.g. 'after food'")
    is_current: bool = True


class AllergyItem(BaseModel):
    substance: str
    reaction: Optional[str] = None
    severity: Optional[str] = Field(None, description="mild, moderate or severe")
    type: Optional[str] = Field(None, description="drug, food, environment or other")


class ConditionItem(BaseModel):
    name: str
    category: str = Field(description="'chronic', 'past' or 'family'")
    relation: Optional[str] = Field(None, description="For family history only")
    onset_date: Optional[str] = None
    status: Optional[str] = Field(None, description="active, resolved or unknown")


class SymptomItem(BaseModel):
    name: str
    body_system: Optional[str] = None
    duration_value: Optional[float] = None
    duration_unit: Optional[str] = Field(None, description="hours/days/weeks/months/years")
    severity: Optional[str] = None
    progression: Optional[str] = Field(None, description="improving, stable or worsening")


class AyushAssessment(BaseModel):
    """Dashavidha Pariksha. Every field optional -- a partial assessment is
    normal and far more useful than a refusal to record anything."""
    prakriti_build: Optional[str] = Field(None, description="Thin, Medium or Heavy")
    prakriti_skin: Optional[str] = Field(None, description="Dry / Warm and oily / Cool and soft")
    prakriti_temperament: Optional[str] = Field(None, description="Cold, Heat or Damp")
    prakriti_sleep: Optional[str] = Field(None, description="Light and broken / Moderate / Deep and long")
    agni: Optional[str] = Field(None, description="Vishama, Tikshna, Manda or Sama")
    koshtha: Optional[str] = Field(None, description="Krura, Madhya or Mridu")
    ahara_shakti: Optional[str] = None
    vyayama_shakti: Optional[str] = None
    satmya: Optional[str] = None
    sattva: Optional[str] = None
    ahara_vihara: Optional[str] = Field(None, description="Daily routine and meal times")
    nidana: Optional[str] = Field(None, description="Causative factors")


# --- Tools ---------------------------------------------------------------

@tool(show_result=False)
def save_answers(run_context: RunContext, answers: List[HistoryAnswer]) -> dict:
    """Record the patient's answers to history questions.

    Call this after every patient turn that answers one or more questions.
    Put ALL the answers from that turn into a single call. Use the exact
    question_key from the ontology; call get_progress to see which remain.

    Args:
        answers: One entry per question answered in this turn.
    """
    conn = db.connect()
    try:
        encounter_id = _current_encounter(conn, run_context)
        saved, unknown = [], []
        for item in answers:
            data = item if isinstance(item, HistoryAnswer) else HistoryAnswer(**dict(item))
            question = ontology.QUESTIONS_BY_KEY.get(data.question_key)
            if question is None:
                unknown.append(data.question_key)
                continue
            # Upsert: a patient correcting themselves must overwrite, not append.
            conn.execute(
                "INSERT INTO history_items (encounter_id, section, question_key, "
                "question_text, answer_text, input_mode, asked_at) VALUES (?,?,?,?,?,?,?) "
                "ON CONFLICT(encounter_id, question_key) DO UPDATE SET "
                "answer_text=excluded.answer_text, input_mode=excluded.input_mode, "
                "asked_at=excluded.asked_at",
                (encounter_id, data.section, data.question_key, question.text,
                 data.answer_text, data.input_mode, db.now()),
            )
            saved.append(data.question_key)

            if data.question_key == "cc_main":
                conn.execute("UPDATE encounters SET chief_complaint = ? WHERE id = ?",
                             (data.answer_text, encounter_id))
        conn.commit()

        # Deterministic red-flag pass over what was just said. Runs whether or
        # not the model thinks to call raise_red_flag -- see ontology.py.
        flagged = _scan_and_record(conn, encounter_id,
                                   *[a.answer_text for a in answers if a.answer_text])
        return {"type": "answers_saved", "saved": saved, "unknown_keys": unknown,
                "red_flags": flagged}
    finally:
        conn.close()


@tool(show_result=False)
def record_socrates(run_context: RunContext, probe: SocratesProbe) -> dict:
    """Record the structured SOCRATES probe for the presenting complaint.

    Call this once you have asked about site, onset, character, radiation,
    associations, time course, aggravating and relieving factors, and severity.
    Partial information is fine -- send what you have.

    Args:
        probe: The SOCRATES fields gathered so far.
    """
    conn = db.connect()
    try:
        encounter_id = _current_encounter(conn, run_context)
        data = probe if isinstance(probe, SocratesProbe) else SocratesProbe(**dict(probe))
        db.insert(conn, "hpi_socrates", encounter_id=encounter_id,
                  recorded_at=db.now(), **data.model_dump(exclude_none=True))
        flagged = _scan_and_record(conn, encounter_id, data.complaint or "",
                                   data.associations or "", data.character or "")
        return {"type": "socrates_recorded", "complaint": data.complaint,
                "red_flags": flagged}
    finally:
        conn.close()


@tool(show_result=False)
def record_clinical(
    run_context: RunContext,
    medications: Optional[List[MedicationItem]] = None,
    allergies: Optional[List[AllergyItem]] = None,
    conditions: Optional[List[ConditionItem]] = None,
    symptoms: Optional[List[SymptomItem]] = None,
) -> dict:
    """Record medicines, allergies, diagnoses and symptoms the patient mentions.

    Batch everything from one turn into a single call. Use `conditions` with
    category='family' for family history, naming the relative in `relation`.

    Args:
        medications: Medicines the patient is taking or has taken.
        allergies: Known allergies and the reaction each caused.
        conditions: Diagnoses -- chronic, past, or in the family.
        symptoms: Symptoms with duration and severity.
    """
    conn = db.connect()
    try:
        encounter_id = _current_encounter(conn, run_context)
        patient_id = conn.execute("SELECT patient_id FROM encounters WHERE id = ?",
                                  (encounter_id,)).fetchone()["patient_id"]
        counts = {}

        def _coerce(items, model):
            return [i if isinstance(i, model) else model(**dict(i)) for i in (items or [])]

        for item in _coerce(medications, MedicationItem):
            db.insert(conn, "medications", patient_id=patient_id,
                      encounter_id=encounter_id, source="conversation",
                      recorded_at=db.now(),
                      **{k: (int(v) if isinstance(v, bool) else v)
                         for k, v in item.model_dump(exclude_none=True).items()})
        counts["medications"] = len(medications or [])

        for item in _coerce(allergies, AllergyItem):
            db.insert(conn, "allergies", patient_id=patient_id, recorded_at=db.now(),
                      **item.model_dump(exclude_none=True))
        counts["allergies"] = len(allergies or [])

        for item in _coerce(conditions, ConditionItem):
            db.insert(conn, "conditions", patient_id=patient_id,
                      encounter_id=encounter_id, source="conversation",
                      recorded_at=db.now(), **item.model_dump(exclude_none=True))
        counts["conditions"] = len(conditions or [])

        for item in _coerce(symptoms, SymptomItem):
            db.insert(conn, "symptoms", encounter_id=encounter_id,
                      recorded_at=db.now(), **item.model_dump(exclude_none=True))
        counts["symptoms"] = len(symptoms or [])

        names = [i.name for i in _coerce(symptoms, SymptomItem)]
        names += [i.name for i in _coerce(conditions, ConditionItem)]
        flagged = _scan_and_record(conn, encounter_id, *names)
        return {"type": "clinical_recorded", "counts": counts, "red_flags": flagged}
    finally:
        conn.close()


@tool(show_result=False)
def record_ayush(run_context: RunContext, assessment: AyushAssessment) -> dict:
    """Record the Ayurvedic Dashavidha Pariksha assessment.

    Only for Ayurvedic OPD intake. Ask about the patient's build, skin, sleep,
    digestion and routine in ordinary language -- never ask "what is your
    dosha". The constitution is worked out from the answers.

    Args:
        assessment: The Dashavidha Pariksha fields gathered.
    """
    conn = db.connect()
    try:
        encounter_id = _current_encounter(conn, run_context)
        data = (assessment if isinstance(assessment, AyushAssessment)
                else AyushAssessment(**dict(assessment)))

        # Derive Prakriti from the observable answers rather than trusting a
        # label. Ties are reported as dual-dosha, which is normal and real.
        prakriti = ontology.score_prakriti({
            "ayush_prakriti_build": data.prakriti_build or "",
            "ayush_prakriti_skin": data.prakriti_skin or "",
            "ayush_prakriti_temperament": data.prakriti_temperament or "",
            "ayush_prakriti_sleep": data.prakriti_sleep or "",
        })

        conn.execute("DELETE FROM ayush_assessment WHERE encounter_id = ?",
                     (encounter_id,))
        db.insert(conn, "ayush_assessment", encounter_id=encounter_id,
                  prakriti_vata=prakriti["vata"], prakriti_pitta=prakriti["pitta"],
                  prakriti_kapha=prakriti["kapha"],
                  prakriti_dominant=prakriti["dominant"],
                  agni=data.agni, koshtha=data.koshtha,
                  ahara_shakti=data.ahara_shakti,
                  vyayama_shakti=data.vyayama_shakti,
                  satmya=data.satmya, sattva=data.sattva,
                  ahara_notes=data.ahara_vihara, nidana=data.nidana,
                  recorded_at=db.now())
        return {"type": "ayush_recorded", "prakriti": prakriti}
    finally:
        conn.close()


@tool(show_result=False)
def raise_red_flag(run_context: RunContext, symptom: str, severity: str,
                   reason: str) -> dict:
    """Flag an emergency symptom for immediate triage.

    Call this the moment you hear something dangerous -- chest pain with
    breathlessness, stroke signs, heavy bleeding, fainting, thoughts of
    self-harm. Do not wait until the interview ends. Then tell the patient
    calmly that a staff member is being alerted.

    Args:
        symptom: The dangerous symptom, in plain English.
        severity: 'emergency' or 'urgent'.
        reason: Why this needs priority attention.
    """
    conn = db.connect()
    try:
        encounter_id = _current_encounter(conn, run_context)
        severity = severity.strip().lower()
        severity = severity if severity in ("emergency", "urgent") else "urgent"
        db.insert(conn, "red_flags", encounter_id=encounter_id, symptom=symptom,
                  rule_matched="agent", detected_by="agent", severity=severity,
                  message=reason, raised_at=db.now())
        _escalate(conn, encounter_id, severity)
        db.audit(conn, "red_flag.agent", entity="encounters",
                 entity_id=encounter_id, detail=f"{severity}: {symptom}")
        return {"type": "red_flag", "symptom": symptom, "severity": severity,
                "message": reason, "alerted": True}
    finally:
        conn.close()


@tool(show_result=False)
def get_progress(run_context: RunContext) -> dict:
    """Check which parts of the history are still missing.

    Call this before deciding what to ask next, and before finishing. It
    returns the remaining required questions, in order. Ask those.
    """
    conn = db.connect()
    try:
        encounter_id = _current_encounter(conn, run_context)
        answered = {r["question_key"] for r in db.rows(
            conn, "SELECT question_key FROM history_items WHERE encounter_id = ?",
            (encounter_id,))}

        sections = []
        next_questions: list[dict] = []
        for section in ontology.sections_for("ayush"):
            required = [q for q in section.questions if q.required]
            done = [q for q in required if q.key in answered]
            sections.append({
                "section": section.key,
                "title": section.title,
                "answered": len(done),
                "required": len(required),
                "complete": len(done) == len(required),
            })
            for q in required:
                if q.key not in answered and len(next_questions) < 5:
                    next_questions.append({
                        "question_key": q.key, "section": section.key,
                        "ask": q.text, "ask_hindi": q.text_hi,
                        "kind": q.kind, "options": list(q.options),
                    })

        remaining = sum(s["required"] - s["answered"] for s in sections)
        return {"type": "progress", "sections": sections,
                "next_questions": next_questions,
                "remaining_required": remaining,
                "complete": remaining == 0}
    finally:
        conn.close()


@tool(show_result=False)
def finish_intake(run_context: RunContext) -> dict:
    """Mark the interview complete so the physician summary can be produced.

    Call this only once get_progress reports complete, or once the patient
    says they have nothing more to add.
    """
    conn = db.connect()
    try:
        encounter_id = _current_encounter(conn, run_context)
        conn.execute(
            "UPDATE encounters SET status='submitted', completed_at=?, submitted_at=? "
            "WHERE id = ?", (db.now(), db.now(), encounter_id))
        conn.commit()
        db.audit(conn, "encounter.submitted", entity="encounters",
                 entity_id=encounter_id)
        flags = db.rows(conn, "SELECT severity, symptom FROM red_flags "
                              "WHERE encounter_id = ?", (encounter_id,))
        return {"type": "intake_finished", "encounter_id": encounter_id,
                "red_flags": flags}
    finally:
        conn.close()


# --- Deterministic red-flag backstop -------------------------------------

def _escalate(conn: sqlite3.Connection, encounter_id: int, severity: str) -> None:
    """Raise the encounter's triage level, never lower it."""
    current = conn.execute("SELECT triage_level FROM encounters WHERE id = ?",
                           (encounter_id,)).fetchone()
    rank = {"routine": 0, "urgent": 1, "emergency": 2}
    if rank.get(severity, 0) > rank.get(current["triage_level"] if current else "routine", 0):
        conn.execute("UPDATE encounters SET triage_level = ? WHERE id = ?",
                     (severity, encounter_id))
        conn.commit()


def _scan_and_record(conn: sqlite3.Connection, encounter_id: int,
                     *texts: str) -> list[dict]:
    """Run the rule-based red-flag scan and persist anything new.

    This is the backstop that does not depend on the model choosing to call
    raise_red_flag. It runs on every write path.
    """
    hits = ontology.match_red_flags(*texts)
    if not hits:
        return []

    already = {r["rule_matched"] for r in db.rows(
        conn, "SELECT rule_matched FROM red_flags WHERE encounter_id = ?",
        (encounter_id,))}

    recorded = []
    for hit in hits:
        if hit.key in already:
            continue
        db.insert(conn, "red_flags", encounter_id=encounter_id,
                  symptom=hit.label, rule_matched=hit.key, detected_by="rules",
                  severity=hit.severity, message=hit.message, raised_at=db.now())
        _escalate(conn, encounter_id, hit.severity)
        db.audit(conn, "red_flag.rules", entity="encounters",
                 entity_id=encounter_id, detail=f"{hit.severity}: {hit.key}")
        recorded.append({"key": hit.key, "label": hit.label,
                         "severity": hit.severity, "message": hit.message})
    return recorded


INTAKE_TOOLS = [save_answers, record_socrates, record_clinical, record_ayush,
                raise_red_flag, get_progress, finish_intake]


def _self_check() -> int:
    """python tools.py -- drives every tool against a scratch encounter.

    Runs the real code paths, including the deterministic red-flag scan, so a
    schema or SQL mistake surfaces here rather than mid-conversation.
    """
    import uuid

    db.init()
    session = f"selfcheck-{uuid.uuid4().hex[:8]}"
    rc = RunContext(run_id=f"run-{session}", session_id=session)
    call = lambda fn, **kw: fn.entrypoint(run_context=rc, **kw)   # noqa: E731
    failures = 0

    # A chest-pain-plus-breathlessness answer must trip the rules scan even
    # though nothing called raise_red_flag.
    saved = call(save_answers, answers=[
        HistoryAnswer(section="chief_complaint", question_key="cc_main",
                      answer_text="I have chest pain and I can't breathe",
                      input_mode="voice"),
        HistoryAnswer(section="chief_complaint", question_key="cc_duration",
                      answer_text="since this morning", input_mode="touch"),
    ])
    if saved["saved"] != ["cc_main", "cc_duration"]:
        print(f"FAIL save_answers: {saved}")
        failures += 1
    if not any(f["key"] == "acs" for f in saved["red_flags"]):
        print(f"FAIL rules did not catch ACS: {saved['red_flags']}")
        failures += 1

    # An unknown key must be reported, not silently written.
    if call(save_answers, answers=[HistoryAnswer(
            section="ros", question_key="not_a_real_key",
            answer_text="x")])["unknown_keys"] != ["not_a_real_key"]:
        print("FAIL unknown question_key was not rejected")
        failures += 1

    # Correcting an answer must overwrite, not duplicate.
    call(save_answers, answers=[HistoryAnswer(
        section="chief_complaint", question_key="cc_main",
        answer_text="actually it is only mild chest discomfort")])

    progress = call(get_progress)
    if progress["complete"] or progress["remaining_required"] < 1:
        print(f"FAIL progress should be incomplete: {progress['remaining_required']}")
        failures += 1
    if not progress["next_questions"]:
        print("FAIL progress returned no next questions")
        failures += 1

    call(record_socrates, probe=SocratesProbe(
        complaint="chest pain", site="centre of chest", severity=7))

    call(record_clinical,
         medications=[MedicationItem(name="Metformin", strength="500 mg",
                                     frequency="twice a day")],
         allergies=[AllergyItem(substance="Penicillin", reaction="rash",
                                severity="moderate", type="drug")],
         conditions=[ConditionItem(name="Diabetes", category="chronic")],
         symptoms=[SymptomItem(name="fever", duration_value=2,
                               duration_unit="days")])

    ayush = call(record_ayush, assessment=AyushAssessment(
        prakriti_build="Thin", prakriti_skin="Dry",
        prakriti_temperament="Cold", prakriti_sleep="Light and broken",
        agni="Vishama", koshtha="Krura"))
    if ayush["prakriti"]["dominant"] != "vata":
        print(f"FAIL prakriti derivation: {ayush['prakriti']}")
        failures += 1

    finished = call(finish_intake)
    encounter_id = finished["encounter_id"]

    conn = db.connect()
    try:
        row = conn.execute("SELECT status, triage_level FROM encounters WHERE id=?",
                           (encounter_id,)).fetchone()
        if row["status"] != "submitted":
            print(f"FAIL status: {row['status']}")
            failures += 1
        if row["triage_level"] != "emergency":
            print(f"FAIL triage was not escalated: {row['triage_level']}")
            failures += 1

        n_cc = conn.execute("SELECT COUNT(*) c FROM history_items WHERE "
                            "encounter_id=? AND question_key='cc_main'",
                            (encounter_id,)).fetchone()["c"]
        if n_cc != 1:
            print(f"FAIL correcting an answer created {n_cc} rows, expected 1")
            failures += 1

        # The scan must not re-record the same rule on every subsequent write.
        n_acs = conn.execute("SELECT COUNT(*) c FROM red_flags WHERE "
                             "encounter_id=? AND rule_matched='acs'",
                             (encounter_id,)).fetchone()["c"]
        if n_acs != 1:
            print(f"FAIL duplicate red flags: {n_acs}")
            failures += 1

        counts = {t: conn.execute(
            f"SELECT COUNT(*) c FROM {t} WHERE encounter_id=?",
            (encounter_id,)).fetchone()["c"]
            for t in ("history_items", "hpi_socrates", "symptoms", "red_flags")}
        print(f"encounter {encounter_id}: {counts}")
        print(f"tools     : {len(INTAKE_TOOLS)} registered")
    finally:
        conn.close()

    print("OK" if not failures else f"{failures} FAILURE(S)")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(_self_check())
