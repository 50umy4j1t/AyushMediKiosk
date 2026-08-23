"""Module C -- the physician-ready clinical summary.

    python summary.py --encounter 1
    python summary.py --encounter 1 --specialist    # also ask MedGemma

THE SUMMARY IS ASSEMBLED, NOT GENERATED.
The sections below are built deterministically from what is in the database.
No model rewrites them. That is a deliberate choice: this document is the
thing a physician reads in the seconds before they see the patient, and a
fluent paraphrase that quietly drops an allergy or invents a duration is
worse than no summary at all. Everything here can be traced to a row.

The model's contribution is confined to one clearly-fenced, clearly-labelled
place: an optional MedGemma impression, presented as a suggestion to the
physician and never as a finding. The problem statement is explicit that the
summary is "a draft to accept, amend, or reject, never an autonomous
diagnosis" -- so nothing here reads as a conclusion.
"""

from __future__ import annotations

import json
import sqlite3
import sys

import db

# --- Gathering -----------------------------------------------------------


def _one(conn: sqlite3.Connection, sql: str, params) -> dict | None:
    rows = db.rows(conn, sql, params)
    return rows[0] if rows else None


def build_structured(conn: sqlite3.Connection, encounter_id: int) -> dict:
    """Everything recorded for this encounter, as one nested dict."""
    encounter = _one(conn, "SELECT * FROM encounters WHERE id = ?", (encounter_id,))
    if not encounter:
        raise ValueError(f"no encounter {encounter_id}")
    patient = _one(conn, "SELECT * FROM patients WHERE id = ?",
                   (encounter["patient_id"],)) or {}

    history = db.rows(conn, "SELECT section, question_key, question_text, "
                            "answer_text, input_mode FROM history_items "
                            "WHERE encounter_id = ? ORDER BY id", (encounter_id,))
    by_section: dict[str, list[dict]] = {}
    for item in history:
        by_section.setdefault(item["section"], []).append(item)

    return {
        "encounter": encounter,
        "patient": patient,
        "history_by_section": by_section,
        "socrates": db.rows(conn, "SELECT * FROM hpi_socrates WHERE encounter_id = ? "
                                  "ORDER BY id", (encounter_id,)),
        "symptoms": db.rows(conn, "SELECT * FROM symptoms WHERE encounter_id = ?",
                            (encounter_id,)),
        "medications": db.rows(conn, "SELECT * FROM medications WHERE patient_id = ? "
                                     "ORDER BY is_current DESC, id",
                               (encounter["patient_id"],)),
        "allergies": db.rows(conn, "SELECT * FROM allergies WHERE patient_id = ?",
                             (encounter["patient_id"],)),
        "conditions": db.rows(conn, "SELECT * FROM conditions WHERE patient_id = ?",
                              (encounter["patient_id"],)),
        "surgeries": db.rows(conn, "SELECT * FROM surgeries WHERE patient_id = ?",
                             (encounter["patient_id"],)),
        "personal": _one(conn, "SELECT * FROM personal_history WHERE encounter_id = ?",
                         (encounter_id,)),
        "ayush": _one(conn, "SELECT * FROM ayush_assessment WHERE encounter_id = ?",
                      (encounter_id,)),
        "vitals": db.rows(conn, "SELECT * FROM vitals WHERE encounter_id = ? "
                                "ORDER BY measured_at DESC", (encounter_id,)),
        "documents": db.rows(conn, "SELECT * FROM documents WHERE encounter_id = ? "
                                   "ORDER BY COALESCE(doc_date, uploaded_at)",
                             (encounter_id,)),
        "findings": db.rows(conn,
                            "SELECT f.*, d.doc_type, d.doc_date FROM document_findings f "
                            "JOIN documents d ON d.id = f.document_id "
                            "WHERE d.encounter_id = ? ORDER BY d.doc_date, f.id",
                            (encounter_id,)),
        "red_flags": db.rows(conn, "SELECT * FROM red_flags WHERE encounter_id = ? "
                                   "ORDER BY CASE severity WHEN 'emergency' THEN 0 "
                                   "ELSE 1 END, id", (encounter_id,)),
    }


# --- Rendering -----------------------------------------------------------

_SECTION_TITLES = {
    "chief_complaint": "Chief complaint",
    "hpi": "History of present illness",
    "past_medical": "Past medical history",
    "past_surgical": "Past surgical history",
    "drug": "Medication history",
    "allergy": "Allergies",
    "family": "Family history",
    "personal": "Personal history",
    "ros": "Review of systems",
    "ayush": "Ayurvedic assessment",
}


def _answers(data: dict, section: str) -> list[str]:
    """Question/answer lines for one section, marked where they were typed."""
    lines = []
    for item in data["history_by_section"].get(section, []):
        if not (item.get("answer_text") or "").strip():
            continue
        question = (item.get("question_text") or item["question_key"]).rstrip("?")
        mode = "" if item.get("input_mode") == "voice" else " _(touch)_"
        lines.append(f"- **{question}:** {item['answer_text']}{mode}")
    return lines


def render_markdown(data: dict) -> str:
    """The document the physician actually reads."""
    encounter, patient = data["encounter"], data["patient"]
    out: list[str] = []

    # Red flags go at the very top. A physician who reads nothing else must
    # still see this.
    if data["red_flags"]:
        worst = data["red_flags"][0]
        out.append(f"> ## ⚠ {worst['severity'].upper()} — {worst['symptom']}")
        for flag in data["red_flags"]:
            source = "detected by rules" if flag["detected_by"] == "rules" else "flagged by assistant"
            out.append(f"> - **{flag['symptom']}** — {flag['message']} _({source})_")
        out.append("")

    identity = [patient.get("name") or "Unidentified patient"]
    if patient.get("age"):
        identity.append(f"{patient['age']}y")
    if patient.get("sex"):
        identity.append(str(patient["sex"]).title())
    out.append(f"# {' · '.join(identity)}")

    meta = [f"**Department:** {encounter.get('department') or '—'}",
            f"**Visit:** {encounter.get('visit_type') or 'new'}",
            f"**Token:** {encounter.get('token_number') or '—'}",
            f"**Triage:** {encounter.get('triage_level') or 'routine'}",
            f"**Language:** {encounter.get('language_used') or '—'}"]
    if patient.get("abha_number"):
        meta.append(f"**ABHA:** {patient['abha_number']}")
    out.append(" · ".join(meta))
    out.append("")

    if encounter.get("chief_complaint"):
        out.append(f"**Presenting complaint:** {encounter['chief_complaint']}")
        out.append("")

    for section in ("chief_complaint", "hpi"):
        if lines := _answers(data, section):
            out.append(f"## {_SECTION_TITLES[section]}")
            out += lines
            out.append("")

    for probe in data["socrates"]:
        out.append(f"## SOCRATES — {probe.get('complaint') or 'presenting complaint'}")
        for label, key in (("Site", "site"), ("Onset", "onset"),
                           ("Character", "character"), ("Radiation", "radiation"),
                           ("Associations", "associations"),
                           ("Time course", "time_course"),
                           ("Exacerbating", "exacerbating"),
                           ("Relieving", "relieving")):
            if probe.get(key):
                out.append(f"- **{label}:** {probe[key]}")
        if probe.get("severity") is not None:
            out.append(f"- **Severity:** {probe['severity']}/10")
        out.append("")

    if data["symptoms"]:
        out.append("## Symptoms")
        for s in data["symptoms"]:
            bits = [s["name"]]
            if s.get("duration_value"):
                unit = s.get("duration_unit") or ""
                bits.append(f"{s['duration_value']:g} {unit}".strip())
            if s.get("severity"):
                bits.append(str(s["severity"]))
            if s.get("progression"):
                bits.append(str(s["progression"]))
            out.append(f"- {' — '.join(bits)}")
        out.append("")

    for section in ("past_medical", "past_surgical"):
        if lines := _answers(data, section):
            out.append(f"## {_SECTION_TITLES[section]}")
            out += lines
            out.append("")

    if data["conditions"]:
        chronic = [c for c in data["conditions"] if c.get("category") != "family"]
        if chronic:
            out.append("## Known conditions")
            for c in chronic:
                tail = f" ({c['status']})" if c.get("status") else ""
                out.append(f"- {c['name']}{tail}")
            out.append("")

    if data["surgeries"]:
        out.append("## Surgical history")
        for s in data["surgeries"]:
            year = f" — {s['year']}" if s.get("year") else ""
            out.append(f"- {s['procedure']}{year}")
        out.append("")

    out.append("## Current medications")
    if data["medications"]:
        for m in data["medications"]:
            bits = [m["name"]]
            for key in ("strength", "dose", "frequency", "timing"):
                if m.get(key):
                    bits.append(str(m[key]))
            source = " _(from scanned document)_" if m.get("source") == "document" else ""
            current = "" if m.get("is_current", 1) else " _(stopped)_"
            out.append(f"- {' · '.join(bits)}{current}{source}")
    else:
        out.append("- None reported")
    out.append("")

    # Allergies are never omitted, even when empty. "No allergies recorded" and
    # a missing section look identical on screen but mean very different things
    # to someone about to prescribe.
    out.append("## Allergies")
    if data["allergies"]:
        for a in data["allergies"]:
            bits = [f"**{a['substance']}**"]
            if a.get("reaction"):
                bits.append(str(a["reaction"]))
            if a.get("severity"):
                bits.append(str(a["severity"]))
            out.append(f"- {' — '.join(bits)}")
    else:
        out.append("- None reported by the patient")
    out.append("")

    family = [c for c in data["conditions"] if c.get("category") == "family"]
    if family or _answers(data, "family"):
        out.append("## Family history")
        for c in family:
            who = f" ({c['relation']})" if c.get("relation") else ""
            out.append(f"- {c['name']}{who}")
        out += _answers(data, "family")
        out.append("")

    if lines := _answers(data, "personal"):
        out.append("## Personal history")
        out += lines
        out.append("")

    if lines := _answers(data, "ros"):
        out.append("## Review of systems")
        out += lines
        out.append("")

    if ayush := data["ayush"]:
        out.append("## Ayurvedic assessment (Dashavidha Pariksha)")
        if ayush.get("prakriti_dominant"):
            out.append(
                f"- **Prakriti:** {ayush['prakriti_dominant']} "
                f"(vata {ayush.get('prakriti_vata', 0)}, "
                f"pitta {ayush.get('prakriti_pitta', 0)}, "
                f"kapha {ayush.get('prakriti_kapha', 0)}) _— derived from the "
                f"patient's answers, not self-reported_")
        for label, key in (("Agni", "agni"), ("Koshtha", "koshtha"),
                           ("Ahara Shakti", "ahara_shakti"),
                           ("Vyayama Shakti", "vyayama_shakti"),
                           ("Satmya", "satmya"), ("Sattva", "sattva"),
                           ("Ahara-Vihara", "ahara_notes"), ("Nidana", "nidana")):
            if ayush.get(key):
                out.append(f"- **{label}:** {ayush[key]}")
        out += _answers(data, "ayush")
        out.append("")

    if data["vitals"]:
        v = data["vitals"][0]
        out.append("## Vitals")
        readings = []
        for label, key, unit in (("HR", "heart_rate_bpm", "bpm"),
                                 ("SpO2", "spo2_percent", "%"),
                                 ("Temp", "temperature_c", "°C"),
                                 ("RR", "respiratory_rate", "/min")):
            if v.get(key) is not None:
                readings.append(f"**{label}** {v[key]}{unit}")
        if v.get("systolic_mmhg") and v.get("diastolic_mmhg"):
            readings.append(f"**BP** {v['systolic_mmhg']}/{v['diastolic_mmhg']} mmHg")
        out.append(" · ".join(readings) if readings else "- Not recorded")
        # Never let a mock reading masquerade as a measurement.
        out.append(f"\n_Source: {v.get('source') or 'unknown'}"
                   f"{', quality ' + v['quality'] if v.get('quality') else ''}._")
        out.append("")

    if data["documents"]:
        out.append("## Prior records (chronological)")
        for doc in data["documents"]:
            date = doc.get("doc_date") or "undated"
            facility = f" — {doc['issuing_facility']}" if doc.get("issuing_facility") else ""
            out.append(f"\n**{date} · {doc.get('doc_type') or 'document'}**{facility}")
            for f in data["findings"]:
                if f["document_id"] != doc["id"]:
                    continue
                if f["kind"] == "lab_value":
                    value = f"{f.get('value') or ''} {f.get('unit') or ''}".strip()
                    ref = ""
                    if f.get("ref_low") is not None and f.get("ref_high") is not None:
                        ref = f" (ref {f['ref_low']:g}–{f['ref_high']:g})"
                    mark = ""
                    if f.get("is_abnormal"):
                        arrow = "↑" if f.get("abnormal_direction") == "high" else "↓"
                        mark = f" **{arrow} ABNORMAL**"
                    out.append(f"- {f['name']}: {value}{ref}{mark}")
                else:
                    out.append(f"- {f['kind'].replace('_', ' ').title()}: {f['name']}")
        out.append("")

    abnormal = [f for f in data["findings"] if f.get("is_abnormal")]
    if abnormal:
        out.append("## Abnormal results needing attention")
        for f in abnormal:
            arrow = "↑" if f.get("abnormal_direction") == "high" else "↓"
            out.append(f"- {arrow} **{f['name']}** {f.get('value') or ''} "
                       f"{f.get('unit') or ''} ({f.get('doc_date') or 'undated'})")
        out.append("")

    return "\n".join(out).strip()


def coverage(data: dict) -> dict:
    """How much of the history actually got answered.

    Shown to the physician so an incomplete intake declares itself, instead of
    a thin summary reading like a healthy patient.
    """
    import ontology
    answered = {i["question_key"] for items in data["history_by_section"].values()
                for i in items if (i.get("answer_text") or "").strip()}
    required = [q.key for s in ontology.sections_for("ayush")
                for q in s.questions if q.required]
    done = [k for k in required if k in answered]
    return {"answered": len(done), "required": len(required),
            "percent": round(100 * len(done) / len(required)) if required else 0,
            "missing": [k for k in required if k not in answered]}


def generate(encounter_id: int, *, specialist: bool = False) -> dict:
    """Build, optionally annotate, and store the summary. Returns the record."""
    conn = db.connect()
    try:
        data = build_structured(conn, encounter_id)
        markdown = render_markdown(data)
        stats = coverage(data)

        note = (f"\n\n---\n_History coverage: {stats['answered']}/{stats['required']} "
                f"required questions ({stats['percent']}%)._")
        if stats["percent"] < 100:
            note += ("\n_This intake is incomplete — treat unanswered areas as "
                     "unknown, not as negative._")
        markdown += note

        impression = None
        if specialist:
            from kiosk import consult_medgemma
            impression = consult_medgemma(markdown)
            markdown += (
                "\n\n---\n## Preliminary impression (AI-generated — not a diagnosis)\n\n"
                f"{impression}\n\n"
                "_Produced by a small quantised medical model from the history "
                "above. It has not examined the patient and may be wrong. It is "
                "offered only as a prompt for the physician's own reasoning._")

        markdown += ("\n\n---\n**This is a draft prepared before consultation.** "
                     "The physician must review, amend and confirm it. It is not "
                     "a diagnosis and no treatment decision should rest on it.")

        summary_id = db.insert(
            conn, "summaries", encounter_id=encounter_id, markdown=markdown,
            structured=json.dumps({"coverage": stats}, ensure_ascii=False,
                                  default=str),
            model="assembled" + ("+medgemma" if specialist else ""),
            generated_at=db.now())
        db.audit(conn, "summary.generated", entity="summaries",
                 entity_id=summary_id, detail=f"encounter={encounter_id}")
        return {"summary_id": summary_id, "encounter_id": encounter_id,
                "markdown": markdown, "coverage": stats,
                "impression": impression}
    finally:
        conn.close()


def main() -> int:
    argv = sys.argv[1:]
    if "--encounter" not in argv:
        print(__doc__)
        return 2
    encounter_id = int(argv[argv.index("--encounter") + 1])
    result = generate(encounter_id, specialist="--specialist" in argv)
    print(result["markdown"])
    print(f"\n[stored as summary {result['summary_id']}]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
