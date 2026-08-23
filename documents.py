"""Module B -- digitising the paper the patient walks in with.

    python documents.py --file scan.jpg --encounter 1
    python documents.py --ranges                 # show the reference table

A photographed prescription, lab report or discharge summary goes to a vision
model with a Pydantic schema attached, and comes back as structured findings
that are written to document_findings and ordered into a timeline.

THE MODEL EXTRACTS; ARITHMETIC DECIDES.
Whether a lab value is abnormal is never asked of the model. It reads the
number, the unit and the printed reference range; comparing them is a Python
comparison. Asking a language model "is 9.1 g/dL low?" invites a confident
wrong answer, and an unflagged abnormal result is precisely the failure this
module exists to prevent. Where the report prints no range, a small built-in
table is used and the finding is marked as judged against a default.

Structured output can silently degrade to a string when a model does not
support native schemas, which the Agno docs warn about explicitly -- so the
result is isinstance-checked rather than trusted.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import List, Optional

from agno.agent import Agent
from agno.media import Image
from agno.models.google import Gemini
from agno.models.ollama import Ollama
from pydantic import BaseModel, Field

import config
import db

# --- Contract ------------------------------------------------------------


class LabValue(BaseModel):
    name: str = Field(description="Test name exactly as printed, e.g. 'Haemoglobin'")
    value: Optional[str] = Field(None, description="The measured value as printed")
    unit: Optional[str] = Field(None, description="Unit as printed, e.g. 'g/dL'")
    ref_low: Optional[float] = Field(None, description="Lower reference bound IF PRINTED")
    ref_high: Optional[float] = Field(None, description="Upper reference bound IF PRINTED")


class ExtractedMedication(BaseModel):
    name: str
    strength: Optional[str] = Field(None, description="e.g. '500 mg'")
    dose: Optional[str] = Field(None, description="e.g. '1 tablet'")
    frequency: Optional[str] = Field(None, description="e.g. 'twice a day', 'BD', 'TDS'")
    timing: Optional[str] = Field(None, description="e.g. 'after food'")
    duration: Optional[str] = Field(None, description="e.g. '5 days'")


class ExtractedDocument(BaseModel):
    """What one scanned page contains."""
    doc_type: str = Field(
        description="One of: prescription, lab_report, discharge_summary, imaging, other")
    doc_date: Optional[str] = Field(
        None, description="Date on the document as YYYY-MM-DD. Null if not printed.")
    issuing_facility: Optional[str] = Field(None, description="Hospital or lab name")
    prescriber: Optional[str] = Field(None, description="Doctor's name if printed")
    patient_name: Optional[str] = Field(None, description="Patient name if printed")
    diagnoses: List[str] = Field(default_factory=list,
                                 description="Diagnoses stated on the document")
    medications: List[ExtractedMedication] = Field(default_factory=list)
    lab_values: List[LabValue] = Field(default_factory=list)
    procedures: List[str] = Field(default_factory=list)
    raw_text: str = Field("", description="All legible text, verbatim")
    legibility: str = Field(
        "clear", description="clear, partly_legible or illegible -- be honest")
    notes: Optional[str] = Field(
        None, description="Anything you could not read or were unsure about")


EXTRACTION_PROMPT = """\
You are digitising a medical document a patient has brought to a hospital.

Read it and extract every clinical detail you can see. It may be handwritten,
smudged, in Hindi or another Indian language, or photographed at an angle.

Rules:
- Transcribe what is ACTUALLY WRITTEN. Never complete a partly-legible drug
  name from what would be plausible -- a wrong medicine name is dangerous.
- If you cannot read something, leave the field null and say so in `notes`.
  An honest gap is useful; a confident guess is not.
- Copy reference ranges ONLY if they are printed on the document. Do not
  supply them from your own knowledge, and do not decide whether a value is
  normal -- that is not your job here.
- Keep Indian dosing abbreviations as written (OD, BD, TDS, QID, HS, SOS).
- Set `legibility` honestly. If most of the page is unreadable, say illegible.
"""

if config.PROVIDER == "ollama":
    _vision_model = Ollama(id=config.OLLAMA_CHAT_MODEL, options={"temperature": 0.1})
else:
    _vision_model = Gemini(id=config.GEMINI_CHAT_MODEL)

extractor = Agent(
    id="document-extractor",
    name="Document Extractor",
    model=_vision_model,
    instructions=EXTRACTION_PROMPT,
    output_schema=ExtractedDocument,
    markdown=False,
)


# --- Reference ranges ----------------------------------------------------

# Used only when the report itself prints no range. Adult values; the tuple is
# (low, high, unit). Sex-specific entries are keyed separately and chosen from
# the patient record. Deliberately small -- a wrong reference range is worse
# than none, so this covers only common, well-established tests.
REFERENCE_RANGES: dict[str, tuple[float, float, str]] = {
    "haemoglobin_male": (13.0, 17.0, "g/dL"),
    "haemoglobin_female": (12.0, 15.0, "g/dL"),
    "wbc": (4000, 11000, "/uL"),
    "platelets": (150000, 450000, "/uL"),
    "fasting glucose": (70, 100, "mg/dL"),
    "random glucose": (70, 140, "mg/dL"),
    "hba1c": (4.0, 5.6, "%"),
    "creatinine": (0.6, 1.2, "mg/dL"),
    "urea": (15, 40, "mg/dL"),
    "total cholesterol": (0, 200, "mg/dL"),
    "ldl": (0, 100, "mg/dL"),
    "hdl": (40, 100, "mg/dL"),
    "triglycerides": (0, 150, "mg/dL"),
    "tsh": (0.4, 4.0, "mIU/L"),
    "alt": (7, 56, "U/L"),
    "ast": (10, 40, "U/L"),
    "total bilirubin": (0.1, 1.2, "mg/dL"),
    "vitamin d": (30, 100, "ng/mL"),
    "vitamin b12": (200, 900, "pg/mL"),
}

# Names as they actually appear on Indian lab reports.
_ALIASES = {
    "hb": "haemoglobin", "hgb": "haemoglobin", "hemoglobin": "haemoglobin",
    "haemoglobin": "haemoglobin",
    "tlc": "wbc", "total leucocyte count": "wbc", "leucocyte": "wbc",
    "wbc count": "wbc", "white blood cell": "wbc",
    "platelet count": "platelets", "plt": "platelets",
    "fbs": "fasting glucose", "fasting blood sugar": "fasting glucose",
    "blood sugar fasting": "fasting glucose",
    "rbs": "random glucose", "random blood sugar": "random glucose",
    "glycated haemoglobin": "hba1c", "hba1c": "hba1c",
    "s. creatinine": "creatinine", "serum creatinine": "creatinine",
    "blood urea": "urea", "bun": "urea",
    "cholesterol": "total cholesterol", "cholesterol total": "total cholesterol",
    "ldl cholesterol": "ldl", "hdl cholesterol": "hdl",
    "tg": "triglycerides",
    "sgpt": "alt", "sgot": "ast", "alt (sgpt)": "alt", "ast (sgot)": "ast",
    "bilirubin total": "total bilirubin", "bilirubin (total)": "total bilirubin",
    "25-oh vitamin d": "vitamin d", "vit d": "vitamin d",
    "vit b12": "vitamin b12", "b12": "vitamin b12",
}


def _canonical(name: str) -> str:
    key = " ".join((name or "").lower().replace(":", " ").split())
    return _ALIASES.get(key, key)


def _parse_number(value) -> float | None:
    """Pull a number out of '9.1', '9.1 g/dL', '<200', '1,50,000'."""
    if value is None:
        return None
    import re
    text = str(value).replace(",", "")
    match = re.search(r"-?\d+(?:\.\d+)?", text)
    return float(match.group()) if match else None


def assess(lab: LabValue, sex: str | None = None) -> dict:
    """Decide whether a value is abnormal. Pure arithmetic, no model involved."""
    number = _parse_number(lab.value)
    low, high, source = lab.ref_low, lab.ref_high, "printed"

    if low is None or high is None:
        key = _canonical(lab.name)
        if key == "haemoglobin":
            key = f"haemoglobin_{(sex or 'male').strip().lower()}"
            if key not in REFERENCE_RANGES:
                key = "haemoglobin_male"
        if entry := REFERENCE_RANGES.get(key):
            low, high, _unit = entry
            source = "default"
        else:
            source = "none"

    if number is None or low is None or high is None:
        return {"is_abnormal": None, "direction": None, "ref_low": low,
                "ref_high": high, "range_source": source}

    direction = "low" if number < low else "high" if number > high else None
    return {"is_abnormal": direction is not None, "direction": direction,
            "ref_low": low, "ref_high": high, "range_source": source}


# --- Pipeline ------------------------------------------------------------

_MIME = {".jpg": "jpeg", ".jpeg": "jpeg", ".png": "png", ".webp": "webp",
         ".gif": "gif", ".bmp": "bmp"}


def extract(image_bytes: bytes, image_format: str = "jpeg") -> ExtractedDocument:
    """Run the vision model over one page."""
    response = extractor.run(
        "Digitise this medical document.",
        # detail="high" matters: a prescription is small handwriting, and the
        # low-detail path downsamples it past legibility.
        images=[Image(content=image_bytes, format=image_format, detail="high")],
    )
    result = response.content
    if isinstance(result, ExtractedDocument):
        return result
    # Documented Agno behaviour: fallback parsing can leave content a string.
    # Salvage what we can rather than losing the page.
    return ExtractedDocument(
        doc_type="other", raw_text=str(result or ""), legibility="partly_legible",
        notes="Structured extraction failed; raw model output kept as text.")


def ingest(path: str | Path, encounter_id: int) -> dict:
    """Digitise one file and record it against an encounter."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)

    image_format = _MIME.get(path.suffix.lower(), "jpeg")
    extracted = extract(path.read_bytes(), image_format)

    conn = db.connect()
    try:
        row = db.rows(conn, "SELECT patient_id FROM encounters WHERE id = ?",
                      (encounter_id,))
        if not row:
            raise ValueError(f"no encounter {encounter_id}")
        patient_id = row[0]["patient_id"]
        patient = db.rows(conn, "SELECT sex FROM patients WHERE id = ?", (patient_id,))
        sex = patient[0]["sex"] if patient else None

        document_id = db.insert(
            conn, "documents", encounter_id=encounter_id, patient_id=patient_id,
            filename=path.name, mime_type=f"image/{image_format}",
            stored_path=str(path), doc_type=extracted.doc_type,
            doc_date=extracted.doc_date,
            issuing_facility=extracted.issuing_facility,
            ocr_text=extracted.raw_text,
            ocr_engine=f"{config.PROVIDER}:{_vision_model.id}",
            uploaded_at=db.now())

        abnormal = 0
        for diagnosis in extracted.diagnoses:
            db.insert(conn, "document_findings", document_id=document_id,
                      kind="diagnosis", name=diagnosis,
                      observed_date=extracted.doc_date)
            db.insert(conn, "conditions", patient_id=patient_id,
                      encounter_id=encounter_id, name=diagnosis, category="past",
                      source="document", recorded_at=db.now())

        for med in extracted.medications:
            detail = " ".join(x for x in (med.strength, med.dose, med.frequency,
                                          med.timing, med.duration) if x)
            db.insert(conn, "document_findings", document_id=document_id,
                      kind="medication", name=med.name, value=detail or None,
                      observed_date=extracted.doc_date)
            db.insert(conn, "medications", patient_id=patient_id,
                      encounter_id=encounter_id, document_id=document_id,
                      source="document", name=med.name, strength=med.strength,
                      dose=med.dose, frequency=med.frequency, timing=med.timing,
                      prescriber=extracted.prescriber, recorded_at=db.now())

        for lab in extracted.lab_values:
            verdict = assess(lab, sex)
            db.insert(conn, "document_findings", document_id=document_id,
                      kind="lab_value", name=lab.name, value=lab.value,
                      unit=lab.unit, ref_low=verdict["ref_low"],
                      ref_high=verdict["ref_high"],
                      is_abnormal=None if verdict["is_abnormal"] is None
                      else int(verdict["is_abnormal"]),
                      abnormal_direction=verdict["direction"],
                      observed_date=extracted.doc_date,
                      raw_snippet=f"range from {verdict['range_source']}")
            abnormal += bool(verdict["is_abnormal"])

        for procedure in extracted.procedures:
            db.insert(conn, "document_findings", document_id=document_id,
                      kind="procedure", name=procedure,
                      observed_date=extracted.doc_date)

        db.audit(conn, "document.ingested", entity="documents",
                 entity_id=document_id,
                 detail=f"{extracted.doc_type} legibility={extracted.legibility}")

        return {"type": "document_ingested", "document_id": document_id,
                "doc_type": extracted.doc_type, "doc_date": extracted.doc_date,
                "legibility": extracted.legibility,
                "counts": {"diagnoses": len(extracted.diagnoses),
                           "medications": len(extracted.medications),
                           "lab_values": len(extracted.lab_values),
                           "procedures": len(extracted.procedures)},
                "abnormal": abnormal, "notes": extracted.notes}
    finally:
        conn.close()


def timeline(encounter_id: int) -> list[dict]:
    """Documents in date order, with their findings. Undated go last."""
    conn = db.connect()
    try:
        docs = db.rows(conn, "SELECT * FROM documents WHERE encounter_id = ?",
                       (encounter_id,))
        for doc in docs:
            doc["findings"] = db.rows(
                conn, "SELECT * FROM document_findings WHERE document_id = ? "
                      "ORDER BY kind, id", (doc["id"],))
        return sorted(docs, key=lambda d: (d.get("doc_date") is None,
                                           d.get("doc_date") or ""))
    finally:
        conn.close()


def _self_check() -> int:
    """python documents.py -- the arithmetic, which needs no model."""
    failures = 0
    cases = [
        (LabValue(name="Haemoglobin", value="9.1", unit="g/dL"), "female", True, "low"),
        (LabValue(name="Hb", value="14", unit="g/dL"), "male", False, None),
        (LabValue(name="HbA1c", value="8.2", unit="%"), None, True, "high"),
        (LabValue(name="Platelet count", value="1,20,000"), None, True, "low"),
        (LabValue(name="SGPT", value="95", unit="U/L"), None, True, "high"),
        # A printed range must win over the built-in default.
        (LabValue(name="Haemoglobin", value="11.5", ref_low=11.0, ref_high=16.0),
         "female", False, None),
        # Unknown test with no printed range -> undecidable, NOT "normal".
        (LabValue(name="Serum Widget", value="42"), None, None, None),
    ]
    for lab, sex, expect_abnormal, expect_direction in cases:
        got = assess(lab, sex)
        if got["is_abnormal"] != expect_abnormal or got["direction"] != expect_direction:
            print(f"FAIL {lab.name} {lab.value}: expected "
                  f"{expect_abnormal}/{expect_direction}, got "
                  f"{got['is_abnormal']}/{got['direction']}")
            failures += 1

    if _canonical("SGPT") != "alt" or _canonical("Total Leucocyte Count") != "wbc":
        print("FAIL alias resolution")
        failures += 1
    if _parse_number("1,50,000") != 150000 or _parse_number("<200") != 200:
        print(f"FAIL number parsing: {_parse_number('1,50,000')}, {_parse_number('<200')}")
        failures += 1

    print(f"reference ranges: {len(REFERENCE_RANGES)}  aliases: {len(_ALIASES)}")
    print(f"extractor       : {config.PROVIDER}:{_vision_model.id}")
    print("OK" if not failures else f"{failures} FAILURE(S)")
    return 1 if failures else 0


def main() -> int:
    argv = sys.argv[1:]
    if "--ranges" in argv:
        for name, (low, high, unit) in sorted(REFERENCE_RANGES.items()):
            print(f"  {name:22s} {low:>9g} - {high:<9g} {unit}")
        return 0
    if "--file" in argv and "--encounter" in argv:
        result = ingest(argv[argv.index("--file") + 1],
                        int(argv[argv.index("--encounter") + 1]))
        import json
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return 0
    return _self_check()


if __name__ == "__main__":
    raise SystemExit(main())
