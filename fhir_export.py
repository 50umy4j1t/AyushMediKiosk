"""Module D -- the encounter as a FHIR R4 document bundle.

    python fhir_export.py --encounter 1
    python fhir_export.py --encounter 1 --out bundle.json

Produces an ABDM-shaped `OPConsultRecord`: a Bundle of type "document" whose
FIRST entry is the Composition, with every entry carrying a fullUrl and every
reference resolving inside the bundle.

R4 vs R4B -- a deviation worth stating plainly.
ABDM specifies FHIR R4. `fhir.resources` dropped R4 at version 7; the last
true-R4 release (6.5.0) is built on Pydantic v1, which cannot coexist with
Agno's Pydantic v2 in one environment. So this uses `fhir.resources.R4B`.
For the resources used here -- Composition, Patient, Encounter, Observation,
Condition, AllergyIntolerance, MedicationStatement, DocumentReference -- R4B
is unchanged from R4 and the emitted JSON is identical. The alternative was
two environments, which is worse than a documented, checkable deviation.

WHAT THIS DOES NOT DO
Nothing here contacts ABDM. There is no gateway call, no consent-manager
handshake, no ECDH key exchange. Real ABDM exchange is roughly seven async
callback flows behind an organisational registration that takes days to weeks
and is not granted to individuals on demand. This produces the artefact that
flow would carry, and consent.py mocks the consent side. `validate()` below
checks bundle STRUCTURE, which is what can be guaranteed locally; terminology
conformance needs the HL7 validator run against the NRCeS IG package, and the
README says how.
"""

from __future__ import annotations

import json
import sys
import uuid
from typing import Any

import db

SNOMED = "http://snomed.info/sct"
LOINC = "http://loinc.org"
ABHA_SYSTEM = "https://healthid.abdm.gov.in"
NRCES = "https://nrces.in/ndhm/fhir/r4/StructureDefinition"

# Vital-sign codes. These two are the ones the MAX30102 will supply.
LOINC_HEART_RATE = "8867-4"
LOINC_SPO2 = "59408-5"
LOINC_TEMPERATURE = "8310-5"
LOINC_RESP_RATE = "9279-1"

# Section codes for OPConsultRecord. Composition.type 371530004 is the one the
# ABDM profile fixes; the section codes below follow the IG's section list.
# Terminology conformance is asserted by the HL7 validator, not by this file --
# see the module docstring.
SECTION_CODES = {
    "chief_complaints": ("422843007", "Chief complaint section"),
    "medical_history": ("1003642006", "History of past illness section"),
    "allergies": ("722446000", "Allergy record"),
    "medications": ("721912009", "Medication summary document"),
    "family_history": ("422432008", "Family history section"),
    "physical_examination": ("425044008", "Physical exam section"),
    "investigations": ("721981007", "Diagnostic studies report"),
    "documents": ("371530004", "Clinical consultation report"),
}


def _urn() -> str:
    return f"urn:uuid:{uuid.uuid4()}"


def _cc(system: str, code: str, display: str) -> dict:
    return {"coding": [{"system": system, "code": code, "display": display}],
            "text": display}


def _fhir_gender(sex: str | None) -> str:
    """FHIR requires one of male|female|other|unknown; anything else is unknown."""
    value = (sex or "").strip().lower()
    return value if value in ("male", "female", "other", "unknown") else "unknown"


def _iso(value: str | None) -> str | None:
    """Pass through an ISO timestamp, or None. Never invent a date."""
    return value or None


def build_bundle(encounter_id: int) -> dict:
    """Assemble the document bundle. Returns plain JSON-ready dict."""
    from fhir.resources.R4B.allergyintolerance import AllergyIntolerance
    from fhir.resources.R4B.bundle import Bundle, BundleEntry
    from fhir.resources.R4B.composition import Composition, CompositionSection
    from fhir.resources.R4B.condition import Condition
    from fhir.resources.R4B.documentreference import DocumentReference
    from fhir.resources.R4B.encounter import Encounter
    from fhir.resources.R4B.medicationstatement import MedicationStatement
    from fhir.resources.R4B.observation import Observation
    from fhir.resources.R4B.organization import Organization
    from fhir.resources.R4B.practitioner import Practitioner

    import config
    import summary as summary_module

    conn = db.connect()
    try:
        data = summary_module.build_structured(conn, encounter_id)
    finally:
        conn.close()

    encounter_row, patient_row = data["encounter"], data["patient"]
    now = db.now()
    entries: list[tuple[str, Any]] = []          # (fullUrl, resource)

    # --- Organization / Practitioner -----------------------------------
    org_url = _urn()
    organization = Organization(
        id=org_url.rsplit(":", 1)[-1],
        name=encounter_row.get("department") or config.DEPARTMENT,
    )

    practitioner_url = _urn()
    practitioner = Practitioner(
        id=practitioner_url.rsplit(":", 1)[-1],
        name=[{"text": "Attending Physician"}],
    )

    # --- Patient --------------------------------------------------------
    patient_url = _urn()
    identifiers = []
    if patient_row.get("abha_number"):
        identifiers.append({
            "system": ABHA_SYSTEM,
            "value": patient_row["abha_number"],
            "type": _cc("http://terminology.hl7.org/CodeSystem/v2-0203",
                        "MR", "Medical record number"),
        })
    patient = Patient_ = None
    from fhir.resources.R4B.patient import Patient
    patient = Patient(
        id=patient_url.rsplit(":", 1)[-1],
        identifier=identifiers or None,
        name=[{"text": patient_row.get("name") or "Unidentified patient"}],
        gender=_fhir_gender(patient_row.get("sex")),
        birthDate=patient_row.get("dob") or None,
        telecom=([{"system": "phone", "value": patient_row["phone"]}]
                 if patient_row.get("phone") else None),
    )

    # --- Encounter ------------------------------------------------------
    encounter_url = _urn()
    encounter = Encounter(
        id=encounter_url.rsplit(":", 1)[-1],
        status="finished" if encounter_row.get("status") in ("submitted", "seen")
        else "in-progress",
        # AMB = ambulatory, i.e. an outpatient visit.
        class_fhir={"system": "http://terminology.hl7.org/CodeSystem/v3-ActCode",
                    "code": "AMB", "display": "ambulatory"},
        subject={"reference": patient_url},
        period={"start": _iso(encounter_row.get("started_at")),
                "end": _iso(encounter_row.get("completed_at"))},
    )

    sections: list[CompositionSection] = []

    def add(resource, url: str) -> None:
        entries.append((url, resource))

    # --- Chief complaint / symptoms ------------------------------------
    complaint_refs = []
    for symptom in data["symptoms"]:
        url = _urn()
        add(Condition(
            id=url.rsplit(":", 1)[-1],
            clinicalStatus=_cc("http://terminology.hl7.org/CodeSystem/condition-clinical",
                               "active", "Active"),
            category=[_cc("http://terminology.hl7.org/CodeSystem/condition-category",
                          "problem-list-item", "Problem List Item")],
            code={"text": symptom["name"]},
            subject={"reference": patient_url},
            encounter={"reference": encounter_url},
        ), url)
        complaint_refs.append({"reference": url})

    if complaint_refs or encounter_row.get("chief_complaint"):
        code, display = SECTION_CODES["chief_complaints"]
        sections.append(CompositionSection(
            title="Chief complaints",
            code=_cc(SNOMED, code, display),
            text={"status": "generated",
                  "div": _div(encounter_row.get("chief_complaint")
                              or "See recorded symptoms.")},
            entry=complaint_refs or None,
        ))

    # --- Medical history -------------------------------------------------
    history_refs = []
    for condition in data["conditions"]:
        if condition.get("category") == "family":
            continue
        url = _urn()
        status = "resolved" if condition.get("status") == "resolved" else "active"
        add(Condition(
            id=url.rsplit(":", 1)[-1],
            clinicalStatus=_cc("http://terminology.hl7.org/CodeSystem/condition-clinical",
                               status, status.title()),
            code={"text": condition["name"]},
            subject={"reference": patient_url},
            onsetDateTime=_iso(condition.get("onset_date")),
        ), url)
        history_refs.append({"reference": url})

    if history_refs:
        code, display = SECTION_CODES["medical_history"]
        sections.append(CompositionSection(
            title="Medical history", code=_cc(SNOMED, code, display),
            entry=history_refs))

    # --- Allergies -------------------------------------------------------
    allergy_refs = []
    for allergy in data["allergies"]:
        url = _urn()
        add(AllergyIntolerance(
            id=url.rsplit(":", 1)[-1],
            clinicalStatus=_cc(
                "http://terminology.hl7.org/CodeSystem/allergyintolerance-clinical",
                "active", "Active"),
            code={"text": allergy["substance"]},
            patient={"reference": patient_url},
            reaction=([{"manifestation": [{"text": allergy["reaction"]}]}]
                      if allergy.get("reaction") else None),
        ), url)
        allergy_refs.append({"reference": url})

    # Always emit the section. An absent allergy section and "none reported"
    # look identical downstream but mean very different things to a prescriber.
    code, display = SECTION_CODES["allergies"]
    sections.append(CompositionSection(
        title="Allergies", code=_cc(SNOMED, code, display),
        text={"status": "generated",
              "div": _div("No known allergies reported by the patient.")}
        if not allergy_refs else None,
        entry=allergy_refs or None,
    ))

    # --- Medications ------------------------------------------------------
    medication_refs = []
    for med in data["medications"]:
        url = _urn()
        dosage = " ".join(str(med[k]) for k in ("strength", "dose", "frequency", "timing")
                          if med.get(k))
        add(MedicationStatement(
            id=url.rsplit(":", 1)[-1],
            status="active" if med.get("is_current", 1) else "stopped",
            medicationCodeableConcept={"text": med["name"]},
            subject={"reference": patient_url},
            dosage=[{"text": dosage}] if dosage else None,
        ), url)
        medication_refs.append({"reference": url})

    if medication_refs:
        code, display = SECTION_CODES["medications"]
        sections.append(CompositionSection(
            title="Medications", code=_cc(SNOMED, code, display),
            entry=medication_refs))

    # --- Family history ---------------------------------------------------
    family_refs = []
    for condition in data["conditions"]:
        if condition.get("category") != "family":
            continue
        from fhir.resources.R4B.familymemberhistory import FamilyMemberHistory
        url = _urn()
        add(FamilyMemberHistory(
            id=url.rsplit(":", 1)[-1],
            status="completed",
            patient={"reference": patient_url},
            relationship={"text": condition.get("relation") or "family member"},
            condition=[{"code": {"text": condition["name"]}}],
        ), url)
        family_refs.append({"reference": url})

    if family_refs:
        code, display = SECTION_CODES["family_history"]
        sections.append(CompositionSection(
            title="Family history", code=_cc(SNOMED, code, display),
            entry=family_refs))

    # --- Vitals -----------------------------------------------------------
    vital_refs = []
    if data["vitals"]:
        reading = data["vitals"][0]
        simulated = reading.get("source") in ("mock", None)
        for value, loinc, display, unit, ucum in (
            (reading.get("heart_rate_bpm"), LOINC_HEART_RATE, "Heart rate", "beats/minute", "/min"),
            (reading.get("spo2_percent"), LOINC_SPO2,
             "Oxygen saturation in Arterial blood by Pulse oximetry", "%", "%"),
            (reading.get("temperature_c"), LOINC_TEMPERATURE, "Body temperature", "Cel", "Cel"),
            (reading.get("respiratory_rate"), LOINC_RESP_RATE, "Respiratory rate",
             "breaths/minute", "/min"),
        ):
            if value is None:
                continue
            url = _urn()
            add(Observation(
                id=url.rsplit(":", 1)[-1],
                status="final",
                category=[_cc("http://terminology.hl7.org/CodeSystem/observation-category",
                              "vital-signs", "Vital Signs")],
                code=_cc(LOINC, loinc, display),
                subject={"reference": patient_url},
                encounter={"reference": encounter_url},
                effectiveDateTime=_iso(reading.get("measured_at")) or now,
                valueQuantity={"value": float(value), "unit": unit,
                               "system": "http://unitsofmeasure.org", "code": ucum},
                # A simulated reading must never be indistinguishable from a
                # measured one once it leaves this system.
                note=[{"text": "Simulated reading (no sensor attached) -- "
                               "not a clinical measurement."}] if simulated else None,
            ), url)
            vital_refs.append({"reference": url})

    if vital_refs:
        code, display = SECTION_CODES["physical_examination"]
        sections.append(CompositionSection(
            title="Physical examination", code=_cc(SNOMED, code, display),
            entry=vital_refs))

    # --- Investigations from scanned documents ---------------------------
    investigation_refs = []
    for finding in data["findings"]:
        if finding["kind"] != "lab_value":
            continue
        url = _urn()
        note = None
        if finding.get("is_abnormal"):
            direction = finding.get("abnormal_direction") or "abnormal"
            note = [{"text": f"Outside reference range ({direction})."}]
        add(Observation(
            id=url.rsplit(":", 1)[-1],
            status="final",
            category=[_cc("http://terminology.hl7.org/CodeSystem/observation-category",
                          "laboratory", "Laboratory")],
            code={"text": finding["name"]},
            subject={"reference": patient_url},
            effectiveDateTime=_iso(finding.get("observed_date")) or now,
            valueString=f"{finding.get('value') or ''} "
                        f"{finding.get('unit') or ''}".strip() or None,
            referenceRange=([{
                "low": {"value": finding["ref_low"]} if finding.get("ref_low") is not None else None,
                "high": {"value": finding["ref_high"]} if finding.get("ref_high") is not None else None,
            }] if finding.get("ref_low") is not None or finding.get("ref_high") is not None
                else None),
            interpretation=[_cc(
                "http://terminology.hl7.org/CodeSystem/v3-ObservationInterpretation",
                "H" if finding.get("abnormal_direction") == "high" else "L",
                "High" if finding.get("abnormal_direction") == "high" else "Low")]
            if finding.get("is_abnormal") else None,
            note=note,
        ), url)
        investigation_refs.append({"reference": url})

    for document in data["documents"]:
        url = _urn()
        add(DocumentReference(
            id=url.rsplit(":", 1)[-1],
            status="current",
            type={"text": document.get("doc_type") or "document"},
            subject={"reference": patient_url},
            date=_iso(document.get("uploaded_at")) or now,
            description=f"{document.get('doc_type') or 'document'} "
                        f"dated {document.get('doc_date') or 'unknown'}",
            content=[{"attachment": {
                "contentType": document.get("mime_type") or "application/octet-stream",
                "title": document.get("filename") or "scan",
            }}],
        ), url)
        investigation_refs.append({"reference": url})

    if investigation_refs:
        code, display = SECTION_CODES["investigations"]
        sections.append(CompositionSection(
            title="Investigations", code=_cc(SNOMED, code, display),
            entry=investigation_refs))

    # --- Composition (must be entry 0) -----------------------------------
    composition_url = _urn()
    composition = Composition(
        id=composition_url.rsplit(":", 1)[-1],
        meta={"profile": [f"{NRCES}/OPConsultRecord"]},
        status="final",
        type=_cc(SNOMED, "371530004", "Clinical consultation report"),
        subject={"reference": patient_url},
        encounter={"reference": encounter_url},
        date=_iso(encounter_row.get("submitted_at")
                  or encounter_row.get("started_at")) or now,
        author=[{"reference": practitioner_url}],
        title="OP Consultation Record",
        custodian={"reference": org_url},
        section=sections or None,
    )

    ordered = [(composition_url, composition), (patient_url, patient),
               (encounter_url, encounter), (practitioner_url, practitioner),
               (org_url, organization)] + entries

    bundle = Bundle(
        id=str(uuid.uuid4()),
        meta={"lastUpdated": now},
        identifier={"system": "https://medikiosk.local/bundle",
                    "value": str(uuid.uuid4())},
        type="document",
        timestamp=now,
        entry=[BundleEntry(fullUrl=url, resource=resource)
               for url, resource in ordered],
    )
    return json.loads(bundle.model_dump_json(exclude_none=True))


def _div(text: str) -> str:
    """Minimal XHTML narrative, escaped."""
    from html import escape
    return f'<div xmlns="http://www.w3.org/1999/xhtml">{escape(text)}</div>'


def validate(bundle: dict) -> list[str]:
    """Structural checks we can guarantee locally.

    This is NOT profile conformance -- that requires the HL7 validator against
    the NRCeS IG package. It catches the structural mistakes that make a
    document bundle unusable regardless of terminology.
    """
    problems: list[str] = []

    if bundle.get("resourceType") != "Bundle":
        problems.append("root is not a Bundle")
    if bundle.get("type") != "document":
        problems.append(f"Bundle.type is {bundle.get('type')!r}, expected 'document'")

    entries = bundle.get("entry") or []
    if not entries:
        problems.append("bundle has no entries")
        return problems

    first = (entries[0].get("resource") or {}).get("resourceType")
    if first != "Composition":
        problems.append(f"first entry is {first}, must be Composition")

    urls: set[str] = set()
    for index, entry in enumerate(entries):
        url = entry.get("fullUrl")
        if not url:
            problems.append(f"entry {index} has no fullUrl")
        elif url in urls:
            problems.append(f"duplicate fullUrl {url}")
        else:
            urls.add(url)
        if not (entry.get("resource") or {}).get("resourceType"):
            problems.append(f"entry {index} has no resource")

    # Every internal reference must resolve inside the bundle -- a dangling
    # reference is the most common reason a document bundle is rejected.
    def walk(node, path="") -> None:
        if isinstance(node, dict):
            for key, value in node.items():
                if key == "reference" and isinstance(value, str):
                    if value.startswith("urn:uuid:") and value not in urls:
                        problems.append(f"unresolved reference {value} at {path}")
                else:
                    walk(value, f"{path}.{key}")
        elif isinstance(node, list):
            for i, item in enumerate(node):
                walk(item, f"{path}[{i}]")

    walk(entries)

    composition = entries[0].get("resource") or {}
    for required in ("status", "type", "subject", "date", "author", "title"):
        if not composition.get(required):
            problems.append(f"Composition.{required} is missing (required)")

    return problems


def main() -> int:
    argv = sys.argv[1:]
    if "--encounter" not in argv:
        print(__doc__)
        return 2

    encounter_id = int(argv[argv.index("--encounter") + 1])
    bundle = build_bundle(encounter_id)
    problems = validate(bundle)

    if "--out" in argv:
        path = argv[argv.index("--out") + 1]
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(bundle, handle, indent=2, ensure_ascii=False)
        print(f"wrote {path}")
    else:
        print(json.dumps(bundle, indent=2, ensure_ascii=False)[:2000])
        print("  ... (truncated; use --out to write the whole bundle)")

    kinds: dict[str, int] = {}
    for entry in bundle["entry"]:
        kind = entry["resource"]["resourceType"]
        kinds[kind] = kinds.get(kind, 0) + 1
    print(f"\nentries: {len(bundle['entry'])}  " +
          "  ".join(f"{k}={v}" for k, v in sorted(kinds.items())))
    print(f"sections: {len(bundle['entry'][0]['resource'].get('section') or [])}")

    if problems:
        print(f"\nSTRUCTURAL PROBLEMS ({len(problems)}):")
        for problem in problems:
            print(f"  - {problem}")
        return 1
    print("\nstructure OK (profile conformance still needs the HL7 validator)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
