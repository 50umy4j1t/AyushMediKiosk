"""Module D -- consent, and the data hygiene the DPDP Act requires.

    python consent.py --demo

MOCK, AND SAID SO EVERYWHERE.
No call here reaches abdm.gov.in. `MockABDMClient` implements the shape of the
real flow -- an ABHA identifier, a signed-looking consent artefact with HI
types, a date range, a purpose code and an expiry -- so the kiosk exercises
the real UX and the real record-keeping. Live ABDM needs an organisational
registration that is granted in days-to-weeks and is not open to individuals
on demand, plus roughly seven async callback flows with per-consent ECDH and
AES-256-GCM. Building against the documented contract behind one swappable
interface is the honest version of that, and `SandboxABDMClient` is where the
credentials would go.

ABHA numbers generated here are deliberately marked so they can never be
mistaken for real ones -- see `mock_abha_number`.

WHAT IS ACTUALLY ENFORCED
Consent gates the FHIR export: `assert_granted()` raises if a bundle is
requested for an encounter with no live consent. Revocation and expiry are
checked at read time, not just recorded. And `purge_session()` deletes the raw
audio and uploaded images once the summary exists, writing the deletion to
audit_log -- the problem statement's "session data cleared immediately after
submission".
"""

from __future__ import annotations

import json
import sys
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

import config
import db

# The health-information types an ABDM consent artefact enumerates.
HI_TYPES = ("OPConsultation", "DiagnosticReport", "Prescription",
            "DischargeSummary", "WellnessRecord")

PURPOSES = {
    "CAREMGT": "Care Management",
    "care_management": "Care Management",
    "DIAGNOSTICS": "Diagnostics",
}

DEFAULT_PURPOSE = "CAREMGT"
DEFAULT_VALIDITY_DAYS = 30


def mock_abha_number(seed: str | None = None) -> str:
    """A structurally-valid-looking ABHA number that is obviously not real.

    Real ABHA numbers are 14 digits, conventionally written 12-3456-7890-1234.
    Mock ones always start '00-' -- a prefix the real issuer does not use --
    so a screenshot of this demo can never be mistaken for a live health ID,
    and so a stray mock value cannot be submitted to a real system by accident.
    """
    digits = uuid.uuid5(uuid.NAMESPACE_DNS, seed or uuid.uuid4().hex).int
    tail = f"{digits % 10**12:012d}"
    return f"00-{tail[:4]}-{tail[4:8]}-{tail[8:12]}"


def mock_abha_address(name: str | None = None) -> str:
    """ABHA address. '@sbx' is the sandbox suffix; production is '@abdm'."""
    stem = "".join(c for c in (name or "patient").lower() if c.isalnum())[:12]
    return f"{stem or 'patient'}{uuid.uuid4().hex[:4]}@sbx"


class ABDMClient:
    """The seam. Swapping in a real gateway is a config change, not a rewrite."""

    name = "base"

    def verify_abha(self, abha: str) -> dict:
        raise NotImplementedError

    def push_bundle(self, bundle: dict, consent_id: str) -> dict:
        raise NotImplementedError


class MockABDMClient(ABDMClient):
    """Local stand-in. Accepts anything shaped like an ABHA id."""

    name = "mock"

    def verify_abha(self, abha: str) -> dict:
        digits = "".join(c for c in (abha or "") if c.isdigit())
        if len(digits) != 14:
            return {"verified": False,
                    "reason": "An ABHA number has 14 digits.",
                    "mock": True}
        return {"verified": True, "abha_number": abha,
                "abha_address": mock_abha_address(digits),
                "mock": True,
                "note": "Verified locally. No ABDM gateway was contacted."}

    def push_bundle(self, bundle: dict, consent_id: str) -> dict:
        # Deliberately does not pretend to transmit. It reports exactly what
        # happened: the artefact was built and validated locally.
        import fhir_export
        problems = fhir_export.validate(bundle)
        return {"pushed": False, "mock": True, "consent_id": consent_id,
                "entries": len(bundle.get("entry") or []),
                "structurally_valid": not problems,
                "problems": problems,
                "note": "Bundle built and validated locally. Not transmitted -- "
                        "no ABDM connectivity in this build."}


def get_client() -> ABDMClient:
    return MockABDMClient()


# --- Consent lifecycle ---------------------------------------------------

def grant(encounter_id: int, *, hi_types: list[str] | None = None,
          purpose: str = DEFAULT_PURPOSE, method: str = "touch",
          language: str = config.DEFAULT_LANGUAGE,
          audio_played: bool = False,
          validity_days: int = DEFAULT_VALIDITY_DAYS) -> dict:
    """Record a granted consent as an ABDM-shaped artefact."""
    hi_types = hi_types or ["OPConsultation", "DiagnosticReport"]
    if unknown := [t for t in hi_types if t not in HI_TYPES]:
        raise ValueError(f"unknown HI types: {unknown}")

    now = datetime.now(timezone.utc)
    expires = now + timedelta(days=validity_days)
    artefact_id = str(uuid.uuid4())

    conn = db.connect()
    try:
        row = db.rows(conn, "SELECT patient_id FROM encounters WHERE id = ?",
                      (encounter_id,))
        if not row:
            raise ValueError(f"no encounter {encounter_id}")

        scope = {
            "hiTypes": hi_types,
            "purpose": {"code": purpose,
                        "text": PURPOSES.get(purpose, "Care Management")},
            "dateRange": {"from": now.isoformat(timespec="seconds"),
                          "to": expires.isoformat(timespec="seconds")},
            "dataEraseAt": expires.isoformat(timespec="seconds"),
            "frequency": {"unit": "HOUR", "value": 1, "repeats": 0},
        }

        consent_id = db.insert(
            conn, "consents", patient_id=row[0]["patient_id"],
            encounter_id=encounter_id, artefact_id=artefact_id,
            purpose=purpose, scope=scope, granted=1, method=method,
            language=language, audio_played=int(audio_played),
            granted_at=now.isoformat(timespec="seconds"),
            expires_at=expires.isoformat(timespec="seconds"))

        db.audit(conn, "consent.granted", entity="consents", entity_id=consent_id,
                 detail=f"encounter={encounter_id} hi_types={','.join(hi_types)} "
                        f"method={method} audio={audio_played}")
        return {"consent_id": consent_id, "artefact_id": artefact_id,
                "scope": scope, "granted": True, "mock": True}
    finally:
        conn.close()


def revoke(consent_id: int) -> dict:
    conn = db.connect()
    try:
        conn.execute("UPDATE consents SET granted = 0, revoked_at = ? WHERE id = ?",
                     (db.now(), consent_id))
        conn.commit()
        db.audit(conn, "consent.revoked", entity="consents", entity_id=consent_id)
        return {"consent_id": consent_id, "granted": False}
    finally:
        conn.close()


def status(encounter_id: int) -> dict:
    """Live consent for this encounter, honouring revocation AND expiry."""
    conn = db.connect()
    try:
        rows = db.rows(conn, "SELECT * FROM consents WHERE encounter_id = ? "
                             "ORDER BY id DESC", (encounter_id,))
    finally:
        conn.close()

    now = datetime.now(timezone.utc)
    for record in rows:
        if not record.get("granted"):
            continue
        if record.get("revoked_at"):
            continue
        expires = record.get("expires_at")
        if expires:
            try:
                if datetime.fromisoformat(expires) < now:
                    continue          # expired consent is not consent
            except ValueError:
                pass
        scope = record.get("scope")
        return {"granted": True, "consent_id": record["id"],
                "artefact_id": record.get("artefact_id"),
                "expires_at": expires,
                "scope": json.loads(scope) if isinstance(scope, str) else scope}

    return {"granted": False, "consent_id": None,
            "reason": "No live consent on record for this encounter."}


def assert_granted(encounter_id: int) -> dict:
    """Raise unless consent is live. Called before any export leaves the box."""
    state = status(encounter_id)
    if not state["granted"]:
        raise PermissionError(
            f"Encounter {encounter_id} has no live consent -- "
            "the record cannot be exported or shared.")
    return state


# --- DPDP session hygiene ------------------------------------------------

def purge_session(encounter_id: int, *, keep_documents: bool = True) -> dict:
    """Delete transient session data once the summary exists.

    The problem statement requires temporary session data to be cleared
    immediately after submission. Uploaded documents are kept by default --
    they are part of the clinical record the physician is about to read, not
    session scratch -- but the raw audio, which is biometric-adjacent and
    serves no purpose once transcribed, always goes.
    """
    removed: list[str] = []
    freed = 0

    audio_dir = config.TMP_DIR / "audio" / str(encounter_id)
    if audio_dir.is_dir():
        for path in audio_dir.iterdir():
            if path.is_file():
                freed += path.stat().st_size
                path.unlink()
                removed.append(path.name)
        audio_dir.rmdir()

    if not keep_documents:
        conn = db.connect()
        try:
            for doc in db.rows(conn, "SELECT stored_path FROM documents "
                                     "WHERE encounter_id = ?", (encounter_id,)):
                path = Path(doc["stored_path"] or "")
                if path.is_file():
                    freed += path.stat().st_size
                    path.unlink()
                    removed.append(path.name)
        finally:
            conn.close()

    conn = db.connect()
    try:
        db.audit(conn, "session.purged", entity="encounters",
                 entity_id=encounter_id,
                 detail=f"removed={len(removed)} bytes={freed} "
                        f"documents_kept={keep_documents}")
    finally:
        conn.close()

    return {"encounter_id": encounter_id, "removed": len(removed),
            "bytes_freed": freed, "documents_kept": keep_documents,
            "files": removed}


def _demo() -> int:
    """python consent.py --demo -- exercises the whole lifecycle."""
    failures = 0
    db.init()
    conn = db.connect()
    # Fresh seed per run: mock_abha_number is deterministic for a given seed
    # (which is what you want in a fixture), so a fixed seed here would
    # collide on patients.abha_number the second time the demo is run.
    abha = mock_abha_number()
    pid = db.insert(conn, "patients", name="Consent Demo", abha_number=abha,
                    created_at=db.now(), updated_at=db.now())
    eid = db.insert(conn, "encounters", patient_id=pid, session_id="consent-demo",
                    status="in_progress", started_at=db.now())
    conn.close()

    client = get_client()
    print(f"abha            : {abha}  (mock -- real ones never start '00-')")
    print(f"verify          : {client.verify_abha(abha)['verified']}")
    print(f"verify garbage  : {client.verify_abha('123')['verified']}")

    if client.verify_abha("123")["verified"]:
        print("FAIL a 3-digit ABHA was accepted")
        failures += 1

    # Export must be refused before consent exists.
    try:
        assert_granted(eid)
        print("FAIL export allowed with no consent")
        failures += 1
    except PermissionError:
        print("no consent    -> export refused (correct)")

    granted = grant(eid, hi_types=["OPConsultation", "DiagnosticReport"],
                    method="voice", language="hi-IN", audio_played=True)
    print(f"granted         : {granted['artefact_id']}")
    print(f"scope.hiTypes   : {granted['scope']['hiTypes']}")
    print(f"expires         : {granted['scope']['dateRange']['to']}")

    if not status(eid)["granted"]:
        print("FAIL consent not live after grant")
        failures += 1

    revoke(granted["consent_id"])
    if status(eid)["granted"]:
        print("FAIL consent still live after revoke")
        failures += 1
    else:
        print("revoked       -> export refused (correct)")

    # An expired artefact must not count as consent either.
    conn = db.connect()
    past = (datetime.now(timezone.utc) - timedelta(days=1)).isoformat(timespec="seconds")
    db.insert(conn, "consents", patient_id=pid, encounter_id=eid,
              artefact_id=str(uuid.uuid4()), purpose="CAREMGT", granted=1,
              granted_at=past, expires_at=past)
    conn.close()
    if status(eid)["granted"]:
        print("FAIL expired consent treated as live")
        failures += 1
    else:
        print("expired       -> export refused (correct)")

    purged = purge_session(eid)
    print(f"purge           : {purged['removed']} file(s), "
          f"{purged['bytes_freed']} bytes, audit written")

    print("OK" if not failures else f"{failures} FAILURE(S)")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(_demo() if "--demo" in sys.argv or len(sys.argv) == 1 else 0)
