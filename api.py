"""HTTP routes beyond the ones AgentOS provides.

AgentOS already serves POST /agents/kiosk/runs and POST /workflows/speak/runs.
This module adds everything else the kiosk and the doctor dashboard need, and
mounts the two static pages from the SAME FastAPI app -- which is what avoids
CORS entirely, since Agno ships no CORS configuration.

THE RED-FLAG BACKSTOP LIVES HERE, ON PURPOSE.
`/api/stt` scans every transcribed patient utterance with ontology's rule
engine BEFORE the agent ever sees it, and records anything it finds. That is
deliberate: during development, gemma4:31b-cloud replied warmly to "chest pain
and I can't breathe", said in its own words that it was recording the history,
and called no tools at all -- leaving an emergency presentation with no flag
and no record. Patient safety cannot depend on a model choosing to call a
function. The scan here runs regardless of which model is configured, whether
the agent is reachable, and whether it calls anything.
"""

from __future__ import annotations

import json
from pathlib import Path

from fastapi import FastAPI, File, Form, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

import config
import consent as consent_module
import db
import documents
import ontology
import summary as summary_module
import vitals as vitals_module


def _json(payload, status: int = 200) -> JSONResponse:
    return JSONResponse(payload, status_code=status)


def _encounter_for_session(session_id: str, *, create: bool = False) -> int | None:
    conn = db.connect()
    try:
        row = conn.execute(
            "SELECT id FROM encounters WHERE session_id = ? AND status = 'in_progress' "
            "ORDER BY id DESC LIMIT 1", (session_id,)).fetchone()
        if row:
            return int(row["id"])
        if not create:
            return None
        patient_id = db.insert(conn, "patients", name="Unidentified patient",
                               created_at=db.now(), updated_at=db.now())
        return db.insert(conn, "encounters", patient_id=patient_id,
                         kiosk_id=config.KIOSK_ID, department=config.DEPARTMENT,
                         session_id=session_id, status="in_progress",
                         started_at=db.now())
    finally:
        conn.close()


def register(app: FastAPI) -> None:
    """Attach every MediKiosk route to the AgentOS app."""

    # --- Session / identity ---------------------------------------------

    @app.post("/api/session/start")
    async def session_start(request: Request):
        body = await request.json()
        session_id = (body.get("session_id") or "").strip()
        if not session_id:
            return _json({"error": "session_id is required"}, 400)

        conn = db.connect()
        try:
            name = (body.get("name") or "").strip() or "Unidentified patient"
            abha = (body.get("abha_number") or "").strip() or None

            patient_id = None
            if abha:
                row = conn.execute("SELECT id FROM patients WHERE abha_number = ?",
                                   (abha,)).fetchone()
                patient_id = int(row["id"]) if row else None

            if patient_id is None:
                patient_id = db.insert(
                    conn, "patients", name=name, abha_number=abha,
                    abha_address=body.get("abha_address"),
                    age=body.get("age"), sex=body.get("sex"),
                    phone=body.get("phone"),
                    preferred_language=body.get("language") or config.DEFAULT_LANGUAGE,
                    created_at=db.now(), updated_at=db.now())

            encounter_id = db.insert(
                conn, "encounters", patient_id=patient_id,
                kiosk_id=config.KIOSK_ID, department=config.DEPARTMENT,
                visit_type=body.get("visit_type") or "new",
                token_number=body.get("token_number"),
                language_used=body.get("language") or config.DEFAULT_LANGUAGE,
                session_id=session_id, status="in_progress", started_at=db.now())
            db.audit(conn, "encounter.started", entity="encounters",
                     entity_id=encounter_id, detail=f"session={session_id}")
            return _json({"encounter_id": encounter_id, "patient_id": patient_id,
                          "session_id": session_id})
        finally:
            conn.close()

    @app.post("/api/abha/verify")
    async def abha_verify(request: Request):
        body = await request.json()
        return _json(consent_module.get_client().verify_abha(body.get("abha") or ""))

    # --- Speech ----------------------------------------------------------

    @app.post("/api/stt")
    async def speech_to_text(
        audio: UploadFile = File(...),
        session_id: str = Form(""),
        language: str = Form("unknown"),
        duration_s: float = Form(0.0),
    ):
        import speech

        raw = await audio.read()
        result = speech.transcribe(raw, audio.content_type or "audio/webm",
                                   language=language,
                                   duration_s=duration_s or None)

        payload = {
            "transcript": result.text,
            "language": result.language,
            "confidence": result.confidence,
            "trustworthy": result.trustworthy,
            "warnings": result.warnings,
            "error": result.error,
            # The kiosk must read a low-confidence transcript back before
            # recording it. Sarvam's measured insertion rate on Indian clinical
            # audio is high enough that silent acceptance is not defensible.
            "needs_confirmation": not result.trustworthy,
        }

        # Model-independent safety scan -- see the module docstring.
        if result.text and session_id:
            encounter_id = _encounter_for_session(session_id, create=True)
            hits = ontology.match_red_flags(result.text)
            if hits:
                conn = db.connect()
                try:
                    import tools
                    recorded = tools._scan_and_record(conn, encounter_id, result.text)
                finally:
                    conn.close()
                payload["red_flags"] = recorded
                payload["triage"] = ontology.triage_level(hits)

        return _json(payload, 200 if not result.error else 502)

    @app.post("/api/speak")
    async def speak_text(request: Request):
        """Speak an agent reply.

        The AgentOS route POST /workflows/speak/runs also works, but its body
        is form-encoded and `additional_data` arrives there as a raw JSON
        string rather than a dict -- workable, but a sharp edge to hang the
        kiosk's voice on. This is the browser-facing path: plain JSON in,
        plain JSON out, same workflow underneath.
        """
        import workflows

        body = await request.json()
        text = (body.get("text") or "").strip()
        if not text:
            return _json({"error": "text is required"}, 400)

        language = body.get("language_code") or config.DEFAULT_LANGUAGE
        if language not in config.LANGUAGE_CODES:
            language = config.DEFAULT_LANGUAGE

        result = workflows.say(text, language,
                               voice=body.get("voice") or config.DEFAULT_VOICE,
                               dry_run=bool(body.get("dry_run")))
        return _json(result)

    @app.get("/api/prompts")
    async def prompts():
        """The pre-rendered prompt manifest, so the kiosk can speak offline."""
        manifest = config.PRERENDER_DIR / "manifest.json"
        if not manifest.is_file():
            return _json({"prompts": {}, "languages": [],
                          "note": "Not built yet. Run: "
                                  "uv run python workflows.py --prerender"})
        return _json(json.loads(manifest.read_text("utf-8")))

    @app.get("/api/languages")
    async def languages():
        """Languages the kiosk picker offers.

        Only the ones whose on-screen text is actually translated. Offering a
        language whose buttons fall back to English means the patient taps
        their own script and gets an English screen -- worse than not offering
        it. config.SUPPORTED_LANGUAGES (all 11) still governs what the agent
        can speak and what /api/speak accepts.
        """
        return _json([{"code": c, "endonym": e, "english": n}
                      for c, e, n in config.SUPPORTED_LANGUAGES
                      if c in config.UI_LANGUAGES])

    # --- Ontology (drives the touch UI) ----------------------------------

    @app.get("/api/ontology")
    async def get_ontology(mode: str = "ayush"):
        """Sections and questions, so touch mode renders the same interview
        the voice path follows -- one source of truth, not two."""
        return _json([{
            "key": s.key, "title": s.title, "title_hi": s.title_hi,
            "questions": [{
                "key": q.key, "text": q.text, "text_hi": q.text_hi,
                "kind": q.kind, "options": list(q.options),
                "required": q.required, "unit": q.unit,
            } for q in s.questions],
        } for s in ontology.sections_for(mode)])

    @app.post("/api/answer")
    async def touch_answer(request: Request):
        """Record a TOUCH answer. Deliberately does not involve the model:
        a tapped choice is already structured, and round-tripping it through
        an LLM could only corrupt it."""
        body = await request.json()
        session_id = (body.get("session_id") or "").strip()
        key = (body.get("question_key") or "").strip()
        answer = (body.get("answer_text") or "").strip()

        question = ontology.QUESTIONS_BY_KEY.get(key)
        if not question:
            return _json({"error": f"unknown question_key {key!r}"}, 400)
        encounter_id = _encounter_for_session(session_id, create=True)

        conn = db.connect()
        try:
            section = next((s.key for s in ontology.SECTIONS
                            if any(q.key == key for q in s.questions)), "ros")
            conn.execute(
                "INSERT INTO history_items (encounter_id, section, question_key, "
                "question_text, answer_text, input_mode, asked_at) "
                "VALUES (?,?,?,?,?,'touch',?) "
                "ON CONFLICT(encounter_id, question_key) DO UPDATE SET "
                "answer_text=excluded.answer_text, input_mode='touch', "
                "asked_at=excluded.asked_at",
                (encounter_id, section, key, question.text, answer, db.now()))
            if key == "cc_main":
                conn.execute("UPDATE encounters SET chief_complaint=? WHERE id=?",
                             (answer, encounter_id))
            conn.commit()
            import tools
            flags = tools._scan_and_record(conn, encounter_id, answer)
        finally:
            conn.close()
        return _json({"saved": key, "encounter_id": encounter_id,
                      "red_flags": flags})

    # --- Documents --------------------------------------------------------

    @app.post("/api/documents")
    async def upload_document(file: UploadFile = File(...),
                              session_id: str = Form("")):
        encounter_id = _encounter_for_session(session_id, create=True)
        config.ensure_dirs()
        target = config.UPLOAD_DIR / f"{encounter_id}_{file.filename}"
        target.write_bytes(await file.read())
        try:
            return _json(documents.ingest(target, encounter_id))
        except Exception as exc:
            return _json({"error": str(exc)}, 500)

    @app.get("/api/encounters/{encounter_id}/timeline")
    async def get_timeline(encounter_id: int):
        return _json(documents.timeline(encounter_id))

    # --- Vitals -----------------------------------------------------------

    @app.get("/api/vitals/live")
    async def vitals_live():
        frame = vitals_module.shared_source().read()
        return _json(frame or {"valid": False, "err": "no reading"})

    @app.post("/api/vitals/capture")
    async def vitals_capture(request: Request):
        body = await request.json()
        session_id = (body.get("session_id") or "").strip()
        encounter_id = (body.get("encounter_id")
                        or _encounter_for_session(session_id, create=True))
        return _json(vitals_module.capture(int(encounter_id)))

    # --- Consent ----------------------------------------------------------

    @app.post("/api/consent")
    async def consent_grant(request: Request):
        body = await request.json()
        session_id = (body.get("session_id") or "").strip()
        encounter_id = (body.get("encounter_id")
                        or _encounter_for_session(session_id, create=True))
        try:
            return _json(consent_module.grant(
                int(encounter_id), hi_types=body.get("hi_types"),
                method=body.get("method") or "touch",
                language=body.get("language") or config.DEFAULT_LANGUAGE,
                audio_played=bool(body.get("audio_played"))))
        except ValueError as exc:
            return _json({"error": str(exc)}, 400)

    @app.get("/api/consent/{encounter_id}")
    async def consent_status(encounter_id: int):
        return _json(consent_module.status(encounter_id))

    @app.delete("/api/consent/{consent_id}")
    async def consent_revoke(consent_id: int):
        return _json(consent_module.revoke(consent_id))

    # --- Summary ----------------------------------------------------------

    @app.post("/api/encounters/{encounter_id}/summary")
    async def make_summary(encounter_id: int, request: Request):
        body = {}
        try:
            body = await request.json()
        except Exception:
            pass
        result = summary_module.generate(encounter_id,
                                         specialist=bool(body.get("specialist")))
        if body.get("purge", True):
            # Submission is the point at which session scratch stops being
            # needed. Documents are part of the record and are kept.
            result["purge"] = consent_module.purge_session(encounter_id)
        return _json(result)

    @app.get("/api/encounters/{encounter_id}/summary")
    async def get_summary(encounter_id: int):
        conn = db.connect()
        try:
            rows = db.rows(conn, "SELECT * FROM summaries WHERE encounter_id = ? "
                                 "ORDER BY id DESC LIMIT 1", (encounter_id,))
        finally:
            conn.close()
        if not rows:
            return _json({"error": "no summary yet"}, 404)
        return _json(rows[0])

    @app.post("/api/summaries/{summary_id}/confirm")
    async def confirm_summary(summary_id: int, request: Request):
        """The physician accepts or amends the draft. This is the audit trail
        proving a human reviewed it -- the PS is explicit that the summary is
        never an autonomous diagnosis."""
        body = await request.json()
        text = body.get("physician_text")
        conn = db.connect()
        try:
            conn.execute(
                "UPDATE summaries SET physician_edited = ?, physician_text = ?, "
                "confirmed_by = ?, confirmed_at = ? WHERE id = ?",
                (1 if text else 0, text, body.get("confirmed_by") or "physician",
                 db.now(), summary_id))
            conn.commit()
            db.audit(conn, "summary.confirmed", actor=body.get("confirmed_by") or "physician",
                     entity="summaries", entity_id=summary_id,
                     detail="edited" if text else "accepted unchanged")
        finally:
            conn.close()
        return _json({"summary_id": summary_id, "confirmed": True,
                      "edited": bool(text)})

    # --- FHIR (consent-gated) ---------------------------------------------

    @app.get("/api/encounters/{encounter_id}/fhir")
    async def get_fhir(encounter_id: int):
        import fhir_export
        try:
            consent_module.assert_granted(encounter_id)
        except PermissionError as exc:
            return _json({"error": str(exc), "consent_required": True}, 403)

        bundle = fhir_export.build_bundle(encounter_id)
        problems = fhir_export.validate(bundle)
        return _json({"bundle": bundle, "structurally_valid": not problems,
                      "problems": problems,
                      "note": "Structure validated locally. Profile conformance "
                              "requires the HL7 validator against the NRCeS IG."})

    @app.post("/api/encounters/{encounter_id}/push")
    async def push_fhir(encounter_id: int):
        import fhir_export
        try:
            state = consent_module.assert_granted(encounter_id)
        except PermissionError as exc:
            return _json({"error": str(exc), "consent_required": True}, 403)
        bundle = fhir_export.build_bundle(encounter_id)
        return _json(consent_module.get_client().push_bundle(
            bundle, state.get("artefact_id") or ""))

    # --- Doctor dashboard --------------------------------------------------

    @app.get("/api/bookings")
    async def bookings(booking_date: str = ""):
        conn = db.connect()
        try:
            sql = ("SELECT e.*, p.name AS patient_name, p.age, p.sex, p.phone, "
                   "p.abha_number, "
                   "(SELECT COUNT(*) FROM red_flags r WHERE r.encounter_id = e.id) AS flags, "
                   "(SELECT COUNT(*) FROM documents d WHERE d.encounter_id = e.id) AS docs, "
                   "(SELECT id FROM summaries s WHERE s.encounter_id = e.id "
                   " ORDER BY id DESC LIMIT 1) AS summary_id "
                   "FROM encounters e JOIN patients p ON p.id = e.patient_id ")
            params: tuple = ()
            if booking_date:
                sql += "WHERE date(e.started_at) = ? "
                params = (booking_date,)
            # Emergencies first, then urgent, then by arrival. A dashboard
            # sorted by time alone buries the patient who cannot wait.
            sql += ("ORDER BY CASE e.triage_level WHEN 'emergency' THEN 0 "
                    "WHEN 'urgent' THEN 1 ELSE 2 END, e.started_at DESC")
            return _json(db.rows(conn, sql, params))
        finally:
            conn.close()

    @app.get("/api/patients")
    async def patients(name: str = ""):
        conn = db.connect()
        try:
            if name:
                return _json(db.rows(conn, "SELECT * FROM patients WHERE name LIKE ? "
                                           "ORDER BY id DESC", (f"%{name}%",)))
            return _json(db.rows(conn, "SELECT * FROM patients ORDER BY id DESC"))
        finally:
            conn.close()

    @app.get("/api/encounters/{encounter_id}")
    async def encounter_detail(encounter_id: int):
        conn = db.connect()
        try:
            data = summary_module.build_structured(conn, encounter_id)
        except ValueError as exc:
            return _json({"error": str(exc)}, 404)
        finally:
            conn.close()
        data["coverage"] = summary_module.coverage(data)
        return _json(json.loads(json.dumps(data, default=str)))

    @app.patch("/api/encounters/{encounter_id}/status")
    async def set_status(encounter_id: int, request: Request):
        body = await request.json()
        new_status = body.get("status")
        if new_status not in ("in_progress", "submitted", "seen", "cancelled"):
            return _json({"error": "invalid status"}, 400)
        conn = db.connect()
        try:
            conn.execute("UPDATE encounters SET status = ?, "
                         "seen_at = CASE WHEN ? = 'seen' THEN ? ELSE seen_at END "
                         "WHERE id = ?",
                         (new_status, new_status, db.now(), encounter_id))
            conn.commit()
        finally:
            conn.close()
        return _json({"encounter_id": encounter_id, "status": new_status})

    @app.post("/api/encounters/{encounter_id}/language")
    async def set_language(encounter_id: int, request: Request):
        """Record a mid-visit language change.

        The patient may switch at any point -- they picked wrong, or a relative
        took over. The summary reports which language the history was actually
        taken in, so this has to follow them rather than staying fixed at
        whatever was tapped on the first screen.
        """
        body = await request.json()
        language = (body.get("language") or "").strip()
        if language not in config.LANGUAGE_CODES:
            return _json({"error": f"unsupported language {language!r}"}, 400)
        conn = db.connect()
        try:
            conn.execute("UPDATE encounters SET language_used = ? WHERE id = ?",
                         (language, encounter_id))
            conn.execute("UPDATE patients SET preferred_language = ? WHERE id = "
                         "(SELECT patient_id FROM encounters WHERE id = ?)",
                         (language, encounter_id))
            conn.commit()
            db.audit(conn, "encounter.language_changed", entity="encounters",
                     entity_id=encounter_id, detail=language)
        finally:
            conn.close()
        return _json({"encounter_id": encounter_id, "language": language})

    @app.get("/api/audit")
    async def audit_trail(limit: int = 100):
        conn = db.connect()
        try:
            return _json(db.rows(conn, "SELECT * FROM audit_log ORDER BY id DESC "
                                       "LIMIT ?", (min(limit, 500),)))
        finally:
            conn.close()

    @app.get("/api/health")
    async def health():
        return _json({"status": "ok", "config": config.describe(),
                      "vitals_source": vitals_module.shared_source().name})

    # --- Static ------------------------------------------------------------

    config.ensure_dirs()
    app.mount("/media/tts", StaticFiles(directory=str(config.TTS_CACHE_DIR)),
              name="tts")
    if config.PRERENDER_DIR.is_dir():
        app.mount("/audio", StaticFiles(directory=str(config.PRERENDER_DIR)),
                  name="audio")

    def _page(filename: str):
        path = config.WEB_DIR / filename
        if not path.is_file():
            return HTMLResponse(f"<h1>{filename} not built yet</h1>", status_code=404)
        return FileResponse(path)

    @app.get("/", include_in_schema=False)
    @app.get("/kiosk", include_in_schema=False)
    async def kiosk_page():
        return _page("kiosk.html")

    @app.get("/doctor", include_in_schema=False)
    async def doctor_page():
        return _page("doctor.html")

    # Static assets last, so the routes above win.
    if config.WEB_DIR.is_dir():
        app.mount("/static", StaticFiles(directory=str(config.WEB_DIR)),
                  name="static")
