"""End-to-end HTTP smoke test against a running server.

    uv run python os_app.py          # in one terminal
    uv run python smoke_test.py      # in another

Uses urllib with explicit UTF-8 rather than curl. That is not incidental: on
Windows, `curl -F "message=<Devanagari>"` through Git Bash replaces every
non-ASCII character with '?', which reaches the agent as mojibake and makes a
perfectly correct system look like it is hallucinating. If you test this
project's multilingual paths from a shell, verify your transport first.
"""

from __future__ import annotations

import json
import sys
import time
import urllib.error
import urllib.request

BASE = "http://localhost:8047"
HINDI = "नमस्ते, मुझे तीन दिन से बुखार और खाँसी है"
EMERGENCY = "मुझे सीने में दर्द है और साँस नहीं आ रही"

passed = failed = 0


def check(label: str, ok: bool, detail: str = "") -> None:
    global passed, failed
    if ok:
        passed += 1
        print(f"  PASS  {label}" + (f"  [{detail}]" if detail else ""))
    else:
        failed += 1
        print(f"  FAIL  {label}  {detail}")


def call(method: str, path: str, payload=None, *, form: bytes | None = None,
         content_type: str | None = None):
    url = f"{BASE}{path}"
    data = form
    headers = {}
    if payload is not None:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers["Content-Type"] = "application/json; charset=utf-8"
    if content_type:
        headers["Content-Type"] = content_type
    request = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(request, timeout=180) as response:
            return response.status, json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        try:
            return exc.code, json.loads(exc.read().decode("utf-8"))
        except Exception:
            return exc.code, {}


def multipart(fields: dict[str, str]) -> tuple[bytes, str]:
    """Build a multipart body with explicit UTF-8, which curl did not."""
    boundary = "----medikiosk-smoke"
    parts = []
    for name, value in fields.items():
        parts.append(f"--{boundary}\r\n"
                     f'Content-Disposition: form-data; name="{name}"\r\n'
                     f"Content-Type: text/plain; charset=utf-8\r\n\r\n"
                     f"{value}\r\n")
    parts.append(f"--{boundary}--\r\n")
    return "".join(parts).encode("utf-8"), f"multipart/form-data; boundary={boundary}"


def main() -> int:
    session = f"smoke-{int(time.time())}"
    print(f"session: {session}\n")

    status, health = call("GET", "/api/health")
    check("health", status == 200, health.get("config", "")[:60])

    print("\n[1] session")
    status, started = call("POST", "/api/session/start", {
        "session_id": session, "name": "Sunita Sharma", "age": 58,
        "sex": "female", "language": "hi-IN", "token_number": "A-47"})
    encounter = started.get("encounter_id")
    check("session started", status == 200 and encounter, f"encounter={encounter}")

    print("\n[2] agent turn in Hindi (UTF-8 multipart)")
    body, content_type = multipart({"message": HINDI, "stream": "false",
                                    "session_id": session})
    status, run = call("POST", "/agents/kiosk/runs", form=body,
                       content_type=content_type)
    tools = [t.get("tool_name") for t in (run.get("tools") or [])]
    check("agent replied", status == 200 and bool(run.get("content")))
    check("agent called save_answers", "save_answers" in tools, ",".join(tools))

    status, detail = call("GET", f"/api/encounters/{encounter}")
    recorded = " ".join(
        (item.get("answer_text") or "").lower()
        for items in (detail.get("history_by_section") or {}).values()
        for item in items)
    symptoms = " ".join((s.get("name") or "").lower()
                        for s in (detail.get("symptoms") or []))
    # The whole point: what was SAID must be what is STORED.
    check("recorded the real complaint",
          ("fever" in recorded or "बुखार" in recorded
           or "fever" in symptoms or "cough" in symptoms),
          f"symptoms={symptoms or '(none)'}")
    check("did not invent a headache",
          "headache" not in recorded and "headache" not in symptoms)

    print("\n[3] touch answer (no model involved)")
    status, answer = call("POST", "/api/answer", {
        "session_id": session, "question_key": "personal_diet",
        "answer_text": "Vegetarian"})
    check("touch answer saved", status == 200 and answer.get("saved") == "personal_diet")

    print("\n[4] red-flag backstop (rules only, independent of the model)")
    status, answer = call("POST", "/api/answer", {
        "session_id": session, "question_key": "ros_cardioresp",
        "answer_text": "chest pain and I can't breathe"})
    check("rules raised a red flag", bool(answer.get("red_flags")),
          str([f["key"] for f in answer.get("red_flags", [])]))

    status, detail = call("GET", f"/api/encounters/{encounter}")
    check("triage escalated",
          (detail.get("encounter") or {}).get("triage_level") == "emergency")

    print("\n[5] speak")
    status, spoken = call("POST", "/api/speak", {
        "text": "## Your token is **47**\n\n- Please wait", "language_code": "en-IN",
        "dry_run": True})
    text = spoken.get("text", "")
    check("markdown stripped", "#" not in text and "*" not in text, text)
    check("numbers spelled", "forty seven" in text, text)

    print("\n[6] vitals")
    status, vitals = call("POST", "/api/vitals/capture", {"encounter_id": encounter})
    check("vitals recorded", vitals.get("recorded") is True,
          f"hr={vitals.get('heart_rate_bpm')}")
    check("marked simulated", vitals.get("simulated") is True)

    print("\n[7] consent gates the export")
    status, _ = call("GET", f"/api/encounters/{encounter}/fhir")
    check("FHIR refused without consent", status == 403, f"status={status}")

    status, granted = call("POST", "/api/consent", {
        "session_id": session, "encounter_id": encounter,
        "hi_types": ["OPConsultation", "DiagnosticReport"],
        "method": "voice", "language": "hi-IN", "audio_played": True})
    check("consent granted", bool(granted.get("granted")))

    print("\n[8] summary")
    status, made = call("POST", f"/api/encounters/{encounter}/summary", {})
    check("summary generated", status == 200 and bool(made.get("markdown")),
          f"coverage={(made.get('coverage') or {}).get('percent')}%")
    check("summary carries the draft disclaimer",
          "draft" in (made.get("markdown") or "").lower())

    status, confirmed = call("POST", f"/api/summaries/{made.get('summary_id')}/confirm",
                             {"confirmed_by": "Dr Smoke",
                              "physician_text": "Reviewed and amended."})
    check("physician confirmation recorded", bool(confirmed.get("confirmed")))

    print("\n[9] FHIR")
    status, fhir = call("GET", f"/api/encounters/{encounter}/fhir")
    bundle = fhir.get("bundle") or {}
    entries = bundle.get("entry") or []
    check("FHIR served after consent", status == 200 and bool(entries),
          f"{len(entries)} entries")
    check("structurally valid", fhir.get("structurally_valid") is True,
          str(fhir.get("problems"))[:120])
    check("Composition is first",
          bool(entries) and entries[0]["resource"]["resourceType"] == "Composition")

    print("\n[10] doctor dashboard")
    status, bookings = call("GET", "/api/bookings")
    ours = [b for b in bookings if b.get("id") == encounter]
    check("encounter on dashboard", bool(ours))
    check("emergencies sort first",
          bool(bookings) and bookings[0].get("triage_level") == "emergency",
          f"first={bookings[0].get('triage_level') if bookings else None}")

    status, audit = call("GET", "/api/audit?limit=200")
    actions = {a["action"] for a in audit}
    check("audit trail written",
          {"encounter.started", "consent.granted", "summary.generated",
           "summary.confirmed"} <= actions,
          f"{len(actions)} distinct actions")

    print(f"\n{'=' * 52}\npassed {passed}   failed {failed}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
