"""Vitals capture, behind a seam. Hardware is deferred.

    python vitals.py --watch 10        # 10 readings from the configured source
    python vitals.py --record 1        # capture one reading against encounter 1

The sensor is not in hand yet, so only MockVitalsSource is wired up. It emits
the SAME frame shape the Arduino will, so the kiosk card, the database rows
and the FHIR Observations are all genuinely exercised now and none of them
change when the hardware arrives:

    {"t": 12345, "bpm": 72, "spo2": 98, "valid": true, "finger": true, "err": ""}

WHEN THE SENSOR ARRIVES
Buy a MAX30102 breakout, not a MAX30210 -- despite the similar name, MAX30210
is a discontinued *temperature* sensor in a 0.97 mm die-scale package with no
hobby breakout. The optical heart-rate part glows red/green when powered and
has a clear window; a temperature part has neither.

Then: flash arduino/vitals.ino (SparkFun MAX3010x library -- note its class is
called MAX30105 even on a MAX30102 board), set MEDIKIOSK_VITALS=serial and
MEDIKIOSK_SERIAL_PORT=COMn, and implement SerialVitalsSource below. BPM and
SpO2 are computed on the Arduino; the host only parses lines. Two gotchas
worth writing down now: opening the port asserts DTR and reboots the board, so
sleep ~2s and flush before reading; and buffer on b"\\n" keeping the partial
tail, because serial reads arrive torn mid-line.

NOTHING HERE IS A MEDICAL MEASUREMENT. A hobby pulse oximeter is not a
cleared device, Maxim's SpO2 algorithm is only meaningful roughly 80-100%, and
readings are dominated by how the finger is mounted. Every row records its
source so a mock or a toy sensor can never be mistaken for a clinical vital.
"""

from __future__ import annotations

import math
import random
import sys
import threading
import time
from typing import Iterator

import config
import db


class VitalsSource:
    """Interface every source implements. The app never imports pyserial."""

    name = "base"

    def read(self) -> dict | None:
        """Latest frame, or None if nothing usable yet."""
        raise NotImplementedError

    def stream(self, count: int = 10, interval: float = 1.0) -> Iterator[dict]:
        for _ in range(count):
            if frame := self.read():
                yield frame
            time.sleep(interval)

    def close(self) -> None:
        pass


class MockVitalsSource(VitalsSource):
    """Plausible physiology, no hardware.

    Deliberately not a constant: it walks slowly around a resting baseline with
    respiratory sinus arrhythmia, and scripts a finger-removed episode so the
    'sensor lost contact' path can be demonstrated on purpose rather than only
    when something breaks.
    """

    name = "mock"

    def __init__(self, seed: int | None = None, *, misbehave_after: int = 8):
        self._random = random.Random(seed)
        self._bpm = 74.0
        self._spo2 = 98.0
        self._tick = 0
        self._misbehave_after = misbehave_after
        self._start = time.time()

    def read(self) -> dict:
        self._tick += 1

        # Scripted 3-tick dropout, so the UI's no-finger state gets exercised.
        finger = not (self._misbehave_after
                      <= self._tick < self._misbehave_after + 3)

        # Random walk, pulled gently back towards baseline, plus a breathing
        # cycle -- a flat number reads as fake to anyone who looks closely.
        self._bpm += self._random.gauss(0, 1.2) + (74.0 - self._bpm) * 0.15
        self._spo2 += self._random.gauss(0, 0.25) + (98.0 - self._spo2) * 0.2
        self._spo2 = min(100.0, max(93.0, self._spo2))
        breathing = 2.0 * math.sin((time.time() - self._start) / 4.0)

        bpm = int(round(self._bpm + breathing))
        spo2 = round(self._spo2, 1)
        valid = finger and 30 <= bpm <= 220 and 70 <= spo2 <= 100

        return {
            "t": int((time.time() - self._start) * 1000),
            "bpm": bpm if valid else 0,
            "spo2": spo2 if valid else 0,
            "valid": valid,
            "finger": finger,
            "err": "" if valid else ("no_finger" if not finger else "unstable"),
            "source": self.name,
        }


class SerialVitalsSource(VitalsSource):
    """MAX30102 over USB serial. Not implemented -- no hardware yet.

    Kept as a named class so the seam is visible and config already routes to
    it; see the module docstring for what implementing it involves.
    """

    name = "serial"

    def __init__(self, port: str | None = None, baud: int | None = None):
        raise NotImplementedError(
            "SerialVitalsSource is not implemented -- the MAX30102 is not in "
            "hand yet. Run with MEDIKIOSK_VITALS=mock. See the module "
            "docstring for the implementation notes."
        )


def get_source() -> VitalsSource:
    """The source config selects. Falls back to mock rather than failing."""
    if config.VITALS_SOURCE == "serial":
        try:
            return SerialVitalsSource(config.SERIAL_PORT, config.SERIAL_BAUD)
        except NotImplementedError as exc:
            print(f"vitals: {exc}\nvitals: falling back to mock", file=sys.stderr)
    return MockVitalsSource()


_source: VitalsSource | None = None
_lock = threading.Lock()


def shared_source() -> VitalsSource:
    """Process-wide source, so the API doesn't spin up one per request."""
    global _source
    with _lock:
        if _source is None:
            _source = get_source()
        return _source


def capture(encounter_id: int, *, samples: int = 5,
            source: VitalsSource | None = None) -> dict:
    """Take several readings, keep the median valid one, and record it.

    Median rather than latest: a single frame from an optical sensor is noisy,
    and one bad sample should not become the number in a clinical record.
    """
    source = source or shared_source()
    frames = [f for f in (source.read() for _ in range(samples)) if f and f["valid"]]

    if not frames:
        return {"type": "vitals", "recorded": False,
                "reason": "no valid reading -- check the finger is on the sensor"}

    bpms = sorted(f["bpm"] for f in frames)
    spo2s = sorted(f["spo2"] for f in frames)
    middle = len(frames) // 2

    conn = db.connect()
    try:
        vitals_id = db.insert(
            conn, "vitals", encounter_id=encounter_id, source=source.name,
            heart_rate_bpm=bpms[middle], spo2_percent=spo2s[middle],
            device="MAX30102 (mock)" if source.name == "mock" else "MAX30102",
            quality="good" if len(frames) == samples else "unstable",
            raw={"frames": frames}, measured_at=db.now())
        db.audit(conn, "vitals.captured", entity="vitals", entity_id=vitals_id,
                 detail=f"source={source.name} hr={bpms[middle]} spo2={spo2s[middle]}")
    finally:
        conn.close()

    return {"type": "vitals", "recorded": True, "vitals_id": vitals_id,
            "heart_rate_bpm": bpms[middle], "spo2_percent": spo2s[middle],
            "source": source.name, "valid_samples": len(frames),
            "samples": samples,
            # Surfaced so no UI can present a simulated number as measured.
            "simulated": source.name == "mock"}


def _self_check() -> int:
    failures = 0
    source = MockVitalsSource(seed=7, misbehave_after=4)
    frames = [source.read() for _ in range(10)]

    if not any(not f["finger"] for f in frames):
        print("FAIL mock never simulated a lost finger")
        failures += 1
    valid = [f for f in frames if f["valid"]]
    if not (5 <= len(valid) <= 9):
        print(f"FAIL unexpected valid count: {len(valid)}/10")
        failures += 1
    for f in valid:
        if not (50 <= f["bpm"] <= 110 and 93 <= f["spo2"] <= 100):
            print(f"FAIL implausible frame: {f}")
            failures += 1
            break
    if any(f["bpm"] for f in frames if not f["finger"]):
        print("FAIL a no-finger frame carried a heart rate")
        failures += 1

    db.init()
    conn = db.connect()
    pid = db.insert(conn, "patients", name="Vitals Test", created_at=db.now(),
                    updated_at=db.now())
    eid = db.insert(conn, "encounters", patient_id=pid, session_id="vitals-check",
                    status="in_progress", started_at=db.now())
    conn.close()

    result = capture(eid, samples=5, source=MockVitalsSource(seed=3))
    if not result["recorded"] or not result["simulated"]:
        print(f"FAIL capture: {result}")
        failures += 1

    print(f"source   : {get_source().name}")
    print(f"captured : hr={result.get('heart_rate_bpm')} "
          f"spo2={result.get('spo2_percent')} simulated={result.get('simulated')}")
    print("OK" if not failures else f"{failures} FAILURE(S)")
    return 1 if failures else 0


def main() -> int:
    argv = sys.argv[1:]
    if "--watch" in argv:
        count = int(argv[argv.index("--watch") + 1])
        for frame in shared_source().stream(count, interval=0.4):
            state = "ok" if frame["valid"] else frame["err"]
            print(f"  bpm={frame['bpm']:3d}  spo2={frame['spo2']:5}  {state}")
        return 0
    if "--record" in argv:
        import json
        print(json.dumps(capture(int(argv[argv.index("--record") + 1])), indent=2))
        return 0
    return _self_check()


if __name__ == "__main__":
    raise SystemExit(main())
