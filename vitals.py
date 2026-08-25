"""Vitals capture, behind a seam.

    python vitals.py                   # self-check (mock)
    python vitals.py --watch 10        # 10 readings from the configured source
    python vitals.py --record 1        # capture one reading against encounter 1

Two sources, same frame shape, chosen by MEDIKIOSK_VITALS:

    mock      plausible physiology, no hardware. The default.
    serial    a real MAX30102 on an Arduino UNO.

    {"t": 12345, "bpm": 72, "spo2": 98, "valid": true, "finger": true, "err": ""}

RUNNING THE REAL SENSOR
    set MEDIKIOSK_VITALS=serial
    set MEDIKIOSK_SERIAL_PORT=COM5      (whatever the Arduino enumerates as)
    set MEDIKIOSK_SERIAL_BAUD=9600

SerialVitalsSource parses the protocol the sketch in heartrate.py emits --
"READY", "ERROR", or "<bpm>,<spo2>" per line at 9600 baud. It is written
against that sketch specifically; change one and change the other.

Nothing blocks if the sensor is absent: the reader retries on a background
thread, so the board can be plugged in after the kiosk is already running, and
`read()` reports WHY there is no reading (no_device, no_sensor, no_pyserial,
no_finger) rather than silently returning zeros.

NOTHING HERE IS A MEDICAL MEASUREMENT. A hobby pulse oximeter is not a cleared
device, Maxim's SpO2 algorithm is only meaningful roughly 80-100%, and readings
are dominated by how the finger is mounted -- a strap beats pinching it between
two fingers by a wide margin. Every row records its source so a mock or a toy
sensor can never be mistaken for a clinical vital.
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
    """MAX30102 on an Arduino UNO over USB serial.

    Speaks the protocol the sketch in heartrate.py actually emits -- one line
    at a time at 9600 baud:

        READY            sensor initialised
        ERROR            MAX30102 not detected
        <bpm>,<spo2>     a reading, both floats

    Written against THAT sketch, not the SparkFun JSON examples: the line
    format, the baud rate and the absence of any finger-present flag all come
    from it. If the sketch changes, this parser changes with it.

    Runs on a background thread so a stalled or unplugged sensor can never
    block a request. It handles three failures that really happen on a kiosk:

      * Opening the port resets an UNO (DTR is wired to reset), so the first
        ~2s is bootloader noise. Sleep, then flush.
      * Serial delivers torn lines. Buffer on the newline, keep the tail.
      * Someone kicks the USB cable. The outer loop reconnects forever, so the
        sensor can also be plugged in AFTER the kiosk has started.
    """

    name = "serial"

    # No reading for this long means the sensor is not usable right now.
    STALE_AFTER = 4.0

    def __init__(self, port: str | None = None, baud: int | None = None):
        self.port = port or config.SERIAL_PORT
        self.baud = baud or config.SERIAL_BAUD
        self._latest: dict | None = None
        self._status = "connecting"   # connecting|ready|no_sensor|no_device|no_pyserial
        self._stop = threading.Event()
        self._started = time.time()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        try:
            import serial
        except ImportError:
            self._status = "no_pyserial"
            return

        newline = b"\n"
        while not self._stop.is_set():
            port = None
            try:
                # Construct unopened so DTR can be lowered before opening. It
                # does not reliably suppress the UNO reset on Windows, but it
                # costs nothing and helps on some drivers.
                port = serial.Serial()
                port.port = self.port
                port.baudrate = self.baud
                port.timeout = 0.3
                port.dtr = False
                port.open()

                time.sleep(2.0)              # ride out the bootloader
                port.reset_input_buffer()
                buffer = b""

                while not self._stop.is_set():
                    chunk = port.read(128)   # returns b"" on timeout, never blocks
                    if not chunk:
                        continue
                    buffer += chunk
                    while newline in buffer:
                        raw, buffer = buffer.split(newline, 1)
                        self._handle(raw.decode("utf-8", "ignore").strip())
                    if len(buffer) > 4096:   # runaway, no newline ever seen
                        buffer = b""

            except Exception:
                # Port missing, busy (Arduino IDE Serial Monitor open), or yanked.
                self._status = "no_device"
                time.sleep(1.5)
            finally:
                try:
                    if port is not None and port.is_open:
                        port.close()
                except Exception:
                    pass

    def _handle(self, line: str) -> None:
        if not line:
            return
        if line == "READY":
            self._status = "ready"
            return
        if line == "ERROR":
            self._status = "no_sensor"
            return

        try:
            bpm_text, spo2_text = line.split(",", 1)
            bpm, spo2 = float(bpm_text), float(spo2_text)
        except ValueError:
            return                            # malformed line, ignore

        self._status = "ready"
        # The sketch sends no finger-present flag, so plausibility IS the
        # check. Out-of-band values mean no finger or an unstable trace --
        # never a real vital, and never something to record.
        valid = 30 <= bpm <= 220 and 70 <= spo2 <= 100
        self._latest = {
            "t": int((time.time() - self._started) * 1000),
            "bpm": int(round(bpm)) if valid else 0,
            "spo2": round(spo2, 1) if valid else 0,
            "valid": valid,
            "finger": valid,
            "err": "" if valid else "unstable",
            "source": self.name,
            "_rx": time.time(),
        }

    def read(self) -> dict | None:
        frame = self._latest
        if frame and (time.time() - frame["_rx"]) < self.STALE_AFTER:
            return {k: v for k, v in frame.items() if k != "_rx"}
        # Only blame the finger once the sensor has actually spoken to us.
        # Reporting "no_finger" while the port is missing sends whoever is
        # debugging the hardware looking in exactly the wrong place.
        reason = "no_finger" if self._status == "ready" else self._status
        return {"t": int((time.time() - self._started) * 1000), "bpm": 0,
                "spo2": 0, "valid": False, "finger": False, "err": reason,
                "source": self.name}

    def close(self) -> None:
        self._stop.set()


def get_source() -> VitalsSource:
    """The source config selects. Falls back to mock rather than failing."""
    if config.VITALS_SOURCE == "serial":
        try:
            return SerialVitalsSource(config.SERIAL_PORT, config.SERIAL_BAUD)
        except Exception as exc:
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
