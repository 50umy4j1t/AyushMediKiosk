import serial
import time


# ==========================================
# SETTINGS
# ==========================================

PORT = "COM5"
BAUDRATE = 9600


# ==========================================
# CONNECT TO ARDUINO
# ==========================================

try:

    arduino = serial.Serial(
        PORT,
        BAUDRATE,
        timeout=1
    )

    # Arduino UNO resets when serial opens
    time.sleep(2)


    # ======================================
    # HEADER
    # ======================================

    print()
    print("================================")
    print("        OXIMETER MONITOR")
    print("================================")
    print()

    print("Connected to Arduino")
    print("Waiting for sensor...")
    print()


    # ======================================
    # READ DATA
    # ======================================

    while True:

        line = arduino.readline().decode(
            "utf-8",
            errors="ignore"
        ).strip()


        # Ignore empty lines
        if not line:
            continue


        # Arduino startup message
        if line == "READY":

            print("MAX30102 ready")
            print()

            continue


        # Sensor error
        if line == "ERROR":

            print("ERROR: MAX30102 not detected")

            continue


        # ==================================
        # READ BPM + SpO2
        # ==================================

        try:

            bpm, spo2 = line.split(",")


            bpm = float(bpm)
            spo2 = float(spo2)


            # ==================================
            # DISPLAY
            # ==================================

            print(
                f"Heart Rate : {bpm:.1f} BPM"
            )

            print(
                f"SpO2       : {spo2:.1f}%"
            )

            print("--------------------------------")


        except ValueError:

            # Ignore malformed data
            continue


# ==========================================
# SERIAL ERROR
# ==========================================

except serial.SerialException as e:

    print()
    print("Could not connect to Arduino.")
    print()
    print(e)


# ==========================================
# CTRL+C
# ==========================================

except KeyboardInterrupt:

    print()
    print("Stopping...")


# ==========================================
# CLOSE SERIAL
# ==========================================

finally:

    try:
        arduino.close()

    except:
        pass