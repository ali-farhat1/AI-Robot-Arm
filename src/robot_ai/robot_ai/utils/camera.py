"""Get one JPEG from the ESP32 camera over serial.

Protocol:
    Python sends "GET"
    ESP32 sends "BEGIN <base64 length>"
    ESP32 sends "CHUNK <index> <length> <checksum> <base64 piece>"
    Python replies "ACK <index>" or "NACK <index>" for every chunk

The ACK/NACK part matters in WSL: CH340 + usbipd can drop bytes, so a bad
chunk gets sent again instead of ruining the whole image.
"""

import base64
import time
from io import BytesIO

import serial
from PIL import Image



def open_camera(port="/dev/ttyUSB0"):
    ser = serial.Serial()
    ser.port = port
    ser.baudrate = 115200
    ser.timeout = 1
    ser.dtr = False   # <-- Prevents holding EN / IO0 active!
    ser.rts = False   # <-- Prevents resetting or trapping in flash mode!
    ser.open()

    print("Waiting for ESP32...")
    time.sleep(3)  # ESP32 may reset when serial opens
    ser.reset_input_buffer()
    return ser


def capture_image(ser, timeout=60):
    """Ask for one photo and return it as a PIL image, or None if it failed."""
    ser.reset_input_buffer()  # Wipes old messages before asking for a photo
    ser.write(b"GET\n")
    ser.flush()

    deadline = time.time() + timeout
    encoded_length = None

    # First wait for BEGIN, skipping the ESP32 echoing "GET" back at us.
    while time.time() < deadline:
        line = ser.readline().strip()
        if not line:
            continue
        print("ESP32 response:", repr(line.decode("utf-8", errors="ignore")))
        if line.startswith(b"BEGIN "):
            encoded_length = int(line.split()[1])
            break
        if line.startswith((b"CAMERA_ERROR", b"CAMERA_CAPTURE_ERROR",
                            b"MEMORY_ERROR", b"ENCODING_ERROR")):
            return None

    if encoded_length is None:
        print("No valid image header received.")
        return None

    print("Expected bytes:", encoded_length)

    encoded_data = bytearray()
    expected_chunk = 0

    while len(encoded_data) < encoded_length and time.time() < deadline:
        line = ser.readline().strip()
        if not line:
            # Nothing arrived. Ask for the chunk we are still waiting for.
            ser.write(f"NACK {expected_chunk}\n".encode())
            continue

        parts = line.split(b" ", 4)
        if len(parts) != 5 or parts[0] != b"CHUNK":
            continue

        try:
            index = int(parts[1])
            length = int(parts[2])
            checksum = int(parts[3])
        except ValueError:
            ser.write(f"NACK {expected_chunk}\n".encode())
            continue

        data = parts[4]

        # A repeated chunk means our last ACK got lost. ACK it again,
        # but do not add the same bytes twice.
        if index < expected_chunk:
            ser.write(f"ACK {index}\n".encode())
            continue

        if index != expected_chunk or len(data) != length \
                or sum(data) % 65536 != checksum:
            print(f"Bad chunk {index}, asking again")
            ser.write(f"NACK {expected_chunk}\n".encode())
            continue

        encoded_data.extend(data)
        expected_chunk += 1
        ser.write(f"ACK {index}\n".encode())
        print(f"\rReceived {len(encoded_data)}/{encoded_length} bytes", end="")

    print()
    if len(encoded_data) != encoded_length:
        print(f"Incomplete image transmission! Got {len(encoded_data)} bytes.")
        return None

    try:
        image_bytes = base64.b64decode(encoded_data, validate=True)
        image = Image.open(BytesIO(image_bytes))
        image.load()  # actually decode it now, so bad JPEGs fail here
    except Exception as error:
        print("Could not decode image:", error)
        return None

    print("Image received successfully!")
    print("Resolution:", image.size)
    if __name__ != "__main__":
        image.save("captured_image_func.jpg")
    return image


if __name__ == "__main__":
    import sys

    # WSL:     python3 esp32_camera.py /dev/ttyUSB0
    # Windows: python esp32_camera.py COM9
    port = sys.argv[1] if len(sys.argv) > 1 else "/dev/ttyUSB0"
    ser = open_camera(port)
    try:
        while True:
            input("\nPress ENTER to capture image...")
            image = capture_image(ser)
            if image is not None:
                image.save("captured_image.jpg")
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        ser.close()
