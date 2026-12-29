"""Get photos from the ESP32 camera over WiFi (HTTP).

The camera has a fixed address (192.168.137.50) on the hotspot, but
WSL cannot reach the hotspot subnet, so Windows relays it:
127.0.0.1:80/81 -> 192.168.137.50:80/81 (netsh portproxy, set once,
survives reboots). open_camera() tries that relay first, then falls
back to scanning the hotspot subnet. Set SKYE_CAMERA_IP, or pass an
IP to open_camera(), to skip both.

No serial, no base64 chunks, no ACK/NACK - TCP already resends lost
bytes, which is the whole job the old protocol was doing by hand.

Run it directly for a quick test (works in WSL or Windows):
    python3 camera.py            # find camera, save test.jpg
    python3 camera.py 192.168.137.21
    
"""

import http.client
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO

from PIL import Image


def _is_camera(ip, timeout=0.4):
    """True if something at this address serves the camera console."""
    try:
        conn = http.client.HTTPConnection(ip, 80, timeout=timeout)
        conn.request("GET", "/")
        body = conn.getresponse().read(4096)
        conn.close()
        return b"ROBOT ARM" in body or b"AI CAM" in body
    except Exception:
        return False


def find_camera_ip():
    """Find the camera: Windows relay first, hotspot subnet scan second.

    WSL cannot reach 192.168.137.x directly, so the normal path is
    the portproxy relay on 127.0.0.1. The scan still helps when
    running on Windows itself, where the subnet is reachable.
    """
    env_ip = os.environ.get("SKYE_CAMERA_IP")
    if env_ip:
        return env_ip

    if _is_camera("127.0.0.1", timeout=3.0):
        print("Camera found via Windows relay (127.0.0.1)")
        return "127.0.0.1"

    print("Looking for the camera on 192.168.137.x ...")
    with ThreadPoolExecutor(max_workers=64) as pool:
        for last, found in zip(range(2, 255),
                               pool.map(lambda n: _is_camera(
                                   f"192.168.137.{n}"), range(2, 255))):
            if found:
                ip = f"192.168.137.{last}"
                print(f"Camera found at {ip}")
                return ip
    return None


class WifiCamera:
    """The ESP32-CAM over WiFi: single photos and the MJPEG stream."""

    def __init__(self, ip, timeout=3.0, capture_port=80, stream_port=81):
        self.ip = ip
        self.timeout = timeout
        self.capture_port = capture_port
        self.stream_port = stream_port
        self.conn = None
        self._stream = None

    def _get(self, path):
        # Try once on the kept-open connection, once on a fresh one.
        # The kept-open one may have died quietly since the last look.
        for attempt in (1, 2):
            try:
                if self.conn is None:
                    self.conn = http.client.HTTPConnection(
                        self.ip, self.capture_port, timeout=self.timeout)
                self.conn.request("GET", path)
                response = self.conn.getresponse()
                data = response.read()
                if response.status != 200:
                    raise OSError(f"camera said HTTP {response.status}")
                return data
            except Exception:
                self.close()
                if attempt == 2:
                    raise

    def capture_jpeg(self):
        """Raw JPEG bytes of one photo. Raises if unreachable."""
        return self._get("/capture")

    def check(self):
        """True if the camera answers its console page."""
        try:
            self._get("/")
            return True
        except Exception:
            return False

    def stream(self):
        """Start (once) and return the MJPEG stream reader."""
        if self._stream is None:
            self._stream = MjpegStream(self.ip, self.stream_port).start()
        return self._stream

    def close(self):
        if self.conn is not None:
            try:
                self.conn.close()
            except Exception:
                pass
            self.conn = None
        if self._stream is not None:
            self._stream.stop()
            self._stream = None


class MjpegStream:
    """Reads the ESP32 MJPEG stream in a thread, keeps only the newest frame.

    JPEG frames are found by their start/end markers (FF D8 / FF D9),
    from Ali's old recamera.py. Keeping only the latest frame means
    face tracking never works on stale pictures.
    """

    def __init__(self, ip, port=81, path="/stream"):
        self.ip = ip
        self.port = port
        self.path = path
        self._frame = None          # latest JPEG bytes
        self._frame_time = 0.0
        self._count = 0
        self._lock = threading.Lock()
        self._stop = threading.Event()

    def start(self):
        threading.Thread(target=self._run, daemon=True).start()
        return self

    def stop(self):
        self._stop.set()

    def latest(self):
        """(jpeg_bytes, timestamp, frame_number) of the newest frame."""
        with self._lock:
            return self._frame, self._frame_time, self._count

    def _run(self):
        while not self._stop.is_set():
            try:
                conn = http.client.HTTPConnection(self.ip, self.port,
                                                  timeout=5)
                conn.request("GET", self.path)
                response = conn.getresponse()
                if response.status != 200:
                    raise OSError(f"stream said HTTP {response.status}")
                self._read_frames(response)
            except Exception as e:
                if not self._stop.is_set():
                    print(f"Stream lost ({e}), reconnecting...")
                    time.sleep(1)

    def _read_frames(self, response):
        buf = bytearray()
        while not self._stop.is_set():
            chunk = response.read1(8192)
            if not chunk:
                raise OSError("stream closed")
            buf += chunk
            # Pull out every complete JPEG; keep only the last one.
            while True:
                start = buf.find(b"\xff\xd8")
                if start == -1:
                    buf.clear()
                    break
                end = buf.find(b"\xff\xd9", start + 2)
                if end == -1:
                    del buf[:start]     # wait for the rest of this frame
                    break
                jpeg = bytes(buf[start:end + 2])
                del buf[:end + 2]
                with self._lock:
                    self._frame = jpeg
                    self._frame_time = time.time()
                    self._count += 1


def open_camera(ip=None):
    """Open the camera. Same name/role as the serial version.

    No IP given means: find it on the hotspot subnet. An old serial
    port argument ("/dev/ttyUSB0", "COM9") is ignored, so old calls
    keep working.
    """
    if ip and (ip.startswith("/") or ip.startswith("-")
               or ip.upper().startswith("COM")):
        ip = None  # old serial port, or a flag like --show passed by mistake
    if not ip:
        ip = find_camera_ip()
    if not ip:
        print("ESP32 camera not found - is the laptop hotspot on "
              "(2.4 GHz) and the board powered?")
        return WifiCamera("192.168.137.1")  # placeholder, will fail soft
    cam = WifiCamera(ip)
    if cam.check():
        print(f"ESP32 camera ready at http://{ip}/ (WiFi)")
    else:
        print(f"Camera at {ip} not answering yet - will retry on each look.")
    return cam


def capture_image(cam, timeout=None):
    """One photo as a PIL Image, or None if the look failed."""
    try:
        jpeg = cam.capture_jpeg()
    except Exception as e:
        print(f"Camera capture failed: {e}")
        return None
    image = Image.open(BytesIO(jpeg)).convert("RGB")
    image.load()  # decode now, so a bad JPEG fails here, not later
    # Mirror it, selfie-style, so left/right feels natural on screen.
    return image.transpose(Image.FLIP_LEFT_RIGHT)


if __name__ == "__main__":
    import sys

    cam = open_camera(sys.argv[1] if len(sys.argv) > 1 else None)
    start = time.time()
    image = capture_image(cam)
    took_ms = (time.time() - start) * 1000
    if image is None:
        print("No image. Check the hotspot is on and the board powered.")
    else:
        image.save("test.jpg")
        print(f"Got {image.size[0]}x{image.size[1]} in {took_ms:.0f} ms, "
              "saved test.jpg")