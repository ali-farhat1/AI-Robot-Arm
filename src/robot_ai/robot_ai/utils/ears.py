#!/usr/bin/env python3
"""Skye's ears: microphone -> Moonshine Medium Streaming -> /ai/request.


Every finished sentence is published on /ai/request, the same topic the
UI publishes typed messages on, so the brain cannot tell voice from typing.

NOTE: need to make the wakeword. need to make it like a conversation so it keeps on going without 
needing the wakeword again and again.

"""

import queue
import re
import threading
import time

import rclpy
import sounddevice as sd
from moonshine_voice import ModelArch, get_model_for_language
from moonshine_voice.transcriber import Transcriber, TranscriptEventListener
from rclpy.node import Node
from std_msgs.msg import Bool, String

SAMPLE_RATE = 16000

# False = mic on means every sentence goes through (the button is the gate).
# True  = only sentences starting with "hey skye" / "hey sky" go through,
#         with the wake phrase stripped off before sending.
WAKE_WORD_REQUIRED = False
WAKE_PHRASE = re.compile(r"^\s*hey\s+(skye|sky)\b[,.!]?\s*", re.IGNORECASE)


class Ears(Node, TranscriptEventListener):
    def __init__(self):
        Node.__init__(self, "ears")
        self.request_pub = self.create_publisher(String, "/ai/request", 10)
        # What was heard, so the UI can show it in the chat.
        self.transcript_pub = self.create_publisher(String, "/voice/transcript", 10)
        # The UI mic button turns listening on and off. Starts off.
        self.enabled = False
        self.create_subscription(Bool, "/mic/enabled", self.on_mic_toggle, 10)
        # Listen for Skye's replies so the mic can ignore Skye's own voice.
        self.create_subscription(String, "/ai/response", self.on_response, 10)
        self.mute_until = 0.0

    def on_mic_toggle(self, msg):
        self.enabled = msg.data
        self.get_logger().info(f"Mic {'on' if self.enabled else 'off'}")

    def on_response(self, msg):
        # espeak-ng talks at roughly 15 characters per second. Stay muted
        # a little longer than the reply should take, or Skye hears itself
        # and answers its own voice forever.
        self.mute_until = time.time() + len(msg.data) / 12.0 + 1.0

    def on_line_completed(self, event):
        text = event.line.text.strip()
        if not text or not self.enabled or time.time() < self.mute_until:
            return
        if WAKE_WORD_REQUIRED:
            match = WAKE_PHRASE.match(text)
            if not match:
                self.get_logger().info(f"(ignored, no wake phrase) {text}")
                return
            command = text[match.end():].strip() or "hello"
        else:
            command = text
        self.get_logger().info(f"Heard: {text}")
        heard = String()
        heard.data = text          # full sentence, for the UI chat
        self.transcript_pub.publish(heard)
        msg = String()
        msg.data = command         # wake phrase stripped, for the brain
        self.request_pub.publish(msg)


def main():
    rclpy.init()
    ears = Ears()

    ears.get_logger().info("Loading Moonshine medium streaming...")
    model_path, model_arch = get_model_for_language(
        "en", ModelArch.MEDIUM_STREAMING)
    transcriber = Transcriber(model_path=model_path, model_arch=model_arch,
                              update_interval=0.3)
    stream = transcriber.create_stream(update_interval=0.3)
    stream.add_listener(ears)
    stream.start()

    # ROS callbacks (the mute timer) run in their own thread.
    threading.Thread(target=rclpy.spin, args=(ears,), daemon=True).start()

    chunks = queue.Queue()

    def on_audio(indata, frames, time_info, status):
        chunks.put(indata[:, 0].copy())

    ears.get_logger().info("Ready. Mic is OFF until you press the UI mic button. Ctrl+C to stop.")
    try:
        # The ALSA->Pulse bridge sometimes times out on first open.
        for attempt in (1, 2):
            try:
                mic = sd.InputStream(samplerate=SAMPLE_RATE, channels=1,
                                     dtype="float32", blocksize=1600,
                                     callback=on_audio)
                mic.start()
                break
            except sd.PortAudioError:
                if attempt == 2:
                    raise
                time.sleep(1)

        with mic:
            while rclpy.ok():
                chunk = chunks.get()
                if not ears.enabled or time.time() < ears.mute_until:
                    continue  # mic off, or Skye is speaking (own voice)
                stream.add_audio(chunk.tolist(), SAMPLE_RATE)
    except KeyboardInterrupt:
        pass
    finally:
        stream.stop()
        transcriber.close()
        ears.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
