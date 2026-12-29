import numpy as np
import sounddevice as sd

SAMPLE_RATE = 16000  # what wake word / speech models expect

def on_audio(indata, frames, time_info, status):
    # Called every 0.1 seconds with a chunk of mic audio.
    # indata is a numpy array of float samples between -1 and 1.
    peak = float(np.abs(indata).max())
    bar = "#" * int(peak * 50)
    print(f"\rpeak {peak:.3f} {bar:<50}", end="", flush=True)

# blocksize=1600 means 1600 samples per chunk = 0.1s at 16kHz.
# No device= argument: it uses the default input, which your
# ~/.asoundrc routes to the Windows mic through PulseAudio.
with sd.InputStream(samplerate=SAMPLE_RATE, channels=1,
                    dtype="float32", blocksize=1600, callback=on_audio):
    input("Listening... speak, then press Enter to stop\n")