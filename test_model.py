"""Quick test for the trained wake word model.

Usage:
    uv run python test_model.py                          # test with a positive sample from data/
    uv run python test_model.py path/to/audio.wav        # test with a specific file
    uv run python test_model.py --live                   # test with live microphone input
"""

import sys
import glob
import numpy as np
from pathlib import Path

MODEL_PATH = "trained_models/hey_tars_v1/model/hey_tars_v1.onnx"
THRESHOLD = 0.5


def test_clip(clip_path: str):
    from nanowakeword import NanoInterpreter

    interpreter = NanoInterpreter.load_model(MODEL_PATH)
    key = list(interpreter.models.keys())[0]

    scores = interpreter.predict_clip(clip_path, chunk_size=1280)
    peak = max(s.get(key, 0.0) for s in scores)
    detected = peak > THRESHOLD

    print(f"File:     {clip_path}")
    print(f"Model:    {key}")
    print(f"Peak:     {peak:.4f}")
    print(f"Thresh:   {THRESHOLD}")
    print(f"Detected: {'YES' if detected else 'no'}")
    return detected


def test_batch():
    """Test against positive and negative samples."""
    from nanowakeword import NanoInterpreter

    interpreter = NanoInterpreter.load_model(MODEL_PATH)
    key = list(interpreter.models.keys())[0]

    print(f"Model: {key}  |  Threshold: {THRESHOLD}\n")
    print(f"{'Category':<12} {'Files':<8} {'Detections':<12} {'Rate'}")
    print("-" * 50)

    for label, pattern in [
        ("positive", "data/positive/*.wav"),
        ("negative", "data/negative/*.wav"),
        ("neg_auto", "data/negative_auto/*.wav"),
        ("neg_phone", "data/negative_phoneme/*.wav"),
    ]:
        files = sorted(glob.glob(pattern))[:100]  # cap at 100 per category
        if not files:
            continue

        detections = 0
        for f in files:
            interpreter.reset()
            scores = interpreter.predict_clip(f, chunk_size=1280)
            peak = max(s.get(key, 0.0) for s in scores)
            if peak > THRESHOLD:
                detections += 1

        rate = detections / len(files) * 100
        print(f"{label:<12} {len(files):<8} {detections:<12} {rate:.1f}%")


def test_live():
    """Real-time microphone test."""
    import pyaudio
    import time
    from nanowakeword import NanoInterpreter

    interpreter = NanoInterpreter.load_model(MODEL_PATH)
    key = list(interpreter.models.keys())[0]
    cooldown = 1.5
    last_det = 0

    pa = pyaudio.PyAudio()
    stream = pa.open(
        format=pyaudio.paInt16, channels=1, rate=16000,
        input=True, frames_per_buffer=1280,
    )

    print(f"Listening for '{key}' (threshold={THRESHOLD})... Press Ctrl+C to stop.\n")
    try:
        while True:
            chunk = np.frombuffer(
                stream.read(1280, exception_on_overflow=False), dtype=np.int16
            )
            score = interpreter.predict(chunk).get(key, 0.0)
            now = time.time()

            bar = "█" * int(score * 40)
            sys.stdout.write(f"\r  score: {score:.3f} {bar:<40}")
            sys.stdout.flush()

            if score > THRESHOLD and (now - last_det > cooldown):
                print(f"\n  >>> DETECTED '{key}'! (score={score:.3f})")
                last_det = now
                interpreter.reset()
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        stream.stop_stream()
        stream.close()
        pa.terminate()


if __name__ == "__main__":
    if "--live" in sys.argv:
        test_live()
    elif len(sys.argv) > 1 and not sys.argv[1].startswith("-"):
        test_clip(sys.argv[1])
    else:
        test_batch()
