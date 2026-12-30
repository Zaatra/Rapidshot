"""One capture on the GPU for two consumers that do not wait for each other.

    python examples/share_one_capture.py [seconds]

A "detector" takes a 640x640 tensor of the newest frame as fast as it can. An
"archive" takes a small picture twice a second, and is slow about it. Put a model
and a file in their places: neither can hold up the other, or the capture.

Each consumer has a thread of its own, which is also where its errors show up.

Requires: the RapidShot native extension (`rapidshot-native >= 0.8.0`).
"""
import sys
import threading
import time
from pathlib import Path

# Running `python examples/share_one_capture.py` puts *examples/* on the path,
# not the repo root.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import rapidshot  # noqa: E402


def detector(tensors, stop):
    for tensor in tensors:          # each is valid until the next one
        # boxes = tensor.to_screen(model(tensor.to_torch()))
        if stop.is_set():
            break


def archive(pictures, stop):
    for tensor in pictures:
        image = tensor.numpy()[0, ..., :3]      # BGR, on the CPU now
        time.sleep(0.3)                         # compress it, write it, send it
        print(f"  archived {image.shape[1]}x{image.shape[0]}, average colour {image.mean(axis=(0, 1)).round()}")
        if stop.is_set():
            break


def main(seconds=5.0):
    camera = rapidshot.create()
    stop = threading.Event()
    try:
        with camera.share() as bus:
            tensors = bus.tensors((640, 640), dtype="float16", fit="letterbox")
            pictures = bus.tensors((320, 180), dtype="uint8", layout="nhwc", max_rate=2)
            threads = [threading.Thread(target=detector, args=(tensors, stop)),
                       threading.Thread(target=archive, args=(pictures, stop))]
            for thread in threads:
                thread.start()
            time.sleep(seconds)
            stop.set()
        # Closing the bus ended both loops, also one that was waiting for a frame.
        for thread in threads:
            thread.join()
    finally:
        camera.release()
    for name, reader in (("detector", tensors), ("archive", pictures)):
        print(f"{name}: {reader.stats['frames_consumed']} frames, and {reader.stats['frames_skipped']} skipped")
    return tensors.stats, pictures.stats


if __name__ == "__main__":
    if rapidshot.SharedFrameBus is None:
        sys.exit("this example needs the native extension:  pip install rapidshot[native]")
    main(float(sys.argv[1]) if len(sys.argv) > 1 else 5.0)
