"""A detector, a text reader and a video recorder, all from one capture on the GPU.

    python examples/detect_read_record.py [seconds] [--model yolo11n.onnx]
                                          [--text LEFT TOP RIGHT BOTTOM] [--video screen.h264]

- **detect** runs a YOLO model, as Ultralytics exports it, on the whole screen:
  `pip install "rapidshot-ort[windowsml]"` and give it `--model`.
- **read** runs OCR on one part of it: `pip install pytesseract`, and Tesseract.
- **record** encodes everything as H.264, on an Intel or NVIDIA GPU.

What is not installed is left out, and the rest runs: without a model, `detect` only
says when it would have run one. Each consumer goes at its own speed on its own thread.
None waits for another, and none of them copies the screen to the CPU.

`detect_changes=True` is why the first two are idle while nothing changes: the GPU
compares each tensor with the one before, and `tensor.changed` is its answer.

Requires: the RapidShot native extension (`rapidshot-native >= 0.9.0`).
"""
import argparse
import sys
import threading
import time
from pathlib import Path

# Running `python examples/detect_read_record.py` puts *examples/* on the path,
# not the repo root.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402

import rapidshot  # noqa: E402

CONFIDENT = 0.5


def best_boxes(output, tensor):
    """(class, score, box on the screen) of what a YOLO model is sure of, best first."""
    found = output[0].T                     # a row each: x, y, w, h, then a score for every class
    scores, classes = found[:, 4:].max(1), found[:, 4:].argmax(1)
    results = []
    for index in np.argsort(-scores):
        if scores[index] < CONFIDENT:
            break
        x, y, w, h = found[index, :4]
        if all(kind != classes[index] or abs(x - x2) > w / 2 or abs(y - y2) > h / 2
               for kind, _, (x2, y2, _, _) in results):         # not the same thing again
            results.append((classes[index], scores[index], (x, y, w, h)))
    return [(int(kind), float(score), tensor.to_screen([[x - w / 2, y - h / 2, x + w / 2, y + h / 2]])[0])
            for kind, score, (x, y, w, h) in results]


def detect(frames, model, say):
    """Run the model on every picture that differs from the last one."""
    converter = session = None
    for frame in frames:
        with frame:
            if converter is None:
                converter = rapidshot.GpuConverter(frame, (640, 640), dtype="float32", fit="letterbox",
                                                   detect_changes=True)
                if model:
                    import rapidshot_ort
                    session = rapidshot_ort.Session(model, converter)
            tensor = converter.process(frame)
        if not tensor.changed:
            continue
        if session is None:
            say("detect", "a new picture")
            continue
        output = next(iter(session.run(tensor).values()))
        say("detect", [f"class {kind} ({score:.0%}) at {[round(float(edge)) for edge in box]}"
                       for kind, score, box in best_boxes(output, tensor)])


def find_ocr():
    """A function from an RGB image to its text, or None."""
    try:
        import pytesseract
        pytesseract.get_tesseract_version()
    except Exception:       # not installed, or its program is not
        return None
    return lambda image: pytesseract.image_to_string(image, config="--psm 6").strip()


def read(tensors, recognise, say):
    """Read the text again when its part of the screen changed."""
    for tensor in tensors:
        if tensor.changed:
            image = tensor.numpy()[0, ..., 2::-1]       # the one small copy to the CPU
            say("read", recognise(image) if recognise else "the text area changed")


def record(video, path, say):
    with open(path, "wb") as file:
        for packet in video:
            file.write(packet.data)
            say("record", f"{len(packet.data)} bytes")


def main(seconds=10.0, model=None, text=None, video="screen.h264", quiet=False):
    """Returns how often each of the three had something to do, and what ended it early."""
    counts, problems = {"detect": 0, "read": 0, "record": 0}, {}

    def say(name, what):
        counts[name] += 1
        if not quiet and name != "record":
            print(f"{name}: {what}")

    def run(name, job, *args):
        try:
            job(*args)
        except Exception as error:      # of this consumer alone: the others go on
            problems[name] = error

    camera = rapidshot.create()
    try:
        left, top, right, bottom = text or (0, 0, min(640, camera.width), min(120, camera.height))
        with camera.share() as bus:
            fields = bus.tensors((right - left, bottom - top), crop=(left, top, right, bottom), dtype="uint8",
                                 layout="nhwc", max_rate=5, detect_changes=True)
            size = (camera.width & ~1, camera.height & ~1)      # an encoder wants even numbers
            jobs = [("detect", detect, bus.frames(), model, say), ("read", read, fields, find_ocr(), say),
                    ("record", record, bus.encode("h264", size=size, max_rate=60), video, say)]
            threads = [threading.Thread(target=run, args=job) for job in jobs]
            for thread in threads:
                thread.start()
            time.sleep(seconds)
        # Closing the bus ended all three loops.
        for thread in threads:
            thread.join()
    finally:
        camera.release()
    for name, count in counts.items():
        print(f"{name}: {count} times" + (f", then: {problems[name]}" if name in problems else ""))
    return counts, problems


if __name__ == "__main__":
    if rapidshot.SharedFrameBus is None:
        sys.exit("this example needs the native extension:  pip install rapidshot[native]")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("seconds", nargs="?", type=float, default=10.0)
    parser.add_argument("--model", help="an ONNX file of a YOLO model with a 640x640 input")
    parser.add_argument("--text", nargs=4, type=int, metavar=("LEFT", "TOP", "RIGHT", "BOTTOM"))
    parser.add_argument("--video", default="screen.h264", help="any player that uses FFmpeg opens it")
    options = parser.parse_args()
    main(options.seconds, options.model, options.text, options.video)
