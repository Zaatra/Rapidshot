"""Read text from the screen again only when it changed, and only where.

OCR is slow, and most of the time the screen shows what it showed before. This
names the fields to read and leaves the rest to `on_change()`: it does nothing
while they stay the same, and re-reads just the ones whose pixels differ.

    pip install rapidshot pytesseract        # and the Tesseract program
    python examples/read_changed_text.py 100 200 400 240

Any OCR engine will do: `recognise` is a function from a BGRA image to text.
"""
import argparse
import sys
import time
from pathlib import Path

# Running it as `python examples/read_changed_text.py` puts *examples/* on the path, not the
# repo root, so on a source checkout the import below needs this.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import rapidshot  # noqa: E402


def overlaps(a, b):
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def read_fields(camera, fields, recognise, on_text, *, max_rate=5):
    """Call ``on_text(name, text)`` now, and whenever a field looks different.

    ``fields`` maps names to (left, top, right, bottom) on the screen. The
    camera runs with ``start(tiles=True)``. Close what this returns to end it.
    """
    # One subscription for the area around them all, so that a change to two
    # fields at once is one call.
    left, top = min(box[0] for box in fields.values()), min(box[1] for box in fields.values())
    area = left, top, max(box[2] for box in fields.values()), max(box[3] for box in fields.values())
    inside = {name: (box[0] - left, box[1] - top, box[2] - left, box[3] - top)
              for name, box in fields.items()}

    def changed(frame):
        # The bounds of the pixels that differ. Whole tiles would include
        # changes next to a field.
        for name, box in inside.items():
            if any(overlaps(box, rect) for rect in frame.changes.tight_rectangles):
                on_text(name, recognise(frame.materialize(box)))

    # If recognise() or on_text() raises, that is logged, and the next call
    # includes these changes again.
    return camera.on_change(changed, region=area, max_rate=max_rate, tight_rectangles=True)


def tesseract(image):
    import pytesseract
    return pytesseract.image_to_string(image[:, :, 2::-1], config="--psm 6").strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("box", type=int, nargs=4, metavar=("LEFT", "TOP", "RIGHT", "BOTTOM"))
    box = tuple(parser.parse_args().box)
    camera = rapidshot.create(output_color="BGRA")
    try:
        camera.start(tiles=True)
        reading = read_fields(camera, {"text": box}, tesseract, lambda name, text: print(repr(text)))
        while not reading.closed:
            time.sleep(0.5)
    except KeyboardInterrupt:
        pass
    finally:
        camera.release()


if __name__ == "__main__":
    main()
