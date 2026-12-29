"""Wait until something appears on the screen, such as a dialog.

`sleep(2)` is too long most of the time and too short once in a while. This
looks at the screen as it is, and then again each time it changes, so it
returns soon after the dialog is there. On a 2560x1600 display that was 56 ms
after the program began to open it.

    python examples/wait_until_it_appears.py ok_button.npy

The picture is a BGRA array, cut from an earlier screenshot:

    camera.grab(region=(810, 560, 890, 590))   ->   np.save("ok_button.npy", ...)
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

# Running it as `python examples/wait_until_it_appears.py` puts *examples/* on the path, not the
# repo root, so on a source checkout the import below needs this.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import rapidshot  # noqa: E402


def find(image, picture):
    """(left, top) of the first exact copy of a picture in an image, or None."""
    height, width = picture.shape[:2]
    rows, columns = image.shape[0] - height + 1, image.shape[1] - width + 1
    if rows <= 0 or columns <= 0:
        return None
    # Each pixel as one number. Alpha means nothing on a screen.
    image = np.ascontiguousarray(image).view(np.uint32)[:, :, 0] & 0xFFFFFF
    picture = np.ascontiguousarray(picture).view(np.uint32)[:, :, 0] & 0xFFFFFF
    # Look for its rarest colour first, or a plain background matches everywhere.
    colours, first, counts = np.unique(picture, return_index=True, return_counts=True)
    y, x = divmod(int(first[counts.argmin()]), width)
    for top, left in zip(*np.nonzero(image[y:y + rows, x:x + columns] == picture[y, x])):
        if np.array_equal(image[top:top + height, left:left + width], picture):
            return int(left), int(top)
    return None


def wait_until(camera, is_there, *, region=None, timeout=10.0):
    """What ``is_there(image)`` returns once it is not None, or None after ``timeout``.

    The camera runs with ``start(tiles=True)``. The first image is what the
    screen shows now, so something that is there already is found at once, and
    nothing that appears in between is missed.
    """
    deadline = time.monotonic() + timeout
    with camera.add_reader(region=region) as reader:
        frame = reader.get_latest_tiles()
    while frame is not None:
        with frame:
            found = is_there(frame.materialize())
            if found is not None:
                return found
            frame = camera.wait_for_change(region, after=frame, timeout=max(0.0, deadline - time.monotonic()))
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("picture", help="a .npy file with the BGRA pixels to wait for")
    parser.add_argument("--timeout", type=float, default=10.0)
    options = parser.parse_args()
    picture = np.load(options.picture)
    camera = rapidshot.create(output_color="BGRA")
    try:
        camera.start(tiles=True)
        found = wait_until(camera, lambda image: find(image, picture), timeout=options.timeout)
        print("It did not appear." if found is None else f"It is at {found}.")
    finally:
        camera.release()


if __name__ == "__main__":
    main()
