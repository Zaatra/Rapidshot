"""What `Encoder`'s preset and buffer length do on a link of a given speed.

::

    python benchmarks/encoder_settings.py --mbit 3 --set buffer=0.5 --set preset=balanced

Offline: pictures drawn here go through the real converter and encoder and a real
decoder; only the link is simulated. A packet leaves when those before it have, so
"behind" is how much later than the picture its packet has arrived. Bytes and quality do not
depend on how busy the PC is, so several runs may go on at once. Encoding times do.

- scroll: a page of small text moves 12 rows a frame for 3 s.
- video: a 640x360 window changes in every frame for 3 s, on a page that stands still.
- drop: 2 s of scrolling, then the bitrate and the link fall to a quarter, for 3 s more.
- cut: another page at once, then the same picture eight times more.

Needs PyAV, NumPy and Pillow.
"""

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]
from encode_latency import _page  # noqa: E402

import rapidshot  # noqa: E402
from rapidshot import native  # noqa: E402
from rapidshot.frame import Frame, _qpc_freq  # noqa: E402
from rapidshot.frame_bus import _texture_at  # noqa: E402

FPS = 60
SCENES = ("scroll", "video", "drop", "cut")


class Screen:
    def __init__(self, width, height):
        self.size = width, height
        path, _, tall, *_ = _page(width, height, 0)
        self.page = np.fromfile(path, np.uint8).reshape(int(tall), width, 4)
        self.texture = native.require().TestTexture(
            width, height, self.page[:height].tobytes(), shared=True, keyed_mutex=False, unkeyed=True)
        self.converter = None

    def picture(self, scene, n):
        width, height = self.size
        top = (n * 12) % (len(self.page) - height) if scene in ("scroll", "drop") else 0
        if scene == "cut" and n:
            top = height
        picture = self.page[top:top + height]
        if scene == "video":
            picture = picture.copy()
            y, x = np.mgrid[:360, :640]
            value = ((x + n * 5) // 8 * 37 + (y + n * 3) // 8 * 91).astype(np.uint8)
            picture[600:960, 1200:1840, :3] = np.stack([value, value * 3, 255 - value], -1)
        return picture

    def frame(self, scene, n):
        self.texture.update(self.picture(scene, n).tobytes())
        return Frame(texture=_texture_at(self.texture.pointer), on_release=lambda: None,
                     region=(0, 0, *self.size), present_time_qpc=int(n / FPS * _qpc_freq()),
                     sequence=n, source_id=1)

    def luma(self, scene, n):
        with self.frame(scene, n) as frame:
            if self.converter is None:
                self.converter = rapidshot.GpuConverter(frame, self.size, pixel_format="nv12")
            return self.converter.process(frame).numpy()[:self.size[1]].astype(float)


def db(a, b):
    return 10 * np.log10(255 ** 2 / max(np.square(a - b).mean(), 1e-9))


def run(screen, scene, codec, bitrate, options):
    import av

    decoder = av.CodecContext.create("libdav1d" if codec == "av1" else codec, "r")
    decoder.thread_count = 1        # with more, dav1d gives each picture some frames late
    count = {"drop": 300, "cut": 10}.get(scene, 180)
    link, free, behind, sizes, quality, spent, keyframes = bitrate, 0.0, [], [], [], [], 0
    with rapidshot.Encoder(codec, bitrate=bitrate, fps=FPS, keyframe_interval=None, **options) as encoder:
        for n in range(count):
            if scene == "drop" and n == 120:
                link = encoder.bitrate = bitrate // 4
            # Of a cut, only the change counts, not the page before it.
            with screen.frame(scene, n) as frame:
                start = time.perf_counter()
                packet = encoder.encode(frame)
                spent.append(time.perf_counter() - start)
            keyframes += packet.keyframe
            now = n / FPS
            if scene == "cut" and n == 1:
                free = now
            free = max(free, now) + len(packet.data) * 8 / link
            behind.append((free - now) * 1000)
            sizes.append(len(packet.data))
            for decoded in decoder.decode(av.Packet(packet.data)):
                if scene == "cut" or n % 10 == 9:
                    got = decoded.to_ndarray(format="nv12")[:screen.size[1]].astype(float)
                    right = screen.luma(scene, n)
                    if scene == "video":
                        got, right = got[600:960, 1200:1840], right[600:960, 1200:1840]
                    quality.append((n, db(got, right)))
        chosen = encoder.chosen
    out = {"scene": scene, "encode_ms": statistics.median(spent[5:]) * 1000 if count > 10 else None,
           "keyframes": keyframes, "settings": chosen.settings, "sizes": sizes, "behind": behind,
           "quality": quality}
    if scene == "cut":
        out.update(first_ms=behind[1], first_db=quality[1][1], last_ms=behind[-1] + 8000 / FPS,
                   last_db=quality[-1][1])
    else:
        after = 120 if scene == "drop" else 30        # not the keyframe it begins with
        late = [n for n in range(after, count) if behind[n] > 100]
        out.update(mbit=sum(sizes[after:]) * 8 * FPS / (count - after) / 1e6,
                   behind_ms=statistics.median(behind[after:]), behind_worst_ms=max(behind[after:]),
                   behind_end_ms=behind[-1], late_s=len(late) / FPS,
                   db=statistics.mean(q for n, q in quality if n >= after))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--codec", default="h264")
    parser.add_argument("--mbit", type=float, default=3)
    parser.add_argument("--size", default="1920x1080")
    parser.add_argument("--scenes", default=",".join(SCENES))
    parser.add_argument("--set", action="append", default=[], metavar="NAME=VALUE",
                        help="an option of Encoder; without any, its defaults")
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    options = dict(pair.split("=", 1) for pair in args.set)
    options = {k: v if k == "preset" else int(v) if v.isdigit() else float(v) for k, v in options.items()}
    screen = Screen(*map(int, args.size.split("x")))
    results = []
    for scene in args.scenes.split(","):
        row = run(screen, scene, args.codec, int(args.mbit * 1e6), options)
        results.append({"mbit_asked": args.mbit, "options": options, **row})
        shown = {k: round(v, 1) for k, v in row.items() if isinstance(v, (int, float))}
        print(args.mbit, options, scene, shown, flush=True)
    if args.json:
        args.json.write_text(json.dumps(results))


if __name__ == "__main__":
    main()
