"""Record the screen to an MP4 file, encoded on the GPU that captured it.

    pip install av
    python examples/record_screen.py screen.mp4 10

`rapidshot.Encoder` makes the video and PyAV only writes the file around it, without
encoding anything itself. Frames keep the time they were on the screen, so a still
screen costs nothing.
"""
import io
import sys
import time
from fractions import Fraction

import av

import rapidshot

CLOCK = Fraction(1, 90_000)     # what the file counts time in


def main(path="screen.mp4", seconds=10.0):
    camera = rapidshot.create()
    try:
        # At a fixed size, a change of resolution stays inside one stream.
        size = (camera.width & ~1, camera.height & ~1)
        with av.open(path, "w") as file, rapidshot.Encoder("h264", size=size, bitrate=12_000_000) as encoder:
            stream, start, last = None, 0.0, -1
            end = time.monotonic() + seconds
            while time.monotonic() < end:
                frame = camera.grab_frame()
                if frame is None:
                    continue
                encoded = encoder.encode(frame, release=True)
                if stream is None:
                    # The first packet describes the video: all a decoder needs is in front.
                    with av.open(io.BytesIO(encoded.data), format=encoder.codec) as raw:
                        stream = file.add_stream_from_template(raw.streams.video[0])
                    stream.time_base = CLOCK
                    start = encoded.timestamp
                packet = av.Packet(encoded.data)
                packet.stream, packet.time_base = stream, CLOCK
                last = max(last + 1, round((encoded.timestamp - start) / CLOCK))
                packet.pts = packet.dts = last
                packet.is_keyframe = encoded.keyframe
                file.mux(packet)
        print(f"{path}: {encoder.packets} frames of {size[0]}x{size[1]}")
    finally:
        camera.release()


if __name__ == "__main__":
    main(*sys.argv[1:2], *map(float, sys.argv[2:3]))
