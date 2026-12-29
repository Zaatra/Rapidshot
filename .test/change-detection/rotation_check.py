"""Exact changed tiles at 90/180/270 degrees on the benchmark display.

Each rotation is applied dynamically (not saved to the registry), journaled
first, and restored in a finally block; `idea_live.py --restore JOURNAL`
restores it after a crash. Per rotation:

- `exact_live_check.py` verifies `grab_with_changes()` against the full pixel
  oracle and the scene stamps (its tiled oracle reads the unrotated texture, so
  it is not used here);
- `--tiled-check` verifies `grab_tiles()` pages, materialized, against the
  harness's own rendered scene, pixel for pixel, in desktop orientation.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
DM_DISPLAYORIENTATION, DM_PELSWIDTH, DM_PELSHEIGHT = 0x80, 0x80000, 0x100000


def tiled_check(out):
    from downstream_benchmark import dpi_aware
    from downstream_scene import STAMP_ORIGIN, ScenePlayer, _read_stamp, render, scenes
    from monitor_target import select_monitor, target_size

    dpi_aware()
    import rapidshot

    target = select_monitor()
    size = target_size(target)
    steps = scenes(*size, visible_steps=6, passive_steps=1)["sparse"]
    rows = []
    with ScenePlayer(tuple(target["bounds"])) as player:
        camera = rapidshot.create(device_idx=target["device_index"], output_idx=target["output_index"],
                                  backend="dxgi", output_color="BGRA", timeout_ms=5)
        try:
            for index, step in enumerate(steps):
                player.present(step, restart=index == 0)
                expected = render(step, *size)[:, :, :3]
                deadline = time.perf_counter() + 1.0
                row = {"stamp": step.stamp, "matched_stamp": False}
                while time.perf_counter() < deadline:
                    frame = camera.grab_tiles()
                    if frame is None:
                        continue
                    with frame:
                        pixels = frame.materialize()
                        stamp = _read_stamp(pixels, STAMP_ORIGIN)
                        if stamp != step.stamp:
                            continue
                        wrong = int(np.any(pixels[:, :, :3] != expected, axis=2).sum())
                        row.update(matched_stamp=True, shape=list(pixels.shape), wrong_pixels=wrong,
                                   reason=frame.changes.reason, fallback=frame.changes.fallback_reason,
                                   changed_tiles=len(frame.changes.indices))
                        break
                rows.append(row)
            rotation = camera.rotation_angle
        finally:
            camera.release()
    result = {"target": target, "camera_rotation": rotation, "steps": rows,
              "pass": all(r["matched_stamp"] and r["wrong_pixels"] == 0 for r in rows)}
    Path(out).write_text(json.dumps(result, indent=2), encoding="utf8")
    print(json.dumps({"pass": result["pass"], "rotation": rotation,
                      "wrong_pixels": [r.get("wrong_pixels") for r in rows]}), flush=True)
    return 0 if result["pass"] else 1


def rotate(output_dir, angles):
    from idea_live import current_mode, display_api, save
    from monitor_target import select_monitor

    output_dir.mkdir(parents=True, exist_ok=True)
    journal = output_dir / "display-journal.json"
    target = select_monitor()
    api = display_api()
    original = current_mode(api, target["output"])
    save(journal, {"output": target["output"], "monitor": target["monitor"], "bounds": target["bounds"],
                   "mode": bytes(original).hex()})
    env = dict(os.environ, RAPIDSHOT_BENCH_ALLOW_ROTATION="1")
    summary = {}
    try:
        for angle in angles:
            orientation = angle // 90
            request = type(original).from_buffer_copy(bytes(original))
            request.rotation = orientation
            if orientation % 2:
                request.width, request.height = original.height, original.width
            request.fields |= DM_DISPLAYORIENTATION | DM_PELSWIDTH | DM_PELSHEIGHT
            status = api.ChangeDisplaySettingsExW(target["output"], request, None, 2, None)  # CDS_TEST
            if status == 0:
                status = api.ChangeDisplaySettingsExW(target["output"], request, None, 0, None)
            if status != 0:
                summary[angle] = {"error": f"ChangeDisplaySettingsEx returned {status}"}
                continue
            time.sleep(3)
            runs = {}
            for name, command in (
                ("exact", [sys.executable, "-X", "utf8", str(HERE / "exact_live_check.py"), "--steps", "6",
                           "--out", str(output_dir / f"exact-{angle}.json")]),
                ("tiled", [sys.executable, "-X", "utf8", str(HERE / "rotation_check.py"), "--tiled-check",
                           str(output_dir / f"tiled-{angle}.json")]),
            ):
                done = subprocess.run(command, env=env, capture_output=True, text=True, encoding="utf8",
                                      errors="replace", timeout=300)
                (output_dir / f"{name}-{angle}.log").write_text(done.stdout + done.stderr, encoding="utf8")
                runs[name] = {"exit": done.returncode, "tail": (done.stdout + done.stderr).strip()[-300:]}
            summary[angle] = runs
            print(angle, json.dumps(runs)[:600], flush=True)
    finally:
        # restore_display() refuses when bounds changed, which rotation always does; restore by mode.
        back = type(original).from_buffer_copy(bytes(original))
        back.fields |= DM_DISPLAYORIENTATION | DM_PELSWIDTH | DM_PELSHEIGHT
        status = api.ChangeDisplaySettingsExW(target["output"], back, None, 0, None)
        now = current_mode(api, target["output"])
        if status != 0 or (now.width, now.height, now.rotation) != (original.width, original.height, original.rotation):
            raise RuntimeError(f"Display not restored (status {status}); journal kept at {journal}")
        journal.unlink()
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf8")
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--angles", type=int, nargs="+", default=[90, 180, 270])
    parser.add_argument("--tiled-check", type=Path)
    args = parser.parse_args()
    if args.tiled_check:
        raise SystemExit(tiled_check(args.tiled_check))
    raise SystemExit(rotate(args.output, args.angles))
