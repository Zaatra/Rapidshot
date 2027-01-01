# Exact changed tiles

**Status: provisional. In RapidShot since 2.9.0; streams, waiting, callbacks and
single windows since 2.10.0.** The contract below is
what the code enforces today, and it is tested. It is marked provisional
because its measurements come from two machines: the Intel integrated GPU at
1920x1080 and 100 Hz behind the release gates, and an RTX 4060 laptop at
2560x1600 and 165 Hz in both MUX modes ([its report](change-detection/rtx-4060-2.9.0.md)).
No AMD, no native 4K, no HDR. The shape of the API may still change in response
to reports from other hardware.
Measured behaviour and the release gates are in
[the published benchmark report](change-detection/report.md); the case for the
feature, the crossover where it stops paying and the cost of running it are
summarised in the [README](../README.md#only-what-changed).

`BufferReleasedError` and `PoolExhaustedError` are importable from `rapidshot`
directly, as are `ChangedFrame`, `TiledFrame`, `ChangeSet` and
`ChangeAuditStats`.

## Capture contract

`camera.grab_with_changes(region=None, *, tight_rectangles=False) -> ChangedFrame | None` is an opt-in one-shot API for CPU BGRA8 SDR capture. The `region` argument follows `grab()`. A GPU output, an unsupported capture format, or an active stream raises `ValueError`. A released camera raises `RuntimeError`. Each camera keeps its own history.

| Outcome | Return value |
| --- | --- |
| No image delivered | `None`, with the same capture-error reporting as `grab()` |
| First image or a new source, generation, geometry, format, or region | All tiles, with reason `initial` or `reset` |
| Acquired image differs from history | Exact changed tiles, with reason `changed` |
| Acquired image is byte-identical to history | A `ChangedFrame` with empty tiles and reason `identical` |

`ChangedFrame.pixels` is a leased `numpy.ndarray` valid until the frame is released, including when the converter supplies an owned array internally. Use the frame as a context manager or call its idempotent `release()`. Accessing `pixels` through a released frame raises `BufferReleasedError`. Use `pixels.copy()` for an independently owned array. A caller may edit a live lease. RapidShot updates its private history before exposing the lease, so those edits cannot affect subsequent comparisons. Keep the frame handle alive for as long as any of its views are used.

`ChangedFrame.changes` is an immutable `ChangeSet`. Tiles are fixed at 128×128 pixels. `indices` contains ascending row-major tile IDs. `rectangles` contains the corresponding frame-local half-open `(left, top, right, bottom)` rectangles, clipped at the image edges. `size` is `(width, height)`. `reason` describes the outcome above. `present_time_qpc` contains DXGI `LastPresentTime` as Windows QPC ticks, or `None` when unavailable. `accumulated_frames` contains the DXGI count. `fallback_reason` identifies why candidate hints were bypassed, or is `None` when hints were used.

Fallback reasons are `baseline` for a new history, `rotation`, `frame_gap`, `accumulated_frames`, `move_rects`, `metadata_unavailable`, `empty_dirty_rects`, and `invalid_dirty_rects`.

All four BGRA bytes participate, so an alpha-only change counts. A source or coordinate change seeds a new baseline. Missed acquisitions, accumulated frames, moves, rotation, and missing or invalid dirty rectangles use an exact full comparison. Dirty rectangles narrow candidates when the preceding image and coordinate space are known. A comparison checks delivered pixels. A captured image can still contain regions from different desktop updates.

Calls to `grab_with_changes()` on the same camera are serialized with capture and history updates. The caller serializes camera lifecycle operations such as `start()`, `stop()`, and camera `release()` with one-shot capture. Histories remain private to their cameras. A returned lease can stay live across another call while the pool has capacity. The owner coordinates access to each lease and releases it before destroying the camera. Concurrent use of an array after its lease is released is outside the contract.

## Tile snapshots and crops

`camera.grab_tiles(region=None, *, tight_rectangles=False, audit_every=0)` returns a `TiledFrame` lease or `None`. It uses the same one-shot CPU BGRA8 SDR restrictions, region coordinates, and change reasons as `grab_with_changes()`. The two methods keep separate histories. Switching between them can retain two complete baselines and cause a full readback after a frame gap; [a tracker](#one-history-for-each-consumer) does not.

```python
frame = camera.grab_tiles(tight_rectangles=True, audit_every=120)
if frame is not None:
    with frame:
        for index, pixels in zip(frame.changes.indices, frame.tiles):
            process_tile(index, pixels)
        crop = frame.materialize((32, 48, 240, 160))
```

`frame.tiles` yields read-only BGRA views over pixels that never change, in `frame.changes.indices` order. Use them while the lease is held. Holding a reference to a tile view can keep its memory allocated after release: one tile, or the whole frame if most of the screen had changed. `materialize(rect=None)` assembles the whole snapshot or a nonempty, in-bounds, half-open rectangle in frame coordinates. It returns a writable, C-contiguous array owned by the caller. A held snapshot preserves its pixels across later captures, even if the camera is released. Release the frame explicitly or use a context manager. After release, `tiles` and `materialize()` raise `BufferReleasedError`. The change map remains readable. `pool_size_frames` limits the number of live tiled snapshots. An exhausted tile pool raises `PoolExhaustedError` before acquiring an update.

RapidShot stages only candidate tiles when the dirty hints can be used. It keeps a complete immutable CPU baseline and shares unchanged pages between snapshots. A reset, frame gap, move, rotation, missing metadata, or protected masking triggers a full readback of that acquisition. Dense or full-frame consumers also pay to materialize the pixels they request.

When most of the screen changes, `grab_tiles()` switches by itself to one whole-frame copy. It needs at least half of the tiles to be read, and at least half of the last such read to have really changed. A few sampled rows prove most tiles changed, and every undecided tile is still compared in full, so the change map stays exact. It returns to tile-by-tile work when the screen calms down. A busy spell can hold one more frame of memory, which is given back over the next calm frames.

## One history for each consumer

`camera.track_changes(region=None)` returns a `ChangeTracker` with `grab_tiles(*, tight_rectangles=False)`, `grab_with_changes(*, tight_rectangles=False)`, `region`, `close()` and `closed`. It is a context manager. Not in the released version yet.

- **What a map is relative to.** `ChangeSet.since` is the last image *this tracker* returned, by either method. What other trackers, `camera.grab()`, the camera's own two exact methods or a stream do in between does not change that. An image counts once it was returned; unlike on a stream there is nothing to finish.
- **`None` means there is no image this tracker has not returned yet.** An update that another tracker captured is returned without another capture.
- **Other calls on the camera still take updates.** Windows delivers each one once. An update that `camera.grab()` took is not offered to a tracker, which returns `None` until the screen changes again. The next map covers it.
- **The first image** is what the screen shows, with every tile listed. If another call already had the last image of a still screen, the capture of the display is restarted for it, once for each tracker.
- **`region`** is in screen coordinates and must lie inside the region the camera captures, or `ValueError` is raised. Tiles are counted from its corner, and a map is exact for the region alone. A new image in which the region is the same has an empty map. The whole captured region is read: to read less, pass `region` to `create()`.
- **Failures lose nothing.** With all leases or buffers in use, `PoolExhaustedError` is raised before the capture. If a call raises after it, the next map covers that image too. A failed read, a rebuild and protected content start every tracker over with all tiles.
- **Memory.** All trackers share one private image, freed with the last of them. One that is behind also keeps the image it compares with. `memory_stats()` counts both in `tile_bytes`.
- **Cost.** CPU and read-back after an update has arrived, medians of about 185 frames, Intel graphics, 1080p, one tracker reading and one idle:

| Screen | Call | Camera | Tracker |
| --- | --- | ---: | ---: |
| A 200×150 window changes | `grab_tiles()` | 0.70 ms | 0.82 ms |
| | `grab_with_changes()` | 1.98 ms | 1.58 ms |
| Most of it changes | `grab_tiles()` | 4.05 ms | 4.06 ms |
| | `grab_with_changes()` | 5.15 ms | 4.69 ms |

- `tight_rectangles=True` compares the changed tiles a second time. Audits (`audit_every`) are for `camera.grab_tiles()` only.
- The source restrictions are those of `grab_tiles()`. While a stream or `share()` runs, the methods raise as the camera's own do; use `add_reader()` there. Use one tracker from one thread at a time. Several trackers may be used from several threads.

`camera.grab_tiles()` and `camera.grab_with_changes()` keep their separate histories in 2.x. In 3.0 they will share one.

## A running stream

`camera.start(tiles=True)` captures tile snapshots continuously. `get_latest_tiles(*, tight_rectangles=False)` and `get_next_tiles(*, tight_rectangles=False)` return a `TiledFrame`, or `None` if none arrives within a second. `policy`, `max_age_ms`, `target_fps` and `region` work as for frames. The source restrictions are those of `grab_tiles()`, and `video_mode` is refused. The frame readers raise `RuntimeError` on a tile stream, and the tile readers on any other.

**What a map is relative to.** `ChangeSet.since` is the last frame the consumer *finished*. A frame is finished by a `with` block that ends without an exception, or by `TiledFrame.finish()`. `release()` returns the pixels and the lease and decides nothing. Frames that were replaced, dropped, expired or not finished are covered by the next map: it lists exactly the tiles whose pixels differ from the finished frame. `accumulated_frames` counts the screen updates between the two. `since` is `None`, and every tile is listed, for the first frame and after a rebuild.

**A frame that was not finished is offered again**, by `get_latest_tiles()` unless a newer one waits, and by `get_next_tiles()` before any later one. It expires under `max_age_ms` like a waiting frame, and an outage withdraws it. It is counted once in `frames_consumed`.

**One frame at a time.** Taking another frame gives up on an unfinished one, whose `finish()` then raises `RuntimeError`, because the later map was not relative to it. `pool_size_frames` limits the frames held at once (`PoolExhaustedError`), and the `drop_oldest` and `block` queues to one less, as for BGRA frames.

**HDR switched on during a stream** makes the tile readers raise `ValueError` while no frame can be delivered. The stream goes on, and starts again with every tile when HDR goes off.

**Several consumers.** `camera.add_reader(*, region=None, max_rate=None, policy="latest", max_age_ms=None, max_buffer_len=None)` returns a `TileReader` of the running stream, with the same `get_latest_tiles()`, `get_next_tiles()` and `stream_stats`, plus `close()` and `closed`. It is a context manager.

- Each reader has its own queue, unfinished frame, leases (`pool_size_frames` each), counters and `since`. Everything above holds for each one separately. The camera's own `get_latest_tiles()` is one more reader, with the policy given to `start()`.
- All readers get the same immutable snapshots. More readers cause no further acquisition or GPU copy.
- **`region`** is in screen coordinates and must lie inside the region captured. The frame is that region: `size`, `indices`, `rectangles` and `tight_rectangles` are what `grab_tiles(region=...)` gives, with tiles counted from its own corner. A map is exact for the region alone, so a change beside it is not reported even in a tile they share.
- **A reader with a region gets no frame without a change in it.** Changes elsewhere do not wake it or fill its queue (`frames_unchanged` in `stream_stats`), and one that was undone before it was read is not delivered. Readers without a region still get such a frame, with `reason="identical"`. While the rest of the screen moves, a still region counts as confirmed for `max_age_ms`.
- A tile of a region that lies across captured tiles is put together when `tiles` or `materialize()` is read. One that is a captured tile, or part of a whole image, is not copied. To avoid both the copying and most comparing, start the region at a multiple of 128 pixels from the corner of what is captured.
- A region that no longer fits the screen after a change of resolution makes the reader raise `ValueError`, and continues with every tile when it fits again.
- **`max_rate`** is a limit in frames a second. `"latest"` hands out the newest frame once the next one is allowed; the ordered policies let at most that many into the queue, so a `"block"` reader at a low rate does not hold capture back while there is room. Frames left out are counted in `frames_skipped`. The newest is kept until it is allowed, so the last change is not lost. An unfinished frame is offered again no faster than this.
- A frame older than `max_age_ms` that is still the newest is withheld, not discarded: it is handed out if capture later finds the screen unchanged.
- A new reader is first given the frame the screen still shows, with every tile listed, so it need not wait for a change.
- `"latest"` and `"drop_oldest"` readers never affect the others. A `"block"` reader holds capture back for all while its queue is full, until it reads, is closed, or is no longer referenced.
- An outage withdraws the waiting frames of `"latest"` readers at once, and those of the others when capture is rebuilt. `CaptureGap.frames_dropped` counts the camera's own reader.
- `start(tiles=True, max_memory_mb=...)` limits what all readers keep together, pixels they share counted once. To make room for the next image, images kept for reuse go first, then the oldest waiting frames of `"drop_oldest"` readers (counted in `consumer_drops`), but only if that frees memory, and for a `"block"` reader capture waits. Frames in use, and the one each reader's changes are relative to, cannot be taken back. A limit under `2 + readers * (2 + pool_size_frames)` images raises `ValueError`, from `start()` and `add_reader()`. Rarely, frames in use take more than that; `memory_stats()` shows it. Checking costs the capture thread 0.01 ms per poll, and 0.1 to 2 ms (4K, thirty frames of small changes) while close to the limit.
- `reader.memory_stats()` has `retained_bytes`, and `exclusive_bytes` for the part that closing the reader would free. `camera.memory_stats()` has the total and its parts, and works without a stream too.
- `stop()` and `release()` close every reader. Waiting calls return `None` at once. `add_reader()` without a running tile stream raises `RuntimeError`.
- One reader belongs to one thread at a time.

**Waiting for one change.** `camera.wait_for_change(region=None, *, after, timeout=None, tight_rectangles=False)` returns the first `TiledFrame` whose region differs from the frame `after`, with a map relative to it (`since` is its id), or `None` after `timeout` seconds or `stop()`.

- **`after` is required.** It is a frame that is not released yet, from this method or any reader of this camera's streams. The comparison is with that frame and not with the moment of the call, so a change made before the call is not missed. A frame of one region can be used to wait for another: it keeps the whole captured image until it is released.
- `after=None` returns what the screen shows now, with every tile listed. It waits for a poll of the screen that began after the call, so everything shown before the call is in it.
- Pixels decide. A change outside the region, one that was undone before capture looked, and an identical update do not end the wait.
- An interruption is not a change either. After a rebuild, or in a stream started later, every pixel of the region is compared with `after`. A screen of another size cannot be compared, and is returned with `reason="reset"`.
- It is not a reader: it takes no frames from the others and moves nobody's `since`. Its frames count against `pool_size_frames` together with those of the camera's own reader, `after` included.
- It raises `ValueError` if for a second, or at the timeout, the screen is HDR or no longer has the region, and `RapidShotError` when capture has failed for good.

**In an event loop.** `async for frame in reader`, or `reader.frames(tight_rectangles=True)`, gives the frames of a `TileReader` until it is closed or the stream stops: the newest each time with `"latest"`, and each one that waits with the other policies.

- No thread is used. The capture thread wakes the event loop, and nothing polls while the region is still. A cancelled task gives its lease back at once, and the `with` block around the loop closes the reader.
- Finish each frame, normally with a `with` block. One whose block was cancelled or raised is offered again.
- Frames are compared in the event loop, as `get_latest_tiles()` does it in its thread. Other tasks get a turn between two frames even if one is always waiting.
- It raises `ValueError` after a second in which the screen is HDR or no longer has the region, and `RapidShotError` when capture has failed for good.

**A callback.** `camera.on_change(callback, *, region=None, max_rate=None, policy="latest", max_age_ms=None, max_buffer_len=None, tight_rectangles=False)` returns a `ChangeSubscription` with `close()`, `closed`, `stream_stats` and `memory_stats()`.

- It is a reader with a thread of its own, so everything above about readers holds. Calls of one subscription never overlap.
- The first call, and the first after an interruption, has every tile and `since=None`. Every other map is relative to the frame of the last call that did not raise. Screen updates without a difference cause no call.
- A callback that raises is logged. It is not called again for the same frame, because that would most likely fail again and again on a still screen. Its changes are in the next map.
- `policy="block"` raises `ValueError`, because a slow callback would then hold up capture for everyone.
- `close(timeout=None)` waits for a call that is running, and returns whether it ended. No other call begins. From inside the callback it returns `False` at once. `stop()` ends subscriptions too, without waiting for running calls.

**A single window.** Everything here also works with `create(source=Window(...))`, and with a display through `backend="wgc"`.

- Every image is read and compared in full, and `fallback_reason` is `metadata_unavailable`. Windows 11 24H2 reports dirty regions for these too, but they are not complete: with a window being moved, 231 of 232 frames had changed pixels outside them, all in its title bar, and with a whole display 3 of 100 (build 26300). A map that trusted them would not be exact.
- A resize is an interruption: the next map has every tile and the reason `reset`. A window that is closed ends capture: loops and `wait_for_change()` raise `rapidshot.util.errors.RapidShotError`, and subscriptions close. A minimised window has no new images.
- `present_time_qpc` is when the image arrived from the compositor.

**A stream's first image.** Windows delivers each screen update once. If an earlier `grab()` or stream already had the last one and nothing changes, the stream opens a new duplication, once, to get the whole image. That took about 40 ms on an RTX 4060 laptop.

A stream keeps its own history, so `grab_tiles()` afterwards is still relative to the last frame `grab_tiles()` returned. Audits (`audit_every`) are for `grab_tiles()` only. On a busy screen every frame held is a whole image. Each reader holds what waits and the frame its changes are relative to, and readers at the same frame share it. The stream also keeps images for reuse, about as many as the readers can hold and at most eight.

## Tight rectangles

Both exact methods accept `tight_rectangles=True`. The resulting `ChangeSet.tight_rectangles` contains one frame-local bounding rectangle per changed tile, including alpha-only changes. It is `None` when disabled and `()` for an identical image when enabled. Initial and reset frames use the full clipped tile bounds. A tight rectangle encloses all byte changes within a tile and can contain unchanged pixels between them.

`audit_every=N` schedules a full pixel comparison on every Nth eligible guided tile capture. An audit that discovers a changed tile outside the hints reports the corrected pixels and change map and disables hint-guided copies for that capture generation. `camera.change_audit_stats()` reports cumulative audited frames, frames with omissions, and omitted tile counts. Audits sample the stream, so they can miss changes that appear and revert between samples. `audit_every=0` disables sampling.

## Choosing a capture path

| Consumer | Capture path |
| --- | --- |
| Sparse updates, with search or processing limited to small regions | `grab_tiles(tight_rectangles=True)`. Request only the crops needed by the task. |
| Full images with exact change metadata | `grab_with_changes()`. Enable tight bounds when the downstream stage can use them. |
| Both of the above, or several parts of a program that grab on demand | `camera.track_changes()`, one for each. |
| Full images with dense motion and no need for change metadata | `grab()`. |
| A screen that is sometimes still and sometimes fully in motion, such as a remote desktop | `grab_tiles()` without tight rectangles, which adapts by itself. For long stretches of video, `grab_frame()` with a GPU encoder avoids the CPU copy. |
| Find-any tasks or repeating tile-local work | Apply ranking or a byte-verified cache in the consumer. These are downstream strategies rather than capture options. |

Tight bounds spend extra CPU to find which pixels differ inside a tile. They can pay for themselves when a later search can exclude most of a frame. Materializing an entire tiled snapshot allocates and writes the whole output. Both costs depend on the workload and should be measured with the task that consumes the frames.

## Release criteria fixed before measurement

- **Correctness:** zero changed-map discrepancies against a full independent BGRA pixel scan. Exercise alpha, edge tiles, crop and source resets, frame gaps, lease mutation, and pool exhaustion. Record mixed desktop frames separately from detector errors.
- **Memory:** at Intel 1080p, exact capture adds at most **12 MiB steady private commit** and **20 MiB peak Windows-recorded commit** against matched plain RapidShot capture with the same lease policy. Both pass and fail are measured from paired trials. Count the bytes written to RapidShot history in the same column as an explicit previous-frame snapshot elsewhere.
- **Idle CPU:** use healthy, seeded capture workers with zero delivered frames in each timed window. In matched pairs against plain RapidShot, compare the relative increase in whole-process cycles per second. The gate passes when the upper end of the 95% confidence interval for the paired median is at most **5%**, fails when the lower end exceeds 5%, and stays inconclusive otherwise or with fewer than ten eligible pairs. The study targets 20 paired rounds and preserves windows with desktop activity separately. The earlier CPU-percentage comparison stays in the historical report. On this host, its 10-second samples moved in steps of about 0.155 percentage points.
- **Downstream benefit:** the same-pixel sparse fixture saves at least **50%** of search-plus-gate time including history upkeep, with identical detections. The controlled crossover must reach **30% changed tiles** for the sparse/local claim. A scrolling claim requires crossover at or above the measured Chrome scroll fraction of about 59%.

These criteria apply to Intel Graphics at 1920×1080 and 100 Hz on the HP 324pe. A failed or unmeasurable release criterion holds the performance claim pending.

On the RTX 4060 laptop at 2560×1600 the memory limits were carried over as one history frame plus the same allowance (+19.71 MiB steady, +27.71 MiB peak), not scaled with pixels; idle CPU and the downstream saving are ratios and apply unchanged. Results there: correctness, memory and idle CPU pass in discrete-only mode (the tight-ROI memory margin is thin); in hybrid mode exact passes idle CPU while tiled and tight stay inconclusive because of driver noise in the idle wait. [RTX 4060 report](change-detection/rtx-4060-2.9.0.md)

## Measured against those criteria

Every criterion above was written down before the runs that scored it. All four passed for 2.9.0. [Full report, protocols and strata](change-detection/report.md)

| Criterion | Outcome | Measured |
| --- | --- | --- |
| **Correctness** | Pass | One-hour public-API soak: **29,985 change maps** each checked against an independent comparison of consecutive delivered BGRA arrays, **1,033 retained-lease checks**, **zero missed tiles in 187 full audits**, two capture-resource generations rebuilt, zero process restarts. Fault injection covered forced pool exhaustion, access loss, a locked desktop, protected content, source and crop resets, rotation, DPI changes, frame gaps, alpha-only changes, edge tiles and mutation of a live lease. Offline, periodic full scans caught a deliberately injected omission and found **zero real omissions in 217 unique eligible trace pairs**. Mixed desktop frames are recorded separately from detector errors, as required: all 63 saved mismatches from a 100 updates/s rerun held an exact mix of two consecutive intended states, this occurred with DXcam too, and a full-frame search agreed with every saved detection |
| **Memory** | Pass | Steady private commit cost is one history frame, **7.91 MiB** at 1080p against a 12 MiB limit. History writes were **~0.7 MiB per sparse result** and 7.91 MiB when the whole frame changed, counted in the same column as an explicit previous-frame snapshot elsewhere. At 4K the history is **31.64 MiB**; no 4K gate was set, so no 4K memory claim is made |
| **Idle CPU** | Pass | Pooled, under the extension protocol's rule declared before the new data existed: `grab_with_changes()` **+1.15%** of process cycles/s (95% CI −0.82% to +2.84%, 38 pairs); `grab_tiles()` **−1.40%** (−3.03% to +1.13%, 39 pairs); `grab_tiles(tight_rectangles=True)` **−1.90%** (−3.97% to +2.06%, 18 pairs). Ceiling **+5%**, unchanged. Two paths first scored *inconclusive* on about 20 pairs each; more pairs were collected under the same frozen rule rather than moving the ceiling, and the original result is preserved in the report. Mechanism, counted rather than inferred: across **3,818 confirmed `AcquireNextFrame` timeouts** an instrumented probe observed **zero GPU copy calls, zero maps, zero processor calls, and zero history-update calls or bytes written** |
| **Downstream benefit** | Pass, with the scrolling claim dropped | On identical pixels at 8.1% changed tiles, the median paired saving in search-plus-gate time including history upkeep was **81.6% clustered and 57.7% scattered**, against a 50% threshold, with identical detections. The controlled crossover reached **30.4%** changed tiles for both layouts, meeting the 30% bar for the sparse/local claim. It did **not** reach the ~59% Chrome scroll fraction for scattered change — first loss at 40.0% — so **there is no scrolling claim**, and DXGI reported no usable move rectangles in 690 trace frames to build one from. With tight rectangles, six timed sparse pairs covered **15.9–43.4× fewer pixels** and cut detector-plus-search time by **95.4–96.4%** |

**Known limits that are not criteria failures.** A captured image can contain parts of two desktop updates and the change map reports that faithfully; it happens more on a 60 Hz panel (88 of 96 states correct against 96 of 96 at 100 Hz with the same 60 updates/s offered). Dense *scattered* change is slower than a full search past the crossover, by up to 18.3%. `tight_rectangles=True` costs capture-side CPU with no return when no search follows: 7.55 against 3.56 Mcycles per state in a capture-only run, which is why it is off by default. Private commit drifted **+8.48 MiB/hour** across the soak's five-minute blocks, ending 2.92 MiB above the first block and below the previous four, with the histories themselves fixed; the slope is not monotonic and the trace does not identify a source, so it is disclosed rather than explained. Fixture, library versions, denominator, and measured path accompany any reported number.
