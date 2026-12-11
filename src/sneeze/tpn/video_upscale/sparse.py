# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Trent Nelson
"""Propagate Turbo detail from periodic and scene-cut frames."""

import argparse
import os
import re
import subprocess
import tempfile
import time
from contextlib import contextmanager
from fractions import Fraction
from pathlib import Path

if __package__:
    from .encoder_geometry import encoder_error
    from .sparse_propagate import FFMPEG, TAGS, propagate
    from .worker_canvas import ModelCanvas, target_dimensions
else:
    from encoder_geometry import encoder_error
    from sparse_propagate import FFMPEG, TAGS, propagate
    from worker_canvas import ModelCanvas, target_dimensions


STRIDE = 8
SCENE_CUT = 0.26


def anchor_dimensions(width, height):
    scale = min(
        Fraction(1),
        Fraction(2560, max(width, height)),
        Fraction(1440, min(width, height)),
    )
    return tuple(
        max(2, 2 * round(axis * scale / 2)) for axis in (width, height)
    )


def select_anchors(source, scratch, rate, count):
    compact = scratch / "anchors.mp4"
    # Replace the input clock with exact frame indices before scoring cuts.
    # Keep those indices in the metadata log while compressing anchor PTS.
    filters = (
        f"settb={rate.denominator}/{rate.numerator},setpts=N,"
        f"select='not(mod(n,{STRIDE}))+gte(scene,{SCENE_CUT})',"
        "metadata=print:key=lavfi.scene_score:file=anchors.txt,setpts=N"
    )
    subprocess.run(
        FFMPEG
        + [
            "-i",
            source,
            "-map",
            "0:v:0",
            "-an",
            "-vf",
            filters,
            "-r",
            str(rate),
            "-fps_mode",
            "cfr",
            "-c:v",
            "libx264",
            "-threads",
            "6",
            "-preset",
            "ultrafast",
            "-qp",
            "0",
            "-g",
            "1",
            "-pix_fmt",
            "yuv420p",
            *TAGS,
            "-n",
            compact,
        ],
        cwd=scratch,
        check=True,
    )
    pairs = re.findall(
        r"frame:\d+\s+pts:(\d+)[^\n]*\nlavfi.scene_score=([0-9.]+)",
        (scratch / "anchors.txt").read_text(),
    )
    ids = [int(i) for i, _ in pairs]
    if not ids or ids != sorted(set(ids)) or ids[0] != 0 or ids[-1] >= count:
        raise ValueError("Invalid Turbo anchor timeline")
    cuts = [
        k
        for k, (_, score) in enumerate(pairs)
        if k and float(score) >= SCENE_CUT
    ]
    segments = []
    for start, stop in zip([0, *cuts], [*cuts, len(ids)], strict=True):
        clip = compact
        if cuts:
            # Each anchor is independently seekable. Reset Turbo's temporal
            # history by invoking the resident model once for each shot.
            clip = scratch / f"shot-{start}.mp4"
            subprocess.run(
                FFMPEG
                + [
                    "-ss",
                    f"{float(start / rate):.9f}",
                    "-i",
                    compact,
                    "-map",
                    "0:v:0",
                    "-frames:v",
                    str(stop - start),
                    "-c:v",
                    "copy",
                    "-n",
                    clip,
                ],
                check=True,
            )
        segments.append((ids[start], clip, stop - start))
    return ids, segments


@contextmanager
def anchor_environment(encoder):
    # The working video has already been normalized and trimmed. The compact
    # H.264 anchor files start at zero regardless of the original seek.
    source_keys = [k for k in os.environ if k.startswith("JOB_INPUT_")]
    keys = [
        *source_keys,
        "JOB_FIRST_FRAME",
        "JOB_FIRST_PTS",
        "JOB_TIME_BASE",
        "JOB_FFMPEG_INPUT",
        "VSR_LIVE",
        "VSR_QP",
        "VSR_CODEC",
        "VSR_PRESET",
    ]
    saved = {k: os.environ.pop(k) for k in keys if k in os.environ}
    try:
        qp = int(saved.get("VSR_QP", "20"))
        # HEVC and AV1 quantizers are not interchangeable. Keep AV1 and
        # lossless deliveries free of any intermediate HEVC compression.
        lossless = (
            encoder == "cpu" or saved.get("VSR_CODEC") != "hevc" or qp == 0
        )
        os.environ.update(
            VSR_CODEC="lossless" if lossless else "hevc",
            VSR_QP="0" if lossless else str(min(qp, 20)),
            VSR_PRESET="p6",
        )
        yield
    finally:
        for key in keys:
            os.environ.pop(key, None)
        os.environ.update(saved)


def render(source, destination):
    import turbo

    width, height = (
        int(os.environ["JOB_WIDTH"]),
        int(os.environ["JOB_HEIGHT"]),
    )
    target = target_dimensions(width, height)
    anchor = anchor_dimensions(*target)
    rate = Fraction(os.environ["JOB_RATE"])
    count = int(os.environ["JOB_COUNT"])
    encoder = os.environ["VSR_ENCODER"]

    with tempfile.TemporaryDirectory(
        prefix="sparse-", dir=destination.parent
    ) as tmp:
        scratch = Path(tmp)
        print(
            f"Sparse Turbo scanning {count} frames for scene cuts "
            f"and stride-{STRIDE} anchors…",
            flush=True,
        )
        ids, shots = select_anchors(source.resolve(), scratch, rate, count)
        print(
            f"Sparse Turbo selected {len(ids)} anchors at stride {STRIDE} "
            f"across {len(shots)} shots, "
            f"{anchor[0]}×{anchor[1]} anchors, "
            f"{target[0]}×{target[1]} output",
            flush=True,
        )
        completed = 0
        last_update = time.monotonic()

        def anchor_progress(frames):
            nonlocal completed, last_update
            completed += frames
            now = time.monotonic()
            if completed == len(ids) or now - last_update >= 2:
                print(
                    f"Sparse Turbo enhanced {completed}/{len(ids)} anchors",
                    flush=True,
                )
                last_update = now

        segments = []
        with anchor_environment(encoder):
            anchor_encoder = encoder
            if encoder == "nvenc" and encoder_error(encoder, *anchor, rate):
                anchor_encoder = "cpu"
            if anchor_encoder == "cpu":
                os.environ.update(VSR_CODEC="lossless", VSR_QP="0")
            canvas = ModelCanvas(width, height, *anchor, turbo.INPUT_MULTIPLE)
            turbo.install_io(
                canvas,
                rate,
                count,
                "cpu",
                anchor_encoder,
                2,
                on_segment_written=anchor_progress,
            )
            model = turbo.load_model(
                int(os.getenv("VSR_SEED", "1")), "fast", 2
            )
            for first, clip, length in shots:
                enhanced = scratch / f"enhanced-{first}.mp4"
                before = sum(turbo.sparse_fa4.dispatches.values())
                result = model.infer(
                    turbo.InferenceRequest(
                        input_path=clip,
                        output_path=enhanced,
                        height=canvas.padded_height,
                        width=canvas.padded_width,
                        fps=float(rate),
                    )
                )
                calls = sum(turbo.sparse_fa4.dispatches.values()) - before
                if result.frames != length or not calls:
                    raise RuntimeError(
                        f"At frame {first}, Turbo returned {result.frames}/"
                        f"{length} anchors with {calls} FA4 sparse calls"
                    )
                segments.append((first, enhanced))
        propagate(
            source,
            ids,
            segments,
            destination,
            (width, height),
            target,
            anchor,
            rate,
            count,
            encoder,
            scratch,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    render(args.input, args.output)
