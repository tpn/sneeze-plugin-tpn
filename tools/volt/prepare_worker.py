# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Trent Nelson
"""Prepare CPU-only inputs using the active Sneeze release's media rules."""

import argparse
import subprocess
import sys
from contextlib import contextmanager
from fractions import Fraction
from itertools import zip_longest
from pathlib import Path

sys.path.insert(0, "/worker")
import media
from sparse_input import color_filters, input_color

SOURCE = Path("/source")
RESULT = Path("/out/result.mkv")
OUTPUT_TAGS = [
    "-color_range",
    "tv",
    "-colorspace",
    "bt709",
    "-color_primaries",
    "bt709",
    "-color_trc",
    "bt709",
]
HDR_TRANSFERS = ("smpte2084", "arib-std-b67")


def stream_clock(info):
    for field in ("avg_frame_rate", "r_frame_rate"):
        try:
            rate = Fraction(info[field])
            if rate > 0:
                return rate
        except (KeyError, ValueError, ZeroDivisionError):
            continue
    raise ValueError(
        "could not determine the source frame rate; supply --fps RATE"
    )


def hdr_filters(info, width, height, fmt):
    transfer = info.get("color_transfer")
    primaries = info.get("color_primaries")
    matrix = info.get("color_space")
    if primaries in (None, "", "unknown", "unspecified"):
        primaries = "bt2020"
    if matrix in (None, "", "unknown", "unspecified"):
        matrix = "bt2020nc"
    if primaries != "bt2020" or matrix not in ("bt2020nc", "bt2020c"):
        raise ValueError(
            "--tonemap supports YUV BT.2020 PQ/HLG or BT.2020 SDR; "
            "check the source color tags"
        )
    src_range = input_color(info)[3]
    if transfer in (None, "", "unknown", "unspecified"):
        raise ValueError(
            "BT.2020 source needs a specified PQ, HLG or SDR "
            "transfer characteristic for --tonemap"
        )
    # Promote chroma/bit depth before zimg so odd dimensions are supported.
    # This first resize stays in the incoming matrix, range and transfer.
    filters = [
        f"scale={width}:{height}:flags=lanczos"
        f":in_range={src_range}:out_range={src_range}",
        "format=yuv444p16le",
    ]
    properties = (
        f"pin={primaries}:tin={transfer}:min={matrix}"
        f":rin={'full' if src_range == 'pc' else 'limited'}"
    )
    if transfer in HDR_TRANSFERS:
        if matrix == "bt2020c":
            raise ValueError(
                "--tonemap supports PQ/HLG with the non-constant-luminance "
                "BT.2020 matrix (bt2020nc)"
            )
        filters.extend(
            [
                f"zscale={properties}:p=bt2020:t=linear:npl=100",
                "format=gbrpf32le",
                "tonemap=mobius",
            ]
        )
        properties = "pin=bt2020:tin=linear"
    filters += [
        f"zscale={properties}:p=bt709:t=bt709:m=bt709"
        ":r=limited:dither=ordered",
        f"format={fmt}",
        "setsar=1",
    ]
    return filters


@contextmanager
def audio_packets(path, ordinal):
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        f"a:{ordinal}",
        "-show_packets",
        "-show_data_hash",
        "sha256",
        "-show_entries",
        "packet=pts,data_hash:packet_side_data=",
        "-of",
        "compact=p=0",
        path,
    ]
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, text=True) as probe:
        try:
            yield probe.stdout
        finally:
            probe.stdout.close()
        if probe.wait():
            raise ValueError(
                f"could not read audio track {ordinal + 1} in {path}"
            )


def verify_audio(source_tracks, output_tracks):
    src = [s for s in source_tracks if s["codec_type"] == "audio"]
    dst = [s for s in output_tracks if s["codec_type"] == "audio"]
    if len(src) != len(dst):
        raise ValueError("the audio track count changed")
    for i, (before, after) in enumerate(zip(src, dst, strict=True)):
        if any(
            before.get(k) != after.get(k)
            for k in ("codec_name", "sample_rate", "channels")
        ):
            raise ValueError(f"audio track {i + 1} changed format")
        src_tick, dst_tick = (
            Fraction(before["time_base"]),
            Fraction(after["time_base"]),
        )
        # Matroska rounds packet times to its own clock. Compare payloads one
        # at a time so verification stays bounded for long files.
        with (
            audio_packets(SOURCE, i) as left,
            audio_packets(RESULT, i) as right,
        ):
            for source_packet, output_packet in zip_longest(left, right):
                if not source_packet or not output_packet:
                    raise ValueError(
                        f"audio track {i + 1} changed packet count"
                    )
                a, b = (
                    dict(
                        field.split("=", 1)
                        for field in row.strip().split("|")
                        if "=" in field
                    )
                    for row in (source_packet, output_packet)
                )
                if a.get("data_hash") != b.get("data_hash") or not a.get(
                    "data_hash"
                ):
                    raise ValueError(f"audio track {i + 1} changed payload")
                error = abs(
                    int(a["pts"]) * src_tick - int(b["pts"]) * dst_tick
                )
                if error > dst_tick:
                    raise ValueError(
                        f"audio track {i + 1} changed timing "
                        f"({float(error):.3f} s)"
                    )
    return len(src)


def prepare(fps, tonemap):
    tracks = media.streams(SOURCE)
    v = media.video(tracks)
    if v.get("disposition", {}).get("attached_pic"):
        raise ValueError("put the main video stream before the cover image")
    width, height = media.display_geometry(v)
    hdr = (
        v.get("color_transfer") in HDR_TRANSFERS
        or v.get("color_primaries") == "bt2020"
        or v.get("color_space") in ("bt2020nc", "bt2020c")
    )
    if tonemap and not hdr:
        raise ValueError(
            "--tonemap requires a tagged HDR or BT.2020 source; "
            "omit --tonemap for SDR input"
        )
    required = []
    if hdr and not tonemap:
        required.append("--tonemap to map HDR or BT.2020 to SDR")
    count = None
    if fps is None:
        try:
            fps = stream_clock(v)
            count, _ = media.timestamps(SOURCE, v, fps)
        except ValueError:
            required.append(
                "--fps RATE to select a constant presentation clock"
            )
    if required:
        raise ValueError("supply " + " and ".join(required))
    if not tonemap and count is not None:
        raise ValueError(
            "this input already has a supported SDR/CFR clock; "
            "use sne uv -m sparse directly, or specify --fps RATE"
        )
    if fps > 1000:
        raise ValueError(
            "choose --fps at or below 1000 "
            "for Matroska millisecond timestamps"
        )
    fmt = "yuv444p" if (width % 2 or height % 2) else "yuv420p"
    if hdr:
        filters = hdr_filters(v, width, height, fmt)
    elif (
        v.get("pix_fmt") == fmt
        and input_color(v) == ("bt709", "bt709", "bt709", "tv")
        and not media.needs_display_transform(v)
    ):
        filters = [f"format={fmt}", "setsar=1"]
    else:
        filters = [
            f"format={fmt}" if f == "format=yuv420p" else f
            for f in color_filters(v, width, height)
        ]
    # Without --fps, leave all validated CFR presentation times in place.
    if count is None:
        filters.append(f"fps={fps}:round=near")
    print(
        f"Preparing {width}×{height} at {fps} fps, limited BT.709 {fmt}.",
        file=sys.stderr,
    )
    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-n",
            "-copyts",
            "-threads",
            "6",
            "-i",
            SOURCE,
            "-map",
            "0:v:0",
            "-map",
            "0:a?",
            "-filter_threads",
            "6",
            "-vf",
            ",".join(filters),
            "-fps_mode",
            "passthrough",
            "-c:v",
            "libx264",
            "-threads:v",
            "6",
            "-preset",
            "veryfast",
            "-qp",
            "0",
            "-pix_fmt",
            fmt,
            *OUTPUT_TAGS,
            "-c:a",
            "copy",
            "-avoid_negative_ts",
            "disabled",
            RESULT,
        ],
        check=True,
    )
    written = media.streams(RESULT)
    out = media.video(written)
    media.validate_source(out, "cpu")
    actual_rate = stream_clock(out)
    frames, first = media.timestamps(RESULT, out, actual_rate)
    if v.get("start_pts") is not None:
        initial = v["start_pts"] * Fraction(v["time_base"])
        tolerance = Fraction(out["time_base"])
        if count is None:
            tolerance += Fraction(1, 2) / fps
        if abs(first - initial) > tolerance:
            raise ValueError(
                "the prepared video shifted away "
                "from its original audio clock"
            )
    if actual_rate != fps or (count is not None and count != frames):
        raise ValueError(
            f"unexpected output clock or count "
            f"({frames} frames at {actual_rate} fps; requested {fps})"
        )
    if (
        media.pixel_aspect_ratio(out) != 1
        or media.needs_display_transform(out)
        or media.display_geometry(out) != (width, height)
        or out["pix_fmt"] != fmt
        or any(
            out.get(k) != val
            for k, val in media.OUTPUT_FORMAT.items()
            if k != "pix_fmt"
        )
    ):
        raise ValueError(
            "prepared video failed display geometry, "
            "pixel format or BT.709 verification"
        )
    audio_count = verify_audio(tracks, written)
    print(
        f"Verified {frames} frames at {fps} fps, "
        f"{width}×{height} square pixels, "
        f"and {audio_count} packet-verified copied audio track(s).",
        file=sys.stderr,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--fps", type=Fraction)
    parser.add_argument("--tonemap", action="store_true")
    args = parser.parse_args()
    try:
        prepare(args.fps, args.tonemap)
    except (ValueError, OSError, subprocess.CalledProcessError) as error:
        sys.exit(f"Video preparation failed: {error}")
