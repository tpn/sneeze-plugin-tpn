# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Trent Nelson
"""Prepare the sparse worker's square-pixel, limited BT.709 input."""

import subprocess
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

if __package__:
    from .sizing import nearest_even
    from .time_seek import frame_seek
else:
    from sizing import nearest_even
    from time_seek import frame_seek


def input_color(info):
    """Resolve the matrix, primaries, transfer and range of SDR samples."""
    fmt = info["pix_fmt"]
    rgb = fmt.startswith(
        ("rgb", "bgr", "gbr", "argb", "abgr", "rgba", "bgra", "pal")
    )
    hd = info["width"] > 1024 or info["height"] > 576
    sd_matrix = "smpte170m" if info["height"] <= 480 else "bt470bg"

    def tag(key, default):
        value = info.get(key)
        return (
            default
            if value in (None, "", "unknown", "unspecified")
            else value
        )

    matrix = tag(
        "color_space", "gbr" if rgb else ("bt709" if hd else sd_matrix)
    )
    primaries = tag(
        "color_primaries",
        matrix if matrix in ("smpte170m", "bt470bg") else "bt709",
    )
    transfer = tag("color_transfer", "iec61966-2-1" if rgb else "bt709")
    transfer = {"gamma22": "bt470m", "gamma28": "bt470bg"}.get(
        transfer, transfer
    )
    full = (
        rgb
        or fmt.startswith(("yuvj", "gray", "ya"))
        or info.get("codec_name") == "mjpeg"
    )
    source_range = tag("color_range", "pc" if full else "tv")
    return matrix, primaries, transfer, source_range


def color_filters(info, width, height):
    matrix, primaries, transfer, source_range = input_color(info)
    # Swscale accepts odd dimensions, packed RGB and subsampled YUV. Keep
    # fractional precision through the range/matrix conversion and resize.
    scale = (
        f"scale={width}:{height}:flags=lanczos:in_range={source_range}"
        ":out_range=tv:out_color_matrix=bt709"
    )
    if matrix not in ("gbr", "rgb"):
        swscale_matrix = "bt601" if matrix == "bt470bg" else matrix
        if swscale_matrix not in (
            "bt601", "smpte170m", "bt709", "fcc", "smpte240m"
        ):
            raise ValueError(f"Unsupported SDR color matrix {matrix!r}")
        scale += f":in_color_matrix={swscale_matrix}"
    # The intermediate now uses the BT.709 luma matrix and limited range,
    # but it is still in the source primaries and transfer characteristic.
    convert = (
        f"zscale=primariesin={primaries}:transferin={transfer}"
        ":matrixin=bt709:rangein=limited:primaries=bt709:transfer=bt709"
        ":matrix=bt709:range=limited:chromal=left:dither=ordered"
    )
    return [
        scale,
        "format=yuv444p12le",
        convert,
        "format=yuv420p",
        "setsar=1",
    ]


@contextmanager
def sparse_source(
    source,
    work,
    info,
    display_size,
    rate,
    count,
    clip,
    transform,
):
    """Yield the selected, normalized stream and its working raster."""
    width, height = map(nearest_even, display_size)
    native = (
        not transform
        and (width, height) == (info["width"], info["height"])
        and info["pix_fmt"] == "yuv420p"
        and info.get("chroma_location")
        in (None, "unknown", "unspecified", "left")
        and input_color(info) == ("bt709", "bt709", "bt709", "tv")
    )
    if native and not clip:
        yield source, width, height
        return

    seek, filters = [], []
    if clip:
        seek, filters = frame_seek(
            int(clip["JOB_FIRST_FRAME"]),
            int(clip["JOB_FIRST_PTS"]),
            clip["JOB_TIME_BASE"],
        )
    if not native:
        filters += color_filters(info, width, height)
    # CFR validation already established one source frame per tick. Rebase
    # after selection and retain fractional frame rates exactly in the MP4.
    filters += [f"settb={rate.denominator}/{rate.numerator}", "setpts=N"]
    with TemporaryDirectory(dir=work, prefix="sparse-input-") as folder:
        path = Path(folder) / "source.mp4"
        print(
            f"Preparing {width}x{height} square-pixel BT.709 sparse input…",
            flush=True,
        )
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-nostdin",
                "-n",
                "-threads",
                "6",
                *seek,
                "-i",
                source,
                "-map",
                "0:v:0",
                "-an",
                "-sn",
                "-dn",
                "-map_metadata",
                "-1",
                "-filter_threads",
                "6",
                "-vf",
                ",".join(filters),
                "-frames:v",
                str(count),
                "-r",
                str(rate),
                "-fps_mode",
                "cfr",
                "-enc_time_base:v",
                f"{rate.denominator}:{rate.numerator}",
                "-c:v",
                "libx264",
                "-qp",
                "0",
                "-preset",
                "ultrafast",
                "-threads",
                "6",
                "-pix_fmt",
                "yuv420p",
                "-color_range",
                "tv",
                "-colorspace",
                "bt709",
                "-color_trc",
                "bt709",
                "-color_primaries",
                "bt709",
                "-video_track_timescale",
                str(rate.numerator),
                path,
            ],
            check=True,
        )
        yield path, width, height
