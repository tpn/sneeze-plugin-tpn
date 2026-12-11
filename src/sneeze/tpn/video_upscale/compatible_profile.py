# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Trent Nelson
"""Build the FFmpeg filter graph for the Afterglass compatible preset."""

from dataclasses import dataclass
from fractions import Fraction

from .media import pixel_aspect_ratio


@dataclass(frozen=True)
class CompatibleProfile:
    width: int
    height: int
    fps: Fraction
    filters: str


def _source_fps(video):
    for key in ("avg_frame_rate", "r_frame_rate"):
        try:
            rate = Fraction(video[key])
        except (KeyError, TypeError, ValueError, ZeroDivisionError):
            continue
        if rate > 0:
            return min(rate, Fraction(60)) if rate >= 1 else Fraction(30)
    return Fraction(30)


def _color_filters(video):
    # Afterglass assumes BT.709 for untagged SDR, including SD footage.
    def tag(key, default):
        value = video.get(key)
        if value in (None, "", "unknown", "unspecified", "reserved"):
            return default
        return value

    fmt = video["pix_fmt"]
    rgb = fmt.startswith(
        ("rgb", "bgr", "gbr", "argb", "abgr", "0rgb", "0bgr", "pal8")
    )
    transfer = tag("color_transfer", "iec61966-2-1" if rgb else "bt709")
    transfer = {"gamma22": "bt470m", "gamma28": "bt470bg"}.get(
        transfer, transfer
    )
    hdr = transfer in ("smpte2084", "arib-std-b67")
    primaries = tag("color_primaries", "bt2020" if hdr else "bt709")
    matrix = tag("color_space", "bt2020nc" if hdr else "bt709")
    if rgb:
        matrix = "gbr"
    full = rgb or fmt.startswith(("yuvj", "gray"))
    source_range = tag("color_range", "pc" if full else "tv")
    in_range = "full" if source_range == "pc" else "limited"
    # Keep full chroma through the color, framing and padding steps so an
    # odd last row/column survives until the final 4:2:0 conversion.
    if rgb:
        head = ["format=gbrp16le"]
    else:
        scale = f"scale=in_range={in_range}:out_range={in_range}"
        # FFmpeg 6 swscale otherwise assumes centered source chroma even
        # when the decoded stream identifies a different sampling location.
        chroma = {
            "left": (0, 128),
            "center": (128, 128),
            "topleft": (0, 0),
            "top": (128, 0),
            "bottomleft": (0, 256),
            "bottom": (128, 256),
        }.get(video.get("chroma_location"))
        if chroma:
            scale += f":in_h_chr_pos={chroma[0]}:in_v_chr_pos={chroma[1]}"
        head = [scale, "format=yuv444p16le"]
    source = (
        f"zscale=min={matrix}:tin={transfer}:pin={primaries}:rin={in_range}"
    )
    if hdr:
        head.extend(
            [
                source + ":t=linear:p=bt709:m=gbr:r=full:npl=100",
                "format=gbrpf32le",
                "tonemap=tonemap=mobius",
            ]
        )
        source = "zscale=min=gbr:tin=linear:pin=bt709:rin=full"
    return [
        *head,
        source + ":p=bt709:t=bt709:m=bt709:r=limited",
        "format=yuv444p16le",
        "sidedata=delete:MASTERING_DISPLAY_METADATA",
        "sidedata=delete:CONTENT_LIGHT_LEVEL",
    ]


def plan_profile(video):
    """Use the display orientation FFmpeg applies when decoding the input."""
    w, h = video["width"], video["height"]
    if min(w, h) < 1:
        raise ValueError("Source video has invalid dimensions")
    rotation = video.get("tags", {}).get("rotate", 0)
    for side in video.get("side_data_list", []):
        if "rotation" in side:
            rotation = side["rotation"]
            break
    rotation = float(rotation)
    turns = round(rotation / 90)
    if abs(rotation - turns * 90) > 0.1:
        raise ValueError("Only quarter-turn display rotations are supported")
    display_w, display_h = w * pixel_aspect_ratio(video), Fraction(h)
    if turns % 2:
        w, h = h, w
        display_w, display_h = display_h, display_w
    fit = min(Fraction(1), 4096 / max(display_w, display_h))
    scaled_w = max(1, round(display_w * fit))
    scaled_h = max(1, round(display_h * fit))
    width = max(192, scaled_w + scaled_w % 2)
    height = max(128, scaled_h + scaled_h % 2)
    filters = []
    order = video.get("field_order")
    if order != "progressive":
        deint = "interlaced" if order in (None, "", "unknown") else "all"
        filters.append(f"bwdif=mode=send_frame:deint={deint}")
    filters.extend(_color_filters(video))
    if (w, h) != (scaled_w, scaled_h):
        filters.append(f"scale={scaled_w}:{scaled_h}:flags=lanczos")
    if (width, height) != (scaled_w, scaled_h):
        filters.append(
            f"pad={width}:{height}:floor((ow-iw)/2):floor((oh-ih)/2)"
        )
    fps = _source_fps(video)
    filters.extend(
        [
            "setsar=1",
            "setfield=prog",
            f"fps={fps}:start_time=0:eof_action=pass",
            # The H.264 NVDEC path interprets 4:2:0 samples as left-sited.
            # An implicit scaler can retain the source's center siting.
            "zscale=chromal=left",
            "format=yuv420p",
        ]
    )
    return CompatibleProfile(width, height, fps, ",".join(filters))
