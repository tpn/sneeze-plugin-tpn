# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Trent Nelson
"""Validate the source, run one selected model, and verify the output MP4."""

import json
import os
import platform
import subprocess
import sys
from contextlib import ExitStack
from fractions import Fraction
from math import ceil
from pathlib import Path

if __package__:
    from .delivery import CODECS
    from .encoder_geometry import resolve_encoder
    from .nvdec_probe import probe_nvdec
    from .sizing import resolve_target
    from .sparse_input import sparse_source
    from .sparse_propagate import select_writer
    from .time_range import frame_bounds
else:
    from delivery import CODECS
    from encoder_geometry import resolve_encoder
    from nvdec_probe import probe_nvdec
    from sizing import resolve_target
    from sparse_input import sparse_source
    from sparse_propagate import select_writer
    from time_range import frame_bounds

SCRIPTS = Path(__file__).resolve().parent
WORK = Path("/output")
H264_NVDEC_FORMAT = {
    "codec_name": "h264",
    "pix_fmt": "yuv420p",
    "color_range": "tv",
    "color_space": "bt709",
    "color_transfer": "bt709",
    "color_primaries": "bt709",
    "chroma_location": "left",
}
OUTPUT_FORMAT = {
    k: v
    for k, v in H264_NVDEC_FORMAT.items()
    if k not in ("codec_name", "chroma_location")
}


def streams(path):
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-show_streams", "-of", "json", path],
        check=True,
        capture_output=True,
        text=True,
    )
    return json.loads(result.stdout)["streams"]


def video(track_list):
    for stream in track_list:
        if stream["codec_type"] == "video":
            return stream
    raise ValueError("File contains no video stream")


def presentation_timestamps(path, info, rate):
    # MKV and other containers can quantize CFR timestamps to a coarser clock.
    scale = Fraction(info["time_base"])
    raw = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_packets",
            "-show_entries",
            "packet=pts",
            "-of",
            "csv=p=0",
            path,
        ],
        text=True,
    )
    fields = [line.partition(",")[0] for line in raw.splitlines() if line]
    try:
        pts = sorted(int(field) for field in fields if field)
    except ValueError as error:
        raise ValueError(
            f"Missing video presentation timestamp in {path}"
        ) from error
    if not pts or any(a == b for a, b in zip(pts, pts[1:], strict=False)):
        raise ValueError("Video frames need distinct presentation timestamps")
    num, den = (rate * scale).as_integer_ratio()
    jitter = min(2 * num, den)
    for i, t in enumerate(pts):
        if 2 * abs((t - pts[0]) * num - i * den) > jitter:
            raise ValueError(
                f"{path}: variable or discontinuous frame times at {rate} fps"
            )
    return pts


def timestamps(path, info, rate):
    pts = presentation_timestamps(path, info, rate)
    return len(pts), pts[0] * Fraction(info["time_base"])


def clip_frames(path, info, rate, start, end):
    pts = presentation_timestamps(path, info, rate)
    first, stop = frame_bounds(len(pts), rate, start, end)
    return first, stop, pts[first]


def pixel_aspect_ratio(video_info):
    value = video_info.get("sample_aspect_ratio")
    if value in (None, "N/A", "0:1"):
        return Fraction(1)
    try:
        ratio = Fraction(value.replace(":", "/"))
        if ratio > 0:
            return ratio
    except (ValueError, ZeroDivisionError):
        pass
    raise ValueError(f"Invalid sample aspect ratio {value}") from None


def display_geometry(v):
    """Square-pixel raster in display orientation, rounded to whole pixels."""
    width = v["width"] * pixel_aspect_ratio(v)
    width = max(1, int(width + Fraction(1, 2)))
    height = v["height"]
    for side in v.get("side_data_list", []):
        rotation = float(side.get("rotation", 0)) % 360
        if rotation % 90:
            raise ValueError(
                f"Apply the {rotation:g}° display rotation before upscaling. "
                "Automatic orientation supports multiples of 90°."
            )
        if rotation in (90, 270):
            return height, width
    return width, height


def needs_display_transform(v):
    return pixel_aspect_ratio(v) != 1 or any(
        side.get("side_data_type") == "Display Matrix" or side.get("rotation")
        for side in v.get("side_data_list", [])
    )


def validate_source(v, decoder):
    if v.get("disposition", {}).get("attached_pic"):
        raise ValueError("Put the main video stream before the cover image")
    if (
        v.get("color_transfer") in ("smpte2084", "arib-std-b67")
        or v.get("color_primaries") == "bt2020"
        or v.get("color_space") in ("bt2020nc", "bt2020c")
    ):
        raise ValueError(
            "Convert HDR or wide-gamut input to SDR before upscaling"
        )
    if decoder != "nvdec":
        return
    if reason := nvdec_input_error(v):
        raise ValueError(f"{reason}. Use --decoder cpu for this source.")


def nvdec_input_error(v):
    if v["codec_name"] == "av1":
        if v["width"] % 2 or v["height"] % 2:
            # CUVID can resample into an even-sized surface. Cropping it
            # back does not reliably recover the original chroma samples.
            return "AV1 NVDEC requires even stored width and height"
        if v.get("pix_fmt") not in ("yuv420p", "yuv420p10le"):
            return (
                f"AV1 NVDEC requires 8- or 10-bit 4:2:0, "
                f"input is {v.get('pix_fmt', 'unspecified')}"
            )
        return None
    if v["codec_name"] != "h264":
        return f"NVDEC input supports H.264 and AV1, got {v['codec_name']}"
    if needs_display_transform(v):
        return "H.264 input needs CPU pixel aspect or orientation correction"
    # The H.264 adapter writes these exact tags into its raw pipe.
    for key, expected in H264_NVDEC_FORMAT.items():
        if v.get(key) != expected:
            actual = v.get(key, "unspecified")
            return f"H.264 NVDEC needs {key}={expected}, input is {actual}"
    return None


def select_decoder(model, source, v, env):
    request = env.get("VSR_DECODER", "auto")
    if request == "cpu":
        return "cpu", None
    if request not in ("auto", "nvdec"):
        raise ValueError("Choose input decoder auto, cpu or nvdec")
    if model in ("turbo", "seedvr2"):
        reason = nvdec_input_error(v) or probe_nvdec(source, env)
    else:
        reason = f"{model} supports CPU input only"
    if not reason:
        return "nvdec", None
    if request == "nvdec":
        raise ValueError(
            f"Cannot use --decoder nvdec: {reason}. "
            "Use --decoder cpu for this source."
        )
    return "cpu", reason


def audio_seek(start):
    # Absolute input-side seek with a second of decoder preroll.
    if start <= 1:
        return []
    return [
        "-seek_timestamp",
        "1",
        "-ss",
        f"{float(start - 1):.9f}",
        "-noaccurate_seek",
    ]


def audio_bounds(source, track, clip_start, clip_end, *, overlap_only=False):
    clock = Fraction(track["time_base"])
    first = track.get("start_pts")
    if first is not None:
        first *= clock
        if first >= clip_end:
            return None, None
        if "duration_ts" in track:
            return first, first + track["duration_ts"] * clock
    # Matroska can omit track duration and round packet PTS to milliseconds.
    # Ask the same decoder clock as the mux for exact PCM frame times. One
    # extra second distinguishes a cut track from a fully retained track.
    rate = int(track["sample_rate"])
    origin = ceil(clip_start * rate)
    stop = ceil((clip_end if overlap_only else clip_end + 1) * rate)
    crop = f"atrim=end_pts={stop}"
    if overlap_only:
        crop += f":start_pts={origin}"
    command = [
        "ffmpeg",
        "-v",
        "error",
        "-nostdin",
        "-copyts",
        *(audio_seek(clip_start) if first is not None else []),
        "-i",
        source,
        "-map",
        f"0:{track['index']}",
        "-af",
        f"{crop},asettb=1/sr,asetpts=PTS-({origin})",
        "-avoid_negative_ts",
        "disabled",
        "-c:a",
        "pcm_s16le",
        *(["-frames:a", "1"] if overlap_only else []),
        "-f",
        "framecrc",
        "-",
    ]
    last = None
    with subprocess.Popen(command, stdout=subprocess.PIPE, text=True) as proc:
        for line in proc.stdout:
            if line.startswith("#"):
                continue
            _, _, pts, samples, *_ = line.split(",")
            pts = Fraction(int(pts) + origin, rate)
            end = pts + Fraction(int(samples), rate)
            first = pts if first is None else min(pts, first)
            last = end if last is None else max(end, last)
        if proc.wait():
            raise ValueError(f"Could not read audio stream {track['index']}")
    return (first, last) if last is not None else (None, None)


def clipped_audio_tracks(
    source, audio, start, duration, mode="auto", *, trim=True
):
    if mode == "drop":
        return []
    selected = []
    end = start + duration
    for track in audio:
        first, last = audio_bounds(
            source, track, start, end, overlap_only=not trim and mode == "aac"
        )
        if first is None:
            continue
        left, right = max(start, first), min(end, last)
        rate = int(track["sample_rate"])
        if ceil((left - first) * rate) >= ceil((right - first) * rate):
            continue
        if not trim:
            selected.append(dict(track, clip_end=last))
            continue
        complete = start <= first and last <= end
        if not complete and mode == "copy":
            raise ValueError(
                f"--audio copy cannot cut audio stream {track['index']} "
                "at arbitrary samples. Use --audio auto, aac or drop."
            )
        selected.append(dict(track, clip_complete=complete, clip_end=last))
    return selected


def audio_plan(source, audio, mode, *, trim=False):
    if mode not in ("auto", "copy", "aac", "drop"):
        raise ValueError("Choose audio mode auto, copy, aac or drop")
    if mode == "drop":
        return []
    codecs = []
    for track in audio:
        if mode == "aac" or (trim and not track["clip_complete"]):
            codecs.append("aac")
            continue
        # Ask this FFmpeg build whether MP4 can carry the actual input codec.
        # A one-packet probe avoids learning that after a long GPU render.
        index = track["index"]
        result = subprocess.run(
            [
                "ffmpeg",
                "-nostdin",
                "-v",
                "error",
                "-y",
                "-i",
                source,
                "-map",
                f"0:{index}",
                "-c:a",
                "copy",
                "-frames:a",
                "1",
                "-f",
                "mp4",
                os.devnull,
            ],
            capture_output=True,
            text=True,
        )
        if result.returncode == 0:
            codecs.append("copy")
            continue
        reason = result.stderr.strip() or f"FFmpeg exited {result.returncode}"
        if mode == "copy":
            raise ValueError(
                f"Cannot copy audio stream {index} ({track['codec_name']}) "
                f"to MP4. Choose --audio auto, aac or drop.\n{reason}"
            )
        print(
            f"Audio stream copy failed for stream {index} "
            f"({track['codec_name']}); encoding this track as AAC.",
            flush=True,
        )
        codecs.append("aac")
    return codecs


def aac_encoding_options(stream):
    options = [f"-b:a:{stream}", "192k"]
    if sys.platform == "win32" and platform.machine() == "ARM64":
        # Windows ARM64 FFmpeg n9.1 can stall with the default twoloop
        # coder when a 192 kb/s track starts with silence.
        options.extend([f"-aac_coder:a:{stream}", "fast"])
    return options


def finalize_audio(
    silent,
    source,
    dest,
    audio,
    codecs,
    start,
    duration,
    *,
    trim=False,
    muxing=None,
):
    # Live video is fragmented. Give the finished MP4 a normal seek index
    # even when it has no audio. Both mux paths copy the encoded video.
    if not codecs:
        if os.getenv("VSR_LIVE") != "1":
            silent.replace(dest)
            return
        # --audio drop can leave source tracks in the input metadata.
        audio = []
    # Normalize the audio timeline to the first displayed input video frame.
    # Keep short audio short; -t limits tracks extending beyond the video.
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-nostdin",
        "-n",
        "-copyts",
        "-i",
        silent,
    ]
    # Compressed packet timestamps move on the input stream's time base.
    # Decoded tracks instead shift on their exact sample clock. A mixed
    # copy/AAC output needs both clocks from the same input.
    sources = {}
    for codec in dict.fromkeys(codecs):
        if trim:
            cmd.extend(audio_seek(start))
        if codec == "copy":
            cmd.extend(["-itsoffset", f"{-float(start):.9f}"])
        cmd.extend(["-i", source])
        sources[codec] = len(sources) + 1
    cmd.extend(["-map", "0:v:0"])
    for track, codec in zip(audio, codecs, strict=True):
        index = sources[codec]
        cmd.extend(["-map", f"{index}:{track['index']}"])
    cmd += [
        "-c:v",
        "copy",
        "-t",
        f"{float(duration):.9f}",
        "-movflags",
        "+faststart",
    ]
    if trim or "aac" in codecs:
        # MP4 defaults to 1 ms edits, rounding away very short audio tails.
        cmd.extend(["-movie_timescale", "1000000"])
    for i, codec in enumerate(codecs):
        cmd.extend([f"-c:a:{i}", codec])
        track = audio[i]
        if (
            codec == "copy"
            and "clip_end" in track
            and (trim or "duration_ts" not in track)
        ):
            # Delayed MP4 and Matroska tracks can omit the final packet's
            # duration. Keep its decoded tail across a lossless remux.
            end = float(min(duration, track["clip_end"] - start))
            packet_length = (
                "if(gt(DURATION\\,0)\\,DURATION\\,"
                f"if(gt(NEXT_PTS\\,PTS)\\,NEXT_PTS-PTS\\,{end:.9f}/TB-PTS))"
            )
            cmd.extend([f"-bsf:a:{i}", f"setts=duration={packet_length}"])
        if codec == "aac":
            cmd.extend(aac_encoding_options(i))
            # AAC decoding can yield padded samples after the last edit.
            # Bound audio on its original sample clock, even for full videos
            # whose first frame has a nonzero PTS.
            rate = int(track["sample_rate"])
            end = start + duration
            if trim:
                end = min(end, track["clip_end"])
            elif "start_pts" in track and "duration_ts" in track:
                last = track["start_pts"] + track["duration_ts"]
                end = min(end, last * Fraction(track["time_base"]))
            left, right = ceil(start * rate), ceil(end * rate)
            # Start the AAC encoder at zero so MP4 discards its priming.
            # Represent a delayed first sample with silence on this clock.
            filters = (
                f"atrim=start_pts={left}:end_pts={right},"
                f"asettb=1/sr,asetpts=PTS-({left}),aresample=first_pts=0"
            )
            cmd.extend([f"-filter:a:{i}", filters])
    try:
        subprocess.run(
            [*cmd, muxing or dest],
            check=True,
            stderr=subprocess.PIPE,
            text=True,
        )
    except subprocess.CalledProcessError:
        if muxing is not None:
            muxing.unlink(missing_ok=True)
        raise
    if muxing is not None:
        muxing.replace(dest)


def main(model, source):
    codec = os.getenv("VSR_CODEC", "lossless")
    if codec not in CODECS:
        raise ValueError(f"Unsupported output codec: {codec}")
    video_codec, video_tag = CODECS[codec]
    tracks = streams(source)
    v = video(tracks)
    start, end = os.getenv("VSR_START"), os.getenv("VSR_END")
    trim = start is not None or end is not None
    validate_source(v, os.getenv("VSR_DECODER", "auto"))
    width, height = display_geometry(v)
    target_width, target_height = resolve_target(
        width,
        height,
        scale=os.getenv("VSR_SCALE"),
        target_size=os.getenv("VSR_TARGET_SIZE"),
    )
    raw_rate = v.get("avg_frame_rate", "0/0")
    rate = Fraction(v["r_frame_rate"] if raw_rate == "0/0" else raw_rate)
    if rate <= 0:
        raise ValueError("Video must have a positive, constant frame rate")
    clip_env = {}
    if trim:
        first, stop, ticks = clip_frames(source, v, rate, start, end)
        count = stop - first
        first_pts = ticks * Fraction(v["time_base"])
        clip_env = {
            "JOB_FIRST_FRAME": str(first),
            "JOB_FIRST_PTS": str(ticks),
            "JOB_TIME_BASE": v["time_base"],
        }
        print(
            f"Input clip: source frames {first + 1}–{stop} "
            f"({count} frames, {float(count / rate):.3f} s)",
            flush=True,
        )
    else:
        count, first_pts = timestamps(source, v, rate)
    env = dict(
        os.environ,
        JOB_WIDTH=str(width),
        JOB_HEIGHT=str(height),
        JOB_TARGET_WIDTH=str(target_width),
        JOB_TARGET_HEIGHT=str(target_height),
        JOB_RATE=str(rate),
        JOB_COUNT=str(count),
        JOB_INPUT_CODEC=v["codec_name"],
        JOB_INPUT_PIX_FMT=v.get("pix_fmt", ""),
        JOB_INPUT_COLOR_RANGE=v.get("color_range", ""),
        **clip_env,
    )
    decoder, fallback = select_decoder(model, source, v, env)
    if decoder == "nvdec":
        ffmpeg_input = v["codec_name"] == "av1"
        input_label = "RTX NVDEC"
    else:
        # OpenCV's bundled FFmpeg lacks software AV1 and does not normalize
        # the pixel aspect ratio. Sparse uses FFmpeg for every input.
        ffmpeg_input = (
            model == "sparse"
            or needs_display_transform(v)
            or v["codec_name"] not in ("h264", "hevc")
        )
        input_label = "FFmpeg CPU" if ffmpeg_input else "OpenCV CPU"
    env.update(
        VSR_DECODER=decoder, JOB_FFMPEG_INPUT="1" if ffmpeg_input else "0"
    )
    if fallback:
        print(
            f"Input decoder auto selected {input_label}: {fallback}",
            flush=True,
        )
    print(
        f"Input {v['codec_name']} {v['width']}x{v['height']} stored "
        f"(SAR {v.get('sample_aspect_ratio') or 'unspecified'}), "
        f"{width}x{height} displayed, {count} frames at {rate} fps; "
        f"target {target_width}x{target_height} ({input_label} input)",
        flush=True,
    )
    audio = [t for t in tracks if t["codec_type"] == "audio"]
    audio_mode = os.environ.get("VSR_AUDIO", "auto")
    audio = clipped_audio_tracks(
        source, audio, first_pts, count / rate, mode=audio_mode, trim=trim
    )
    codecs = audio_plan(source, audio, audio_mode, trim=trim)
    encoder_args = (
        os.environ.get("VSR_ENCODER", "cpu"),
        os.environ.get("VSR_ENCODER_REQUEST", "auto"),
        target_width,
        target_height,
        rate,
    )
    if model == "sparse":
        encoder, split = select_writer(*encoder_args)
    else:
        encoder = resolve_encoder(*encoder_args)
    env["VSR_ENCODER"] = encoder
    if model == "sparse":
        env["JOB_SPARSE_SPLIT"] = "1" if split else "0"
    encoding = WORK / "video.mp4"
    with ExitStack() as inputs:
        model_source = source
        if model == "sparse":
            model_source, work_width, work_height = inputs.enter_context(
                sparse_source(
                    source,
                    WORK,
                    v,
                    (width, height),
                    rate,
                    count,
                    clip_env,
                    needs_display_transform(v),
                )
            )
            env.update(JOB_WIDTH=str(work_width), JOB_HEIGHT=str(work_height))
            # The sparse worker reads a complete selected timeline from frame
            # zero. Original timestamps below still select audio for delivery.
            for key in clip_env:
                env.pop(key, None)
        print(f"Loading {model} on the GB300…", flush=True)
        subprocess.run(
            [
                sys.executable,
                "-u",
                SCRIPTS / f"{model}.py",
                model_source,
                encoding,
            ],
            env=env,
            check=True,
        )
        # These names also tell the host which files survived a failed job.
        silent = encoding.replace(WORK / "rendered.mp4")
    print(
        "Finalizing MP4 and checking video timing and audio tracks…",
        flush=True,
    )
    dest = WORK / "unverified.mp4"
    finalize_audio(
        silent,
        source,
        dest,
        audio,
        codecs,
        first_pts,
        count / rate,
        trim=trim,
        muxing=WORK / "muxing.mp4",
    )
    out = streams(dest)
    w = video(out)
    frames, first = timestamps(dest, w, rate)
    if (w.get("codec_name"), w.get("codec_tag_string")) != (
        video_codec,
        video_tag,
    ):
        raise ValueError(
            f"Expected {video_codec} ({video_tag}), got "
            f"{w.get('codec_name')} ({w.get('codec_tag_string')})"
        )
    target = (target_width, target_height)
    checks = [
        ("stored size", target, (w["width"], w["height"])),
        ("display size", target, display_geometry(w)),
        ("frame count", count, frames),
        ("first PTS", 0, first),
        ("average frame rate", rate, Fraction(w["avg_frame_rate"])),
        ("pixel aspect ratio", 1, pixel_aspect_ratio(w)),
    ]
    checks.extend((k, value, w.get(k)) for k, value in OUTPUT_FORMAT.items())
    mismatches = [
        f"{field} expected {expected}, got {actual}"
        for field, expected, actual in checks
        if actual != expected
    ]
    if mismatches:
        details = ", ".join(mismatches)
        raise ValueError(f"Output video verification failed: {details}")
    got = [t["codec_name"] for t in out if t["codec_type"] == "audio"]
    expected = [
        codec if codec == "aac" else track["codec_name"]
        for track, codec in zip(audio, codecs, strict=False)
    ]
    if expected != got:
        raise ValueError(
            f"Output audio verification expected {expected}, got {got}"
        )
    dest.replace(WORK / "verified.mp4")
    print(
        f"Verified {w['width']}x{w['height']}, {frames} frames "
        f"at {rate} fps, "
        f"{len(got)} audio track(s), {video_codec} ({video_tag}).",
        flush=True,
    )


if __name__ == "__main__":
    try:
        main(sys.argv[1], Path(sys.argv[2]))
    except subprocess.CalledProcessError as error:
        reason = (error.stderr or "").strip()
        raise SystemExit(
            f"{Path(error.cmd[0]).name} exited {error.returncode}. {reason}"
        ) from None
    except (ValueError, KeyError, ZeroDivisionError) as error:
        raise SystemExit(str(error)) from None
