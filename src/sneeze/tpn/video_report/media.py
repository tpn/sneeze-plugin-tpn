"""Probe actual video streams, capture metadata and sample the timeline."""

import base64
import hashlib
import json
import math
import subprocess
from dataclasses import dataclass
from datetime import UTC, datetime
from fractions import Fraction

from . import cloud
from .cloud import filesystem_metadata
from .settings import executable

VIDEO_EXTENSIONS = {
    "." + ext
    for ext in (
        "3g2 3gp 3gp2 3gpp amv asf avi av1 avchd bik braw cine dav divx "
        "drc dv f4v flv gifv h261 h263 h264 h265 hevc hvc insv ismv ivf "
        "lrv m1v m2t m2ts m2v m4v mj2 mjpeg mjpg mk3d mkv mod mov mp4 "
        "mp4v mpe mpeg mpg mpv mts mxf nsv nut ogg ogm ogv qt r3d rm "
        "rmvb roq rv tod trp ts vob vro webm wmv wtv y4m"
    ).split()
}


@dataclass(frozen=True)
class Tools:
    ffprobe: str
    ffmpeg: str
    exiftool: str | None

    @classmethod
    def find(cls, settings):
        exif = settings.exiftool
        return cls(
            executable(settings.ffprobe),
            executable(settings.ffmpeg),
            (
                executable("exiftool", optional=True)
                if exif == "auto"
                else executable(exif) if exif and exif != "off" else None
            ),
        )


# Never let a disguised playlist or sequence demuxer follow other paths.
DEMUXERS = (
    "mov,mp4,m4a,3gp,3g2,mj2,matroska,webm,avi,asf,flv,ogg,mpeg,"
    "mpegts,mpegvideo,m4v,hevc,h264,h263,av1,vvc,mxf,rm,dv,nut,wtv,"
    "yuv4mpegpipe,ivf,bink,dav,gxf,amv,vc1,h261,mjpeg,roq,smk,swf,"
    "lxf,filmstrip,vivo,pva,rmvb,rawvideo,dirac,cdxl,avs,avs2"
)


def run(args):
    result = cloud.provider_run(args, timeout=120)
    if result.returncode:
        reason = result.stderr.decode("utf-8", "replace").strip()
        raise ValueError(reason[:500] or "Media tool failed")
    return result.stdout


def signature(info):
    # Keep nanoseconds exact when the report is parsed by JavaScript.
    return [info.st_size, str(info.st_mtime_ns), str(info.st_ino)]


def checksum(path):
    cloud.check_cancelled()
    digest = hashlib.md5(usedforsecurity=False)
    with path.open("rb") as stream:
        while block := stream.read(1024 * 1024):
            digest.update(block)
            cloud.check_cancelled()
        if stream.tell() != path.stat().st_size:
            raise OSError("Incomplete read, retry after download")
    return digest.hexdigest()


def number(value):
    try:
        n = float(Fraction(str(value)))
        if n > 0 and math.isfinite(n):
            return n
    except (ValueError, OverflowError, ZeroDivisionError):
        pass
    return None


def timestamp(value):
    return datetime.fromtimestamp(value, UTC).isoformat()


def created(tags):
    for name in ("com.apple.quicktime.creationdate", "creation_time", "date"):
        if value := tags.get(name):
            try:
                return datetime.fromisoformat(value).isoformat(), name
            except (ValueError, TypeError):
                continue
    return None, None


def probe(path, tools):
    data = json.loads(
        run(
            [
                tools.ffprobe,
                "-v",
                "error",
                "-protocol_whitelist",
                "file",
                "-format_whitelist",
                DEMUXERS,
                "-show_format",
                "-show_streams",
                "-show_chapters",
                "-of",
                "json",
                str(path),
            ]
        )
    )
    return video_stream(data)


def video_stream(data):
    container = data.get("format", {}).get("format_name", "")
    if container.endswith("_pipe") or container in ("image2", "gif", "apng"):
        return None
    for stream in data.get("streams", []):
        if stream.get("codec_type") != "video":
            continue
        if stream.get("disposition", {}).get("attached_pic"):
            continue
        if stream.get("codec_name") in ("av1", "hevc") and data.get(
            "format", {}
        ).get("tags", {}).get("major_brand") in ("avif", "heic", "mif1"):
            continue
        return data, stream
    return None


def previews(path, index, duration, tools):
    frames = []
    times = [duration * f for f in (0.1, 0.5, 0.9)] if duration else [0]
    for t in times + ([0] if duration else []):
        if t == 0 and frames:
            break
        try:
            frame = run(
                [
                    tools.ffmpeg,
                    "-nostdin",
                    "-v",
                    "error",
                    "-protocol_whitelist",
                    "file,pipe",
                    "-format_whitelist",
                    DEMUXERS,
                    "-threads",
                    "2",
                    *(["-ss", f"{t:.6f}"] if t else []),
                    "-i",
                    str(path),
                    "-map",
                    f"0:{index}",
                    "-frames:v",
                    "1",
                    "-vf",
                    "scale=320:200:force_original_aspect_ratio=decrease",
                    "-c:v",
                    "mjpeg",
                    "-q:v",
                    "5",
                    "-threads",
                    "1",
                    "-f",
                    "image2pipe",
                    "pipe:1",
                ]
            )
        except (OSError, ValueError, subprocess.SubprocessError):
            continue
        if frame:
            frames.append(
                {
                    "time": t,
                    "jpeg": base64.b64encode(frame).decode("ascii"),
                }
            )
    return frames


def rotation_degrees(video):
    value = next(
        (
            item["rotation"]
            for item in video.get("side_data_list", [])
            if "rotation" in item
        ),
        video.get("tags", {}).get("rotate", 0),
    )
    # FFprobe stream tags are strings, including negative angles.
    try:
        degrees = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return degrees if math.isfinite(degrees) else None


def inspect_video(path, tools, info, *, previous=None):
    """Reuse completed stages of the same, still verified file revision."""
    old = previous or {}
    if old.get("stale") or old.get("signature") != signature(info):
        old = {}
    recipe = old.get("recipe", [])
    if len(recipe) != 4:
        recipe = [None] * 4
    media = (
        video_stream(old["probe"])
        if recipe[1] == tools.ffprobe and old.get("probe")
        else probe(path, tools)
    )
    if media is None:
        return None
    data, video = media
    fmt = data.get("format", {})
    tags = {**video.get("tags", {}), **fmt.get("tags", {})}
    date, source = created(tags)
    duration = number(fmt.get("duration")) or number(video.get("duration"))
    bitrate = number(fmt.get("bit_rate")) or number(video.get("bit_rate"))
    if not bitrate and duration:
        bitrate = round(8 * info.st_size / duration)
    formats = fmt.get("format_name", "").split(",")
    ext = path.suffix[1:].lower()
    name = ext if ext in formats else formats[0]
    frames = old.get("frames") if recipe[2] == tools.ffmpeg else None
    if not frames:
        frames = previews(path, video["index"], duration, tools)
    notes = []
    if not frames:
        notes.append("No preview frame could be decoded")
    extra = {}
    if tools.exiftool and recipe[3] == tools.exiftool and old.get("extra"):
        extra = old["extra"]
    elif tools.exiftool:
        try:
            extra = json.loads(
                run(
                    [
                        tools.exiftool,
                        "-j",
                        "-G1",
                        "-a",
                        "-s",
                        "-charset",
                        "filename=UTF8",
                        str(path),
                    ]
                )
            )[0]
        except (OSError, ValueError, IndexError, subprocess.SubprocessError):
            notes.append("ExifTool metadata unavailable")
    row = {
        "name": path.name,
        "path": str(path),
        "uri": path.as_uri(),
        "signature": signature(info),
        "format": name.upper(),
        "codec": video.get("codec_name"),
        "width": video.get("width"),
        "height": video.get("height"),
        "fps": number(video.get("avg_frame_rate"))
        or number(video.get("r_frame_rate")),
        "bitrate": bitrate,
        "size": info.st_size,
        "duration": duration,
        "created": date,
        "dateSource": source,
        "fileCreated": (
            timestamp(info.st_birthtime)
            if hasattr(info, "st_birthtime")
            else None
        ),
        "modified": timestamp(info.st_mtime),
        "rotation": rotation_degrees(video),
        "audio": [
            s
            for s in data.get("streams", [])
            if s.get("codec_type") == "audio"
        ],
        "md5": old.get("md5") or checksum(path),
        "frames": frames,
        "probe": data,
        "extra": extra,
        "filesystem": filesystem_metadata(path, info),
        "notes": notes,
    }
    if tools.exiftool and not extra:
        row["incomplete"] = True
    if row["rotation"] is not None and row["rotation"] % 180 == 90:
        row.update(displayWidth=row["height"], displayHeight=row["width"])
    else:
        row.update(displayWidth=row["width"], displayHeight=row["height"])
    if signature(path.stat()) != row["signature"]:
        raise OSError("File changed while scanning, retry with --amend")
    return row
