# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0

"""Sneeze commands for local video upscaling, conversion and extraction."""

from sneeze.command import CommandError
from sneeze.commandinvariant import InvariantAwareCommand
from sneeze.invariant import (
    BoolInvariant,
    NonNegativeIntegerInvariant,
    PositiveIntegerInvariant,
    StringInvariant,
)


class UpscaleVideo(InvariantAwareCommand):
    """Upscale local videos with dense or sparse Turbo, SeedVR2 or LTX."""

    _usage_ = "%prog [options] INPUT [INPUT ...]"
    _description_ = (
        "Upscale the displayed dimensions of each CFR SDR input "
        "(default 2×). Choose --scale or --target-size to change them. "
        "The CPU decoder handles non-square pixels and quarter-turn "
        "rotation. Use 'sne prepare-video' for HDR or variable-rate "
        "input. Save an HEVC MP4 by default (NVENC P6, HQ, QP 20). "
        "For motion-propagated Turbo detail, use '-m sparse'. "
        "Use '-m all --compare' for an input/Turbo/SeedVR2/LTX preview."
    )
    _vargc_ = True
    _conf_ = False
    _log_level_ = False
    _verbose_ = True
    _quiet_ = True

    class ModelArg(StringInvariant):
        _arg = "-m/--model"
        _metavar = "MODEL"
        _help = (
            "turbo (default), sparse (sparse-turbo, motion-propagated "
            "Turbo detail), seedvr2 (standard 7B), or ltx (LTX-2.5 22B "
            "Refine Details). Choose 'both' for Turbo and SeedVR2, "
            "or 'all' for Turbo, SeedVR2 and LTX."
        )
        _mandatory = False

    class OutputArg(StringInvariant):
        _arg = "-o/--output"
        _metavar = "FILE"
        _help = (
            "Set the output MP4 path for a single render. If finalization "
            "fails, the error gives the path to the completed video."
        )
        _mandatory = False

    class OutputDirArg(StringInvariant):
        _arg = "--output-dir"
        _metavar = "DIR"
        _help = "Write all outputs here. Defaults to each input's directory."
        _mandatory = False

    class StartTimeArg(StringInvariant):
        _arg = "--start"
        _metavar = "TIME"
        _help = (
            "Start at the first frame at or after TIME (default 0). "
            "Use seconds, M:SS or H:MM:SS, optionally with fractional "
            "seconds, e.g. 90.5, 1:30.5 or 0:01:30.5."
        )
        _mandatory = False

    class EndTimeArg(StringInvariant):
        _arg = "--end"
        _metavar = "TIME"
        _help = (
            "Stop before TIME, measured from the start of the source video "
            "(default end of video). Accepts the same formats as --start."
        )
        _mandatory = False

    class ScaleArg(StringInvariant):
        _arg = "--scale"
        _metavar = "FACTOR"
        _help = (
            "Multiply both displayed dimensions by a positive decimal or "
            "fraction (e.g. 1.5 or 3/2, default 2). Scaled dimensions "
            "round to the nearest even pixel. Choose this or --target-size."
        )
        _mandatory = False

    class TargetSizeArg(StringInvariant):
        _arg = "--target-size"
        _metavar = "WIDTHxHEIGHT"
        _help = (
            "Set even output dimensions matching the input's display "
            "aspect ratio, e.g. 3840x2160. Use 3840xauto or autox2160 "
            "to calculate the other dimension to the nearest even pixel. "
            "Choose this or --scale."
        )
        _mandatory = False

    class CompareArg(BoolInvariant):
        _arg = "--compare"
        _help = (
            "Also save a labeled, downscaled side-by-side preview of each "
            "input and its selected model outputs."
        )
        _mandatory = False
        _default = None

    class LiveArg(BoolInvariant):
        _arg = "--live"
        _help = (
            "Watch Turbo's full-resolution output as it renders. Open the "
            "printed MP4 path after the first video fragment. Audio is "
            "added when the render finishes."
        )
        _mandatory = False
        _default = None

    class EncoderArg(StringInvariant):
        _arg = "--encoder"
        _metavar = "MODE"
        _help = (
            "auto (default), cpu, or nvenc. Auto prefers RTX NVENC for "
            "HEVC and AV1, falling back to software for unsupported "
            "sizes. For lossless, auto prefers NVENC for dense and sparse "
            "Turbo and CPU x264 for SeedVR2 and LTX."
        )
        _mandatory = False

    class CodecArg(StringInvariant):
        _arg = "--codec"
        _metavar = "CODEC"
        _help = (
            "Output video compression: hevc (H.265, default), av1, "
            "or lossless (H.264). All three support Turbo --live."
        )
        _mandatory = False

    class QpArg(NonNegativeIntegerInvariant):
        _arg = "--qp"
        _metavar = "N"
        _help = (
            "HEVC quantizer 0-51 or AV1 quantizer 1-63 (default 20). "
            "Lower values give higher quality and usually larger files. "
            "Choose --codec lossless for a lossless encode."
        )
        _mandatory = False

    class PresetArg(StringInvariant):
        _arg = "--preset"
        _metavar = "PRESET"
        _help = (
            "NVENC HEVC/AV1 preset, p1 (fastest) to p7 (slowest), "
            "default p6. All use HQ tuning."
        )
        _mandatory = False

    class DecoderArg(StringInvariant):
        _arg = "--decoder"
        _metavar = "MODE"
        _help = (
            "Input video decoder. Choose auto (default), cpu, or nvdec. "
            "Auto uses CPU. Turbo and SeedVR2 can use the codec GPU for "
            "8/10-bit 4:2:0 SDR AV1 with even stored dimensions, or "
            "tagged, upright, square-pixel limited-range "
            "BT.709 H.264 8-bit 4:2:0 with left chroma. Sparse and LTX "
            "use CPU decoding."
        )
        _mandatory = False

    class LookaheadArg(NonNegativeIntegerInvariant):
        _arg = "--lookahead"
        _metavar = "N"
        _help = (
            "Read 0–4 Turbo or SeedVR2 windows ahead. 0 reads on demand. "
            "One window is 16 frames for Turbo or --seed-chunk frames for "
            "SeedVR2. The defaults are 2 for Turbo and 0 for SeedVR2."
        )
        _mandatory = False

    class TurboLookaheadArg(NonNegativeIntegerInvariant):
        _arg = "--turbo-lookahead"
        _metavar = "N"
        _help = (
            "Override --lookahead for Turbo only (0–4 windows, default 2)."
        )
        _mandatory = False

    class SeedLookaheadArg(NonNegativeIntegerInvariant):
        _arg = "--seed-lookahead"
        _metavar = "N"
        _help = "Override --lookahead for SeedVR2 only (0–4 input chunks)."
        _mandatory = False

    class TurboInputArg(StringInvariant):
        _arg = "--turbo-input"
        _metavar = "MODE"
        _help = (
            "Prepare the next Turbo frame window during inference "
            "(prefetch, default), or read on demand (serial)."
        )
        _mandatory = False

    class TurboDecoderArg(StringInvariant):
        _arg = "--turbo-decoder"
        _metavar = "MODE"
        _help = "Turbo neural decoder arithmetic, fast (default) or exact."
        _mandatory = False

    class TurboMicrobatchArg(PositiveIntegerInvariant):
        _arg = "--turbo-microbatch"
        _metavar = "N"
        _help = "Turbo decoder microbatch size, 1, 2 (default), or 4."
        _mandatory = False

    class SeedBatchArg(PositiveIntegerInvariant):
        _arg = "--seed-batch"
        _metavar = "FRAMES"
        _help = "SeedVR2 temporal batch, 4n+1 frames (default 17)."
        _mandatory = False

    class SeedChunkArg(PositiveIntegerInvariant):
        _arg = "--seed-chunk"
        _metavar = "FRAMES"
        _help = "SeedVR2 outer chunk length (default 53)."
        _mandatory = False

    class SeedOverlapArg(NonNegativeIntegerInvariant):
        _arg = "--seed-overlap"
        _metavar = "FRAMES"
        _help = (
            "SeedVR2 overlap (default 4). Must be smaller than the batch "
            "and at most the chunk length."
        )
        _mandatory = False

    class SeedArg(NonNegativeIntegerInvariant):
        _arg = "--seed"
        _metavar = "N"
        _help = (
            "Model random seed (dense and sparse Turbo default 1, "
            "SeedVR2 and LTX default 42)."
        )
        _mandatory = False

    class LtxPromptArg(StringInvariant):
        _arg = "--ltx-prompt"
        _metavar = "TEXT"
        _help = (
            "Describe the scene for LTX. The default asks it to preserve "
            "the source and refine natural detail."
        )
        _mandatory = False

    class LtxStrengthArg(StringInvariant):
        _arg = "--ltx-strength"
        _metavar = "WEIGHT"
        _help = "LTX Refine Details adapter weight from 0 to 1 (default 1)."
        _mandatory = False

    class LtxVaeTileArg(PositiveIntegerInvariant):
        _arg = "--ltx-vae-tile"
        _metavar = "PIXELS"
        _help = "LTX VAE decode tile, 512, 1024, 1536 or 2048 px (default)."
        _mandatory = False

    class LtxChunkArg(PositiveIntegerInvariant):
        _arg = "--ltx-chunk"
        _metavar = "FRAMES"
        _help = "LTX chunk length, 8n+1 frames from 9 to 241 (default 241)."
        _mandatory = False

    class AudioArg(StringInvariant):
        _arg = "--audio"
        _metavar = "MODE"
        _help = "auto (copy with AAC fallback, default), copy, aac, or drop."
        _mandatory = False

    class DryRunArg(BoolInvariant):
        _arg = "--dry-run"
        _help = "Print the resolved jobs and settings without rendering."
        _mandatory = False
        _default = None

    class ForceArg(BoolInvariant):
        _arg = "-f/--force"
        _help = "Replace existing outputs after successful verification."
        _mandatory = False
        _default = None

    def run(self):
        try:
            from .runner import execute

            execute(self.args, self.options, self.ostream, self.estream)
        except KeyboardInterrupt:
            print(
                "\nVideo upscaling cancelled.", file=self.estream, flush=True
            )
            raise SystemExit(130) from None
        except (ValueError, OSError, RuntimeError) as exc:
            raise CommandError(str(exc)) from exc


class ExtractSegment(InvariantAwareCommand):
    """Extract a section of a local video into a new MP4 with FFmpeg."""

    _usage_ = "%prog [options] INPUT"
    _description_ = (
        "Write the first video stream (excluding cover art) and all audio "
        "tracks to an MP4. Choose --start, --end or both. For a one-minute "
        "clip beginning at 1:17, run 'sne extract-segment --start 1:17 "
        "--end +60 input.mp4'."
    )
    _argc_ = 1
    _conf_ = False
    _log_level_ = False

    class StartArg(StringInvariant):
        _arg = "--start"
        _metavar = "TIME"
        _help = (
            "Start at TIME on the playback clock (inclusive, default 0). "
            "Use seconds, M:SS or H:MM:SS, optionally with a fraction."
        )
        _mandatory = False

    class EndArg(StringInvariant):
        _arg = "--end"
        _metavar = "TIME|+DURATION"
        _help = (
            "Stop before TIME, or use +DURATION from the selected start "
            "(the actual keyframe in copy mode). Defaults to end of file."
        )
        _mandatory = False

    class OutputArg(StringInvariant):
        _arg = "-o/--output"
        _metavar = "FILE"
        _help = (
            "Write this MP4. By default the filename includes the range "
            "next to the input."
        )
        _mandatory = False

    class CodecArg(StringInvariant):
        _arg = "--codec"
        _metavar = "MODE"
        _help = (
            "h264 (default) or hevc for accurate cuts with AAC audio. "
            "copy is equivalent to --keyframe and requires MP4-compatible "
            "tracks. Reordered frames can extend playback past the end."
        )
        _mandatory = False

    class KeyframeArg(BoolInvariant):
        _arg = "--keyframe"
        _help = (
            "Copy video and audio without re-encoding, starting at the "
            "nearest visible keyframe at or before --start."
        )
        _mandatory = False
        _default = None

    class ForceArg(BoolInvariant):
        _arg = "-f/--force"
        _help = "Replace an existing output after the new segment succeeds."
        _mandatory = False
        _default = None

    def run(self):
        from .segment import extract_segment
        from .segment_options import relative_duration, segment_options

        try:
            extract_segment(
                *segment_options(self.args, self.options),
                self.ostream,
                duration=relative_duration(self.options.get("end")),
            )
        except KeyboardInterrupt:
            print("\nExtraction cancelled.", file=self.estream, flush=True)
            raise SystemExit(130) from None
        except (ValueError, OSError, RuntimeError) as exc:
            raise CommandError(str(exc)) from exc


class PrepareVideo(InvariantAwareCommand):
    """Convert a local video to an Afterglass-compatible H.264 MP4."""

    _usage_ = "%prog [options] INPUT"
    _description_ = (
        "Prepare an H.264 MP4 for Afterglass or 'sne uv --decoder nvdec'. "
        "Convert to progressive, square-pixel, limited-range BT.709 SDR "
        "at a constant rate up to 60 fps. Tone-map PQ/HLG and encode "
        "the first audio track as AAC. The whole file is used by default."
    )
    _argc_ = 1
    _conf_ = False
    _log_level_ = False

    class OutputArg(StringInvariant):
        _arg = "-o/--output"
        _metavar = "FILE"
        _help = (
            "Output MP4. Defaults to INPUT-compatible.mp4 beside the "
            "source, with the time range appended for a trimmed clip."
        )
        _mandatory = False

    class StartArg(StringInvariant):
        _arg = "--start"
        _metavar = "TIME"
        _help = "Start at seconds, M:SS or H:MM:SS (default 0)."
        _mandatory = False

    class EndArg(StringInvariant):
        _arg = "--end"
        _metavar = "TIME|+DURATION"
        _help = "Stop at this time, or after +DURATION (default EOF)."
        _mandatory = False

    class EncoderArg(StringInvariant):
        _arg = "--encoder"
        _metavar = "MODE"
        _help = (
            "auto (default) prefers NVENC with a software fallback. "
            "Choose nvenc to require the GPU or cpu to use libx264."
        )
        _mandatory = False

    class ForceArg(BoolInvariant):
        _arg = "-f/--force"
        _help = "Replace an existing output after successful verification."
        _mandatory = False
        _default = None

    def run(self):
        from .compatible import convert_compatible
        from .segment_options import segment_times, video_paths

        try:
            encoder = self.options.get("encoder") or "auto"
            if encoder not in ("auto", "cpu", "nvenc"):
                raise ValueError("--encoder must be auto, cpu or nvenc.")
            start, end = "0", None
            suffix = "-compatible"
            if any(self.options.get(k) is not None for k in ("start", "end")):
                start, end, _ = segment_times(
                    self.options.get("start"), self.options.get("end")
                )
                stop = f"{end}s" if end is not None else "end"
                suffix += f"-{start}s-{stop}"
            source, destination, force = video_paths(
                self.args[0], self.options, suffix
            )
            convert_compatible(
                source,
                destination,
                start,
                end,
                encoder,
                force,
                self.ostream,
                self.estream,
            )
        except KeyboardInterrupt:
            print("\nConversion cancelled.", file=self.estream, flush=True)
            raise SystemExit(130) from None
        except (ValueError, OSError, RuntimeError) as exc:
            raise CommandError(str(exc)) from exc
