# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Trent Nelson

from decimal import Decimal

import pytest

from sneeze.tpn.video_upscale.segment_keyframe import preceding_keyframe


class Probe:
    source = "example.mkv"

    def __init__(self, *windows):
        self.windows = iter(windows)
        self.intervals = []

    def run(self, tool, args, *, on_line):
        assert tool == "ffprobe"
        self.intervals.append(args[args.index("-read_intervals") + 1])
        for record in next(self.windows):
            on_line(record)


def test_seek_uses_absolute_clock_and_key_presentation_time():
    # The container origin is 10s. At +1.9s the keyframe with DTS 11.5
    # and PTS 12 is still in the future; the previous keyframe wins.
    window = [
        "pts=20|dts=18|duration=1|flags=K__",
        "pts=23|dts=21|duration=1|flags=___",
        "pts=24|dts=23|duration=1|flags=K__",
    ]
    media = {"time_base": "1/2", "start_pts": 20}
    probe = Probe(window, window)
    assert preceding_keyframe(probe, "1.9", media, {"start_time": "10"}) == 0
    assert preceding_keyframe(probe, "2", media, {"start_time": "10"}) == 2
    assert probe.intervals == ["11.9%+#128", "12%+#128"]


def test_back_up_if_index_lands_on_a_later_keyframe():
    later = ["pts=8|dts=6|duration=1|flags=K__"]
    probe = Probe(later, ["pts=4|dts=2|duration=1|flags=K__", *later])
    assert preceding_keyframe(probe, "3.5", {"time_base": "1/2"}, {}) == 2
    assert probe.intervals == ["3.5%+#128", "2.5%+#128"]


def test_rounding_does_not_hide_first_keyframe():
    media = {"time_base": "1/3", "start_pts": 2}
    probe = Probe(["pts=2|dts=2|duration=1|flags=K__"])
    assert (
        preceding_keyframe(probe, "0", media, {"start_time": "0.666667"}) == 0
    )


def test_unknown_video_duration_and_audio_tail():
    media = {"time_base": "1/2"}
    packets = [
        "pts=2|dts=2|duration=1|flags=K__",
        "pts=3|dts=3|duration=1|flags=___",
    ]
    assert preceding_keyframe(Probe(packets), "1.9", media, {}) == Decimal(1)
    with pytest.raises(ValueError, match="no video frames"):
        preceding_keyframe(Probe(packets), "2", media, {"duration": "4"})
