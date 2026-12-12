# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Trent Nelson

from pathlib import Path

import pytest

from sneeze.tpn.video_upscale import runner


def test_live_applies_only_to_turbo(tmp_path):
    source = tmp_path / "input.mp4"
    source.touch()
    jobs = runner.plan([source], {"model": "all", "live": True})
    assert [job.settings.get("live") for job in jobs] == ["1", None, None]
    assert "live" not in runner.plan([source], {})[0].settings
    for model in ("ltx", "seedvr2"):
        with pytest.raises(ValueError, match="--live requires Turbo"):
            runner.plan([source], {"model": model, "live": True})


def test_growing_video_at_final_path_until_verified(tmp_path):
    destination = tmp_path / "result.mp4"
    messages = []
    with runner.staged_output(
        destination, False, messages.append
    ) as verified:
        encoded = verified.with_name("live.mp4")
        assert destination.samefile(encoded)
        assert str(destination) in messages[-1]
        encoded.write_bytes(b"initial fragment")
        with destination.open("rb") as player, encoded.open("ab") as writer:
            assert player.read() == b"initial fragment"
            writer.write(b"next fragment")
            writer.flush()
            assert player.read() == b"next fragment"
        verified.write_bytes(b"verified video with audio")
    assert destination.read_bytes() == b"verified video with audio"
    assert list(tmp_path.iterdir()) == [destination]


@pytest.mark.parametrize("force", [False, True])
def test_interruption_cleans_live_output_and_preserves_old_video(
    tmp_path, force
):
    destination = tmp_path / "result.mp4"
    if force:
        destination.write_bytes(b"previous render")
    with (
        pytest.raises(KeyboardInterrupt),
        runner.staged_output(destination, force, lambda _: None) as verified,
    ):
        verified.with_name("live.mp4").write_bytes(b"unfinished")
        if force:
            assert destination.read_bytes() == b"previous render"
        else:
            assert destination.read_bytes() == b"unfinished"
        raise KeyboardInterrupt
    if force:
        assert destination.read_bytes() == b"previous render"
        assert list(tmp_path.iterdir()) == [destination]
    else:
        assert list(tmp_path.iterdir()) == []


def test_existing_result_has_a_reported_live_sibling(tmp_path):
    destination = tmp_path / "result.mp4"
    destination.write_bytes(b"previous render")
    messages = []
    with runner.staged_output(destination, True, messages.append) as verified:
        preview = Path(messages[-1].rsplit(": ", 1)[1])
        assert preview.parent == destination.parent
        assert destination.read_bytes() == b"previous render"
        assert preview.samefile(verified.with_name("live.mp4"))
        verified.write_bytes(b"verified render")
    assert not preview.exists()
    assert destination.read_bytes() == b"verified render"


@pytest.mark.parametrize("force", [False, True])
@pytest.mark.parametrize("recreate", [False, True])
def test_external_replacement_survives_a_live_render(
    tmp_path, force, recreate
):
    destination = tmp_path / "result.mp4"
    if force:
        destination.write_bytes(b"previous render")
    with (
        pytest.raises(
            RuntimeError, match="Output changed during render"
        ) as error,
        runner.staged_output(destination, force, lambda _: None) as verified,
    ):
        if recreate:
            destination.unlink()
            destination.write_bytes(b"user replacement")
        else:
            other = tmp_path / "new.mp4"
            other.write_bytes(b"user replacement")
            other.replace(destination)
        verified.write_bytes(b"completed render")
    assert destination.read_bytes() == b"user replacement"
    assert f"Verified output MP4: {verified}" in str(error.value)
    assert verified.read_bytes() == b"completed render"
    assert set(tmp_path.iterdir()) == {destination, verified.parent}
