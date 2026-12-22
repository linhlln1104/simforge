"""Offline video export and synchronized replay, without training or model files."""

import cv2
import numpy as np
import pytest
from PIL import Image

from core.video import write_gif, write_video
from simforge.elevator_dispatch.render import HEIGHT, WIDTH, frames


def test_video_and_gif_are_in_order(tmp_path):
    def samples():
        for bgr in ((0, 0, 255), (0, 255, 0), (255, 0, 0)):
            # A strided view is a valid BGR source.
            yield np.full((32, 96, 3), bgr, np.uint8)[:, ::2]

    movie = tmp_path / "nested" / "clip.mp4"
    assert write_video(movie, samples(), fps=8) == 3
    cap = cv2.VideoCapture(str(movie))
    try:
        assert cap.get(cv2.CAP_PROP_FPS) == pytest.approx(8)
        for channel in (2, 1, 0):
            ok, frame = cap.read()
            assert ok and frame.shape == (32, 48, 3)
            assert frame[16, 24, channel] > 225
        assert not cap.read()[0]
    finally:
        cap.release()
    preview = tmp_path / "preview.gif"
    write_gif(preview, movie, width=24, max_frames=2)
    with Image.open(preview) as image:
        assert image.n_frames == 2 and image.size == (24, 16)
        assert image.convert("RGB").getpixel((12, 8))[0] > 225
        image.seek(1)
        assert image.convert("RGB").getpixel((12, 8))[2] > 225


def test_reject_invalid_frames_without_overwriting(tmp_path):
    movie = tmp_path / "clip.mp4"
    movie.write_bytes(b"previous output")
    frame = np.zeros((32, 48, 3), dtype=np.uint8)
    for source in ([], [frame[:-1]], [frame[:, :, 0]], [frame, frame[2:]]):
        with pytest.raises(ValueError):
            write_video(movie, source)
    with pytest.raises(ValueError):
        write_video(movie, [frame], fps=0)
    assert movie.read_bytes() == b"previous output"


def test_hold_finished_side_until_both_finish():
    parked = [(0, 1, 0, False, []), (7, -1, 0, False, [])]
    left = [(0, parked, 1, 0, 0, 1, [])]
    right = [
        (0, parked, 0, 1, 1, 1, [(0, 1)]),
        (1, [(0, 1, 1, True, []), parked[1]], 0, 0, 1, 1, []),
        (2, parked, 1, 0, 1, 1, []),
    ]
    rendered = list(frames(left, right, seed=11, case=1, group="down", opponent="Pickup ETA"))
    assert len(rendered) == len(right)
    assert all(f.shape == (HEIGHT, WIDTH, 3) and f.dtype == np.uint8 for f in rendered)
    # Compare the buildings below the changing clock.
    region = slice(100, HEIGHT - 200)
    assert np.array_equal(rendered[0][region, : WIDTH // 2], rendered[1][region, : WIDTH // 2])
    assert not np.array_equal(rendered[0][region, WIDTH // 2 :], rendered[1][region, WIDTH // 2 :])
