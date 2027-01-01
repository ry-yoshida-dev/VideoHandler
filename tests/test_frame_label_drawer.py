import numpy as np
import pytest

from video_handler.writer.backends.opencv.frame_label_drawer import FrameLabelDrawer


def test_numbers_advance_by_the_step() -> None:
    frame = np.full((60, 200, 3), 90, dtype=np.uint8)
    drawer = FrameLabelDrawer(start=5, step=10)
    first, second = drawer.draw(frame), drawer.draw(frame)
    assert (frame == 90).all()
    np.testing.assert_array_equal(first, FrameLabelDrawer(start=5, step=1).draw(frame))
    np.testing.assert_array_equal(second, FrameLabelDrawer(start=15, step=1).draw(frame))
    assert not np.array_equal(first, second)


def test_label_is_written_in_white_near_the_top_left_corner() -> None:
    frame = np.full((120, 300, 3), 90, dtype=np.uint8)
    labeled = FrameLabelDrawer(start=0, step=1).draw(frame)
    assert labeled.max() == 255
    np.testing.assert_array_equal(labeled[60:], frame[60:])
    np.testing.assert_array_equal(labeled[:, 200:], frame[:, 200:])


@pytest.mark.parametrize("level", [0, 128, 255])
def test_label_is_readable_on_any_background(level: int) -> None:
    labeled = FrameLabelDrawer(start=0, step=1).draw(np.full((60, 200, 3), level, dtype=np.uint8))
    is_white = (labeled == 255).all(axis=2)
    is_black = (labeled == 0).all(axis=2)
    assert is_white.sum() > 200
    assert is_black.sum() > 200
