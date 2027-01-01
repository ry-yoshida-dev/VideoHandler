import numpy as np
import pytest

from video_handler.reader.frame_timeline import FrameTimeline


def timeline_of(*milliseconds: float) -> FrameTimeline:
    return FrameTimeline(np.array(milliseconds, dtype=np.float64))


class TestFrameTimeline:
    @pytest.mark.parametrize(
        "milliseconds", [(), (0.0,), (0.0, 0.0), (0.0, 20.0, 10.0), (0.0, float("nan"))]
    )
    def test_rejects_times_that_cannot_tell_frames_apart(
        self, milliseconds: tuple[float, ...]
    ) -> None:
        with pytest.raises(ValueError):
            timeline_of(*milliseconds)

    @pytest.mark.parametrize(
        ("millisecond", "expected"),
        [
            (89.0, None),
            (91.0, 0),
            (100.0, 0),
            (109.0, 0),
            (111.0, None),
            (131.0, 1),
            (290.0, 2),
            (309.0, 2),
            (311.0, None),
        ],
    )
    def test_a_time_matches_within_a_quarter_of_the_smallest_gap(
        self, millisecond: float, expected: int | None
    ) -> None:
        assert timeline_of(100.0, 140.0, 300.0).index_at(millisecond) == expected

    def test_seconds_count_from_the_first_frame(self) -> None:
        assert timeline_of(500.0, 750.0, 2500.0).seconds.tolist() == [0.0, 0.25, 2.0]

    def test_uniform_tolerates_rounding_but_not_another_rate(self) -> None:
        assert timeline_of(0.0, 33.0, 67.0, 100.0).is_uniform
        assert not timeline_of(0.0, 33.0, 67.0, 200.0).is_uniform
