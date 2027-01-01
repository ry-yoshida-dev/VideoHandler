import numpy as np
import pytest

from video_handler import VideoCombinatorParameters
from video_handler.combinator.grid_composer import GridComposer
from video_handler.combinator.letterbox import LetterboxResizer
from video_handler.types import BGRFrame

PADDING: tuple[int, int, int] = (1, 2, 3)
PARAMETERS = VideoCombinatorParameters(rows=2, cell_height=4, cell_width=6, padding_color=PADDING)


def uniform(height: int, width: int, level: int) -> BGRFrame:
    return np.full((height, width, 3), level, dtype=np.uint8)


class TestGridComposer:
    def test_cells_are_filled_row_by_row(self) -> None:
        composer = GridComposer(5, PARAMETERS)
        assert (composer.rows, composer.columns) == (2, 3)
        frames: list[BGRFrame | None] = [uniform(4, 6, 10 * index) for index in range(1, 6)]
        frames[1] = None
        canvas = composer.compose(frames)
        assert canvas.shape == (8, 18, 3)
        cells = [canvas[y : y + 4, x : x + 6] for y in (0, 4) for x in (0, 6, 12)]
        for cell, color in zip(cells, (10, PADDING, 30, 40, 50, PADDING), strict=True):
            np.testing.assert_array_equal(cell, np.full((4, 6, 3), color))

    @pytest.mark.parametrize(("cell_count", "columns"), [(1, 1), (2, 1), (3, 2), (4, 2)])
    def test_columns_hold_every_input(self, cell_count: int, columns: int) -> None:
        assert GridComposer(cell_count, PARAMETERS).columns == columns

    def test_rejects_wrong_counts(self) -> None:
        with pytest.raises(ValueError, match="cell_count"):
            GridComposer(0, PARAMETERS)
        with pytest.raises(ValueError, match="Expected 2 frames"):
            GridComposer(2, PARAMETERS).compose([None])


class TestLetterboxResizer:
    @pytest.mark.parametrize(
        ("source", "rows", "columns"),
        [
            ((20, 40), slice(5, 15), slice(0, 20)),
            ((40, 20), slice(0, 20), slice(5, 15)),
            ((5, 10), slice(5, 15), slice(0, 20)),
        ],
        ids=["wide", "tall", "enlarged"],
    )
    def test_frame_is_centered_on_padding(
        self, source: tuple[int, int], rows: slice, columns: slice
    ) -> None:
        resized = LetterboxResizer(20, 20, PADDING).resize(uniform(*source, 200))
        expected = np.full((20, 20, 3), PADDING, dtype=np.uint8)
        expected[rows, columns] = 200
        np.testing.assert_array_equal(resized, expected)

    @pytest.mark.parametrize("source", [(1, 1000), (1000, 1)])
    def test_an_extreme_ratio_keeps_one_pixel(self, source: tuple[int, int]) -> None:
        resized = LetterboxResizer(10, 10, (0, 0, 0)).resize(uniform(*source, 200))
        assert (resized == 200).all(axis=2).sum() == 10
