import numpy as np
from numpy.typing import NDArray

# Largest distance from a frame's time, relative to the smallest gap, still taken as that frame.
MATCH_TOLERANCE: float = 0.25


class FrameTimeline:
    """
    Presentation time of every frame, telling which frame a decoded time belongs to.

    Attributes
    ----------
    milliseconds : NDArray[np.float64]
        Time of each frame in display order, strictly ascending.
    """

    def __init__(self, milliseconds: NDArray[np.float64]) -> None:
        """
        Hold the times.

        Parameters
        ----------
        milliseconds : NDArray[np.float64]
            Time of each frame, strictly ascending, at least two.

        Raises
        ------
        ValueError
            If there are fewer than two times or they do not ascend.
        """
        if not self.is_ascending(milliseconds):
            raise ValueError("milliseconds must hold at least two strictly ascending times")
        self.milliseconds: NDArray[np.float64] = milliseconds
        self._tolerance: float = float(np.diff(milliseconds).min()) * MATCH_TOLERANCE

    @staticmethod
    def is_ascending(milliseconds: NDArray[np.float64]) -> bool:
        """
        Return whether times can tell frames apart.

        Parameters
        ----------
        milliseconds : NDArray[np.float64]
            Candidate times.

        Returns
        -------
        bool
            True for at least two finite, strictly ascending times.
        """
        return (
            milliseconds.size >= 2
            and bool(np.isfinite(milliseconds).all())
            and bool((np.diff(milliseconds) > 0).all())
        )

    @property
    def frame_count(self) -> int:
        """
        Return the number of frames.

        Returns
        -------
        int
            Number of times held.
        """
        return int(self.milliseconds.size)

    @property
    def seconds(self) -> NDArray[np.float64]:
        """
        Return when each frame is shown, counted from the first frame.

        Returns
        -------
        NDArray[np.float64]
            Seconds of each frame, the first being 0.
        """
        seconds: NDArray[np.float64] = (self.milliseconds - self.milliseconds[0]) / 1000
        return seconds

    @property
    def is_uniform(self) -> bool:
        """
        Return whether every frame lies on a constant frame rate, up to rounding.

        Returns
        -------
        bool
            True when no time strays from the constant rate by a quarter frame.
        """
        first = self.milliseconds[0]
        interval = (self.milliseconds[-1] - first) / (self.frame_count - 1)
        constant = first + interval * np.arange(self.frame_count)
        return bool(np.abs(self.milliseconds - constant).max() < interval * MATCH_TOLERANCE)

    def index_at(self, millisecond: float) -> int | None:
        """
        Return the frame shown from a time on.

        Parameters
        ----------
        millisecond : float
            Time a decoder reports for a frame.

        Returns
        -------
        int | None
            Index of the frame, or None when no frame has that time.
        """
        following = int(np.searchsorted(self.milliseconds, millisecond))
        candidates = range(max(0, following - 1), min(self.frame_count, following + 1))
        nearest = min(candidates, key=lambda index: abs(self.milliseconds[index] - millisecond))
        is_match = abs(self.milliseconds[nearest] - millisecond) <= self._tolerance
        return nearest if is_match else None
