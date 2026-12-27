from dataclasses import dataclass

from parameter_validator import ParameterValidator


@dataclass(frozen=True)
class VideoWriteParameters:
    """
    Output settings shared by every writer backend.

    Attributes
    ----------
    fps : float
        Frame rate of the encoded video.
    """

    fps: float = 30.0

    def __post_init__(self) -> None:
        """
        Validate the parameters.

        Raises
        ------
        TypeError
            If `fps` is not a number.
        ValueError
            If `fps` is not positive and finite.
        """
        ParameterValidator.require_finite_numbers(fps=self.fps)
        if self.fps <= 0:
            raise ValueError(f"fps must be positive, got {self.fps}")
