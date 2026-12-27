from dataclasses import dataclass


@dataclass(frozen=True)
class VideoMetadata:
    """
    Stream properties of one video file.

    Attributes
    ----------
    frame_count : int
        Number of frames reported by the container. With OpenCV it is ``0``
        when unknown, and inaccurate for some files.
    fps : float
        Average frame rate; frames of a variable frame rate are not evenly spaced.
    width : int
        Frame width in pixels, after the rotation the container asks for.
    height : int
        Frame height in pixels, after the rotation the container asks for.
    """

    frame_count: int
    fps: float
    width: int
    height: int
