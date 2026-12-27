from enum import Enum


class SeekMode(Enum):
    """
    How a reader finds a frame by its index.

    Attributes
    ----------
    EXACT
        Always return the frame that iterating from the start would give. The
        file is scanned once, without decoding it: by OpenCV readers when they
        first seek, by torchcodec readers when they open the file.
    APPROXIMATE
        Compute the position from the average frame rate, without a scan. Fast to
        start on large files, but it can return a neighboring frame, or one far
        away when the frame rate varies.
    """

    EXACT = "exact"
    APPROXIMATE = "approximate"
