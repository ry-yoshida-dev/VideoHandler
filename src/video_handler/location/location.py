from dataclasses import dataclass


@dataclass(frozen=True)
class VideoLocation:
    """
    Where a video was recorded, as its container records it.

    Attributes
    ----------
    latitude : float
        Decimal degrees, north positive.
    longitude : float
        Decimal degrees, east positive.
    altitude_meter : float | None
        Height in meters, or None when not recorded.
    """

    latitude: float
    longitude: float
    altitude_meter: float | None
