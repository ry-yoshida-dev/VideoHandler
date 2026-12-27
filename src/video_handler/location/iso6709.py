import re
from typing import Final

from .location import VideoLocation

POINT_PATTERN: Final[re.Pattern[str]] = re.compile(
    r"^(?P<latitude>[+-]\d+(?:\.\d+)?)"
    r"(?P<longitude>[+-]\d+(?:\.\d+)?)"
    r"(?P<altitude>[+-]\d+(?:\.\d+)?)?"
    r"(?:CRS[^/]*)?/?$"
)
MINUTES_PER_DEGREE: Final[float] = 60.0
SECONDS_PER_DEGREE: Final[float] = 3600.0
MAXIMUM_LATITUDE: Final[float] = 90.0
MAXIMUM_LONGITUDE: Final[float] = 180.0


class Iso6709Parser:
    """
    Read a point written in ISO 6709, as video containers record where they were made.

    An example is `+35.6812+139.7671+012.345/`. Degrees may be written whole or as degrees and
    minutes (`+3540.87`) or degrees, minutes and seconds (`+354052.2`), told apart by the number
    of integer digits.
    """

    @classmethod
    def parse(cls, text: str) -> VideoLocation:
        """
        Read one point.

        Parameters
        ----------
        text : str
            The point, with or without the closing `/`.

        Returns
        -------
        VideoLocation
            The point.

        Raises
        ------
        ValueError
            If the text is not a point of ISO 6709, or lies outside the globe.
        """
        match = POINT_PATTERN.match(text.strip())
        if match is None:
            raise ValueError(f"Not a point of ISO 6709: {text!r}")
        latitude = cls._degrees(match.group("latitude"), degree_digits=2)
        longitude = cls._degrees(match.group("longitude"), degree_digits=3)
        if abs(latitude) > MAXIMUM_LATITUDE or abs(longitude) > MAXIMUM_LONGITUDE:
            raise ValueError(f"Point of ISO 6709 outside the globe: {text!r}")
        altitude = match.group("altitude")
        return VideoLocation(
            latitude=latitude,
            longitude=longitude,
            altitude_meter=None if altitude is None else float(altitude),
        )

    @staticmethod
    def _degrees(signed: str, degree_digits: int) -> float:
        sign = -1.0 if signed[0] == "-" else 1.0
        integer, _, fraction = signed[1:].partition(".")
        fraction_value = float(f"0.{fraction}") if fraction else 0.0
        if len(integer) == degree_digits:
            return sign * (int(integer) + fraction_value)
        if len(integer) == degree_digits + 2:
            minutes = int(integer[degree_digits:]) + fraction_value
            return sign * (int(integer[:degree_digits]) + minutes / MINUTES_PER_DEGREE)
        if len(integer) == degree_digits + 4:
            minutes = int(integer[degree_digits : degree_digits + 2])
            seconds = int(integer[degree_digits + 2 :]) + fraction_value
            return sign * (
                int(integer[:degree_digits])
                + minutes / MINUTES_PER_DEGREE
                + seconds / SECONDS_PER_DEGREE
            )
        raise ValueError(f"Not a coordinate of ISO 6709: {signed!r}")
