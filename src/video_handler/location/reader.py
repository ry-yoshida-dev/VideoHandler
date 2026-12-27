import struct
from collections.abc import Iterator
from pathlib import Path
from typing import BinaryIO, Final

from .iso6709 import Iso6709Parser
from .location import VideoLocation

HEADER_BYTES: Final[int] = 8
LARGE_SIZE_BYTES: Final[int] = 8
LARGE_SIZE_MARKER: Final[int] = 1
TO_END_MARKER: Final[int] = 0
FULL_BOX_HEADER_BYTES: Final[int] = 4
USER_DATA_STRING_HEADER_BYTES: Final[int] = 4
DATA_HEADER_BYTES: Final[int] = 8
KEY_ENTRY_HEADER_BYTES: Final[int] = 8
MAXIMUM_METADATA_BYTES: Final[int] = 16 * 1024 * 1024
LOCATION_KEY: Final[bytes] = b"com.apple.quicktime.location.ISO6709"
MOVIE: Final[bytes] = b"moov"
USER_DATA: Final[bytes] = b"udta"
METADATA: Final[bytes] = b"meta"
KEYS: Final[bytes] = b"keys"
ITEM_LIST: Final[bytes] = b"ilst"
DATA: Final[bytes] = b"data"
HANDLER: Final[bytes] = b"hdlr"
LOCATION_USER_DATA: Final[bytes] = b"\xa9xyz"
LOCATION_INFORMATION: Final[bytes] = b"loci"
LANGUAGE_BYTES: Final[int] = 2
ROLE_BYTES: Final[int] = 1
FIXED_POINT_BYTES: Final[int] = 4
FIXED_POINT_SCALE: Final[float] = 65536.0


class VideoLocationReader:
    """
    Read where a MP4 or QuickTime video was recorded from its movie box.

    The media data is neither read nor decoded. The first of these gives the location: the
    `com.apple.quicktime.location.ISO6709` item of the metadata, as iPhones write it; the `©xyz`
    user data, as Android phones and cameras write it, both a point of ISO 6709
    (`Iso6709Parser`); the 3GPP `loci` user data of fixed-point degrees, as ffmpeg writes in MP4.
    The metadata may sit in the movie box or in its user data.
    """

    def read(self, path: str | Path) -> VideoLocation | None:
        """
        Read the location of a video.

        Parameters
        ----------
        path : str | Path
            The video file.

        Returns
        -------
        VideoLocation | None
            Where it was recorded, or None when its container records no readable location,
            including files that are not MP4 or QuickTime.

        Raises
        ------
        FileNotFoundError
            If the file does not exist.
        """
        with Path(path).open("rb") as file:
            movie = self._find_movie(file)
        if movie is None:
            return None
        for text in (self._metadata_location(movie), self._user_data_location(movie)):
            if text is None:
                continue
            try:
                return Iso6709Parser.parse(text)
            except ValueError:
                continue
        return self._location_information(movie)

    def _find_movie(self, file: BinaryIO) -> bytes | None:
        file.seek(0, 2)
        end = file.tell()
        offset = 0
        while offset + HEADER_BYTES <= end:
            file.seek(offset)
            header = file.read(HEADER_BYTES)
            size, kind = struct.unpack(">I4s", header)
            header_size = HEADER_BYTES
            if size == LARGE_SIZE_MARKER:
                large_size = file.read(LARGE_SIZE_BYTES)
                if len(large_size) < LARGE_SIZE_BYTES:
                    return None
                (size,) = struct.unpack(">Q", large_size)
                header_size += LARGE_SIZE_BYTES
            elif size == TO_END_MARKER:
                size = end - offset
            if size < header_size:
                return None
            if kind == MOVIE:
                if size - header_size > MAXIMUM_METADATA_BYTES:
                    return None
                return file.read(size - header_size)
            offset += size
        return None

    @staticmethod
    def _boxes(payload: bytes) -> Iterator[tuple[bytes, bytes]]:
        offset = 0
        while offset + HEADER_BYTES <= len(payload):
            size, kind = struct.unpack_from(">I4s", payload, offset)
            header_size = HEADER_BYTES
            if size == LARGE_SIZE_MARKER:
                if offset + HEADER_BYTES + LARGE_SIZE_BYTES > len(payload):
                    return
                (size,) = struct.unpack_from(">Q", payload, offset + HEADER_BYTES)
                header_size += LARGE_SIZE_BYTES
            elif size == TO_END_MARKER:
                size = len(payload) - offset
            if size < header_size or offset + size > len(payload):
                return
            yield kind, payload[offset + header_size : offset + size]
            offset += size

    def _child(self, payload: bytes, kind: bytes) -> bytes | None:
        return next(iter(self._children(payload, kind)), None)

    def _children(self, payload: bytes, kind: bytes) -> list[bytes]:
        return [body for child, body in self._boxes(payload) if child == kind]

    def _in_user_data(self, movie: bytes, kind: bytes) -> bytes | None:
        return next(
            (
                found
                for user_data in self._children(movie, USER_DATA)
                if (found := self._child(user_data, kind)) is not None
            ),
            None,
        )

    def _metadata_location(self, movie: bytes) -> str | None:
        candidates = self._children(movie, METADATA) + [
            metadata
            for user_data in self._children(movie, USER_DATA)
            for metadata in self._children(user_data, METADATA)
        ]
        return next(
            (
                text
                for metadata in candidates
                if (text := self._metadata_item(metadata)) is not None
            ),
            None,
        )

    def _metadata_item(self, metadata: bytes) -> str | None:
        # QuickTime metadata boxes have no version and flags, while ISO ones do.
        if self._child(metadata, HANDLER) is None:
            metadata = metadata[FULL_BOX_HEADER_BYTES:]
        keys = self._child(metadata, KEYS)
        items = self._child(metadata, ITEM_LIST)
        if keys is None or items is None:
            return None
        index = self._key_index(keys)
        if index is None:
            return None
        item = next(
            (body for kind, body in self._boxes(items) if int.from_bytes(kind) == index), None
        )
        data = None if item is None else self._child(item, DATA)
        if data is None or len(data) < DATA_HEADER_BYTES:
            return None
        return data[DATA_HEADER_BYTES:].decode("utf-8", errors="replace")

    @staticmethod
    def _key_index(keys: bytes) -> int | None:
        if len(keys) < KEY_ENTRY_HEADER_BYTES:
            return None
        (count,) = struct.unpack_from(">I", keys, FULL_BOX_HEADER_BYTES)
        offset = KEY_ENTRY_HEADER_BYTES
        for index in range(1, count + 1):
            if offset + KEY_ENTRY_HEADER_BYTES > len(keys):
                return None
            (size,) = struct.unpack_from(">I", keys, offset)
            if size < KEY_ENTRY_HEADER_BYTES:
                return None
            if keys[offset + KEY_ENTRY_HEADER_BYTES : offset + size] == LOCATION_KEY:
                return index
            offset += size
        return None

    def _user_data_location(self, movie: bytes) -> str | None:
        location = self._in_user_data(movie, LOCATION_USER_DATA)
        if location is None or len(location) < USER_DATA_STRING_HEADER_BYTES:
            return None
        (length,) = struct.unpack_from(">H", location, 0)
        text = location[USER_DATA_STRING_HEADER_BYTES : USER_DATA_STRING_HEADER_BYTES + length]
        return text.decode("utf-8", errors="replace")

    def _location_information(self, movie: bytes) -> VideoLocation | None:
        body = self._in_user_data(movie, LOCATION_INFORMATION)
        if body is None:
            return None
        name_start = FULL_BOX_HEADER_BYTES + LANGUAGE_BYTES
        name_end = body.find(b"\x00", name_start)
        coordinates_start = name_end + 1 + ROLE_BYTES
        if name_end < 0 or coordinates_start + 3 * FIXED_POINT_BYTES > len(body):
            return None
        longitude, latitude, altitude = (
            value / FIXED_POINT_SCALE
            for value in struct.unpack_from(">iii", body, coordinates_start)
        )
        return VideoLocation(latitude=latitude, longitude=longitude, altitude_meter=altitude)
