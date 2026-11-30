import struct
from pathlib import Path

import pytest

from video_handler import Iso6709Parser, VideoLocation, VideoLocationReader

TOKYO: str = "+35.6812+139.7671+012.500/"


def box(kind: bytes, payload: bytes) -> bytes:
    return struct.pack(">I", len(payload) + 8) + kind + payload


def user_data_movie(text: str) -> bytes:
    encoded = text.encode()
    location = box(b"\xa9xyz", struct.pack(">HH", len(encoded), 0x15C7) + encoded)
    return box(b"moov", box(b"udta", location))


def location_information_movie(latitude: float, longitude: float) -> bytes:
    fixed = struct.pack(">iii", round(longitude * 65536), round(latitude * 65536), 0)
    loci = box(
        b"loci", bytes(4) + struct.pack(">H", 0x15C7) + b"\x00" + b"\x00" + fixed + b"earth\x00\x00"
    )
    return box(b"moov", box(b"udta", loci))


def metadata_movie(text: str, is_in_user_data: bool) -> bytes:
    other_key = b"com.apple.quicktime.make"
    location_key = b"com.apple.quicktime.location.ISO6709"
    keys = box(
        b"keys",
        struct.pack(">II", 0, 2)
        + struct.pack(">I4s", len(other_key) + 8, b"mdta")
        + other_key
        + struct.pack(">I4s", len(location_key) + 8, b"mdta")
        + location_key,
    )
    data = box(b"data", struct.pack(">II", 1, 0) + text.encode())
    items = box(
        b"ilst",
        box(struct.pack(">I", 1), box(b"data", struct.pack(">II", 1, 0) + b"Apple"))
        + box(struct.pack(">I", 2), data),
    )
    handler = box(b"hdlr", bytes(8) + b"mdta" + bytes(12))
    metadata = box(b"meta", handler + keys + items)
    return box(b"moov", box(b"udta", metadata) if is_in_user_data else metadata)


def write_video(path: Path, movie: bytes, is_movie_last: bool = False) -> Path:
    file_type = box(b"ftyp", b"qt  " + bytes(4))
    media = box(b"mdat", bytes(64))
    path.write_bytes(file_type + (media + movie if is_movie_last else movie + media))
    return path


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (TOKYO, VideoLocation(35.6812, 139.7671, 12.5)),
        ("-33.8688+151.2093/", VideoLocation(-33.8688, 151.2093, None)),
        ("+3540.872+13946.026/", VideoLocation(35 + 40.872 / 60, 139 + 46.026 / 60, None)),
        (
            "+354052.3+1394601.6CRSWGS_84/",
            VideoLocation(35 + 40 / 60 + 52.3 / 3600, 139 + 46 / 60 + 1.6 / 3600, None),
        ),
    ],
)
def test_parses_iso6709_points(text: str, expected: VideoLocation) -> None:
    parsed = Iso6709Parser.parse(text)

    assert parsed.latitude == pytest.approx(expected.latitude)
    assert parsed.longitude == pytest.approx(expected.longitude)
    assert parsed.altitude_meter == expected.altitude_meter


@pytest.mark.parametrize("text", ["", "35.6+139.7/", "+95.0+139.7/", "+35.6+190.0/", "+356+139.7/"])
def test_rejects_malformed_points(text: str) -> None:
    with pytest.raises(ValueError):
        Iso6709Parser.parse(text)


def test_reads_the_user_data_location(tmp_path: Path) -> None:
    path = write_video(tmp_path / "android.mp4", user_data_movie(TOKYO), is_movie_last=True)

    assert VideoLocationReader().read(path) == VideoLocation(35.6812, 139.7671, 12.5)


def test_reads_the_location_from_any_user_data_box(tmp_path: Path) -> None:
    encoded = TOKYO.encode()
    location = box(b"\xa9xyz", struct.pack(">HH", len(encoded), 0) + encoded)
    movie = box(b"moov", box(b"udta", box(b"\xa9too", b"Lavf")) + box(b"udta", location))

    assert VideoLocationReader().read(write_video(tmp_path / "two.mp4", movie)) is not None


@pytest.mark.parametrize("is_in_user_data", [False, True])
def test_reads_the_quicktime_metadata_location(tmp_path: Path, is_in_user_data: bool) -> None:
    path = write_video(
        tmp_path / "iphone.mov", metadata_movie("+35.6812+139.7671/", is_in_user_data)
    )

    assert VideoLocationReader().read(path) == VideoLocation(35.6812, 139.7671, None)


def test_reads_the_3gpp_location_information(tmp_path: Path) -> None:
    path = write_video(tmp_path / "ffmpeg.mp4", location_information_movie(35.6812, 139.7671))

    location = VideoLocationReader().read(path)

    assert location is not None
    assert location.latitude == pytest.approx(35.6812, abs=1e-4)
    assert location.longitude == pytest.approx(139.7671, abs=1e-4)


def test_reads_no_location_from_videos_without_one(tmp_path: Path, sample_video_path: Path) -> None:
    reader = VideoLocationReader()

    assert reader.read(sample_video_path) is None
    assert reader.read(write_video(tmp_path / "broken.mp4", user_data_movie("somewhere"))) is None
    assert reader.read(write_video(tmp_path / "empty.mp4", b"")) is None


@pytest.mark.parametrize(
    "content",
    [
        struct.pack(">I4s", 1, b"ftyp") + bytes(2),
        box(b"moov", struct.pack(">I4s", 1, b"udta") + bytes(4)),
    ],
    ids=["file", "movie"],
)
def test_reads_no_location_from_truncated_large_size_boxes(tmp_path: Path, content: bytes) -> None:
    path = tmp_path / "truncated.mp4"
    path.write_bytes(content)

    assert VideoLocationReader().read(path) is None
