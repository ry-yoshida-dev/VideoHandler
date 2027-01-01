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


@pytest.mark.parametrize("text", ["+90+180/", "-90.0-180.0/"])
def test_the_edges_of_the_globe_are_points(text: str) -> None:
    parsed = Iso6709Parser.parse(text)

    assert (abs(parsed.latitude), abs(parsed.longitude)) == (90.0, 180.0)


@pytest.mark.parametrize("text", ["+90.1+000.0/", "-90.1+000.0/", "+00.0+180.1/", "+00.0-180.1/"])
def test_points_just_outside_the_globe_are_rejected(text: str) -> None:
    with pytest.raises(ValueError, match="outside the globe"):
        Iso6709Parser.parse(text)


def test_seconds_are_a_3600th_of_a_degree() -> None:
    location = Iso6709Parser.parse("+100036-1000018/")
    assert location.latitude == pytest.approx(10.01, abs=1e-9)
    assert location.longitude == pytest.approx(-100.005, abs=1e-9)


def large_box(kind: bytes, payload: bytes) -> bytes:
    return struct.pack(">I4sQ", 1, kind, len(payload) + 16) + payload


def open_ended_box(kind: bytes, payload: bytes) -> bytes:
    return struct.pack(">I4s", 0, kind) + payload


def user_location() -> bytes:
    encoded = TOKYO.encode()
    return box(b"\xa9xyz", struct.pack(">HH", len(encoded), 0) + encoded)


def test_reads_past_boxes_of_64_bit_size(tmp_path: Path) -> None:
    path = tmp_path / "large.mp4"
    movie = large_box(b"moov", large_box(b"free", bytes(3)) + large_box(b"udta", user_location()))
    path.write_bytes(large_box(b"mdat", bytes(5)) + movie)

    assert VideoLocationReader().read(path) == VideoLocation(35.6812, 139.7671, 12.5)


def test_reads_boxes_reaching_to_the_end(tmp_path: Path) -> None:
    path = tmp_path / "open.mp4"
    movie = open_ended_box(b"moov", box(b"free", b"") + open_ended_box(b"udta", user_location()))
    path.write_bytes(box(b"ftyp", b"qt  ") + movie)

    assert VideoLocationReader().read(path) == VideoLocation(35.6812, 139.7671, 12.5)


def test_an_oversized_movie_box_is_not_loaded(tmp_path: Path) -> None:
    path = tmp_path / "oversized.mp4"
    path.write_bytes(struct.pack(">I4s", (16 << 20) + 9, b"moov") + box(b"udta", user_location()))

    assert VideoLocationReader().read(path) is None


def quicktime_metadata(keys: bytes, items: bytes, prefix: bytes = b"") -> bytes:
    return box(b"meta", prefix + box(b"hdlr", bytes(24)) + box(b"keys", keys) + box(b"ilst", items))


def key_table(*names: bytes) -> bytes:
    entries = b"".join(struct.pack(">I4s", len(name) + 8, b"mdta") + name for name in names)
    return struct.pack(">II", 0, len(names)) + entries


def item(index: int, text: str) -> bytes:
    data = box(b"data", struct.pack(">II", 1, 0) + text.encode())
    return box(struct.pack(">I", index), data)


LOCATION_KEY: bytes = b"com.apple.quicktime.location.ISO6709"


def test_reads_metadata_with_version_and_flags(tmp_path: Path) -> None:
    metadata = quicktime_metadata(key_table(LOCATION_KEY), item(1, TOKYO), prefix=bytes(4))
    path = write_video(tmp_path / "iso.mp4", box(b"moov", metadata))

    assert VideoLocationReader().read(path) == VideoLocation(35.6812, 139.7671, 12.5)


@pytest.mark.parametrize(
    ("keys", "items"),
    [
        (key_table(LOCATION_KEY), item(1, "nowhere")),
        (key_table(LOCATION_KEY), item(2, "+10+020/")),
        (key_table(LOCATION_KEY), box(struct.pack(">I", 1), box(b"data", bytes(4)))),
        (key_table(b"com.apple.quicktime.make"), item(1, "+10+020/")),
        (struct.pack(">II", 0, 9) + key_table(b"make")[8:], item(1, "+10+020/")),
        (struct.pack(">III4s", 0, 2, 7, b"mdta") + bytes(8), item(1, "+10+020/")),
        (bytes(4), item(1, "+10+020/")),
    ],
    ids=["text", "no item", "short data", "no key", "missing keys", "broken key", "short keys"],
)
def test_unusable_metadata_leaves_the_user_data_location(
    tmp_path: Path, keys: bytes, items: bytes
) -> None:
    movie = box(b"moov", quicktime_metadata(keys, items) + box(b"udta", user_location()))
    path = write_video(tmp_path / "both.mp4", movie)

    assert VideoLocationReader().read(path) == VideoLocation(35.6812, 139.7671, 12.5)


def test_metadata_comes_before_user_data(tmp_path: Path) -> None:
    metadata = quicktime_metadata(key_table(LOCATION_KEY), item(1, "+10+020/"))
    path = write_video(
        tmp_path / "both.mp4", box(b"moov", box(b"udta", user_location()) + metadata)
    )

    assert VideoLocationReader().read(path) == VideoLocation(10.0, 20.0, None)


def test_reads_the_name_sign_and_altitude_of_3gpp_location_information(tmp_path: Path) -> None:
    point = struct.pack(">iii", round(-70.5 * 65536), round(-33.25 * 65536), round(520.5 * 65536))
    loci = box(
        b"loci", bytes(4) + b"\x15\xc7" + b"Santiago\x00" + b"\x01" + point + b"earth\x00\x00"
    )
    path = write_video(tmp_path / "named.mp4", box(b"moov", box(b"udta", loci)))

    assert VideoLocationReader().read(path) == VideoLocation(-33.25, -70.5, 520.5)


@pytest.mark.parametrize(
    "payload", [bytes(6) + b"name", bytes(4) + b"\x15\xc7" + b"\x00\x00" + bytes(11), b""]
)
def test_reads_no_location_from_truncated_3gpp_information(tmp_path: Path, payload: bytes) -> None:
    path = write_video(tmp_path / "short.mp4", box(b"moov", box(b"udta", box(b"loci", payload))))

    assert VideoLocationReader().read(path) is None


def test_missing_video_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        VideoLocationReader().read(tmp_path / "missing.mp4")
