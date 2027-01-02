import pytest

from video_handler import IndexedFrame
from video_handler.reader.prefetch import PrefetchBuffer


class FailingSource:
    """Yield one frame, then fail to decode."""

    def __init__(self) -> None:
        self._is_started: bool = False
        self.is_released: bool = False

    @property
    def is_exhausted(self) -> bool:
        return False

    def next_frame(self) -> IndexedFrame[int] | None:
        if self._is_started:
            raise OSError("broken packet")
        self._is_started = True
        return IndexedFrame(frame_index=0, frame=0)

    def skip_frame(self) -> int | None:
        return None

    def release(self) -> None:
        self.is_released = True


def test_a_decoding_error_is_not_mistaken_for_the_end() -> None:
    source = FailingSource()
    buffer = PrefetchBuffer(source, queue_size=2)
    assert buffer.next_frame() is not None
    assert not buffer.is_exhausted
    with pytest.raises(RuntimeError) as raised:
        buffer.next_frame()
    assert isinstance(raised.value.__cause__, OSError)
    assert buffer.is_exhausted
    buffer.release()
    assert source.is_released


class CountingSource:
    """Yield the frames 0, 10, 20, ... without end, or up to a count."""

    def __init__(self, frame_count: int | None) -> None:
        self._frame_count: int | None = frame_count
        self.produced_count: int = 0
        self.is_released: bool = False

    @property
    def is_exhausted(self) -> bool:
        return self.produced_count == self._frame_count

    def next_frame(self) -> IndexedFrame[int] | None:
        if self.is_exhausted:
            return None
        index = self.produced_count
        self.produced_count += 1
        return IndexedFrame(frame_index=index, frame=index * 10)

    def skip_frame(self) -> int | None:
        item = self.next_frame()
        return None if item is None else item.frame_index

    def release(self) -> None:
        self.is_released = True


def test_frames_and_skips_keep_their_order_until_the_end() -> None:
    buffer = PrefetchBuffer(CountingSource(frame_count=4), queue_size=1)
    assert buffer.next_frame() == IndexedFrame(0, 0)
    assert buffer.skip_frame() == 1
    assert buffer.next_frame() == IndexedFrame(2, 20)
    assert not buffer.is_exhausted
    assert buffer.skip_frame() == 3
    assert buffer.is_exhausted
    assert buffer.skip_frame() is None
    assert buffer.next_frame() is None
    buffer.release()


def test_release_stops_a_producer_waiting_for_room() -> None:
    source = CountingSource(frame_count=None)
    buffer = PrefetchBuffer(source, queue_size=2)
    assert buffer.next_frame() == IndexedFrame(0, 0)
    buffer.release()
    produced_count = source.produced_count
    assert source.is_released
    assert buffer.is_exhausted
    assert buffer.next_frame() is None
    assert source.produced_count == produced_count


def test_rejects_a_queue_without_room() -> None:
    with pytest.raises(ValueError):
        PrefetchBuffer(CountingSource(frame_count=1), queue_size=0)
