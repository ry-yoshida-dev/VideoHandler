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
