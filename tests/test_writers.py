from pathlib import Path

import numpy as np
import pytest
import torch
from torch_modules import Device

from video_handler import (
    FrameConverter,
    OpenCVVideoWriter,
    OpenCVWriteOptions,
    TorchCodecVideoWriter,
    TorchCodecWriteOptions,
    VideoBackend,
    VideoCodec,
    VideoFrameWriter,
    VideoWriteParameters,
    VideoWriterFactory,
)

from .conftest import build_factory, decode_frame_index, encode_frame_index, output_path_in

WRITTEN_FRAME_COUNT: int = 12


def cpu_writer_factory(backend: VideoBackend) -> VideoWriterFactory:
    return VideoWriterFactory(
        backend=backend, torchcodec_options=TorchCodecWriteOptions(device=Device.CPU)
    )


class TestWriters:
    def test_opencv_writer_round_trip(self, tmp_path: Path, backend: VideoBackend) -> None:
        output_path = output_path_in(tmp_path, "opencv.mp4")
        with OpenCVVideoWriter(output_path, VideoWriteParameters(fps=15.0)) as writer:
            for frame_index in range(WRITTEN_FRAME_COUNT):
                writer.write(encode_frame_index(frame_index))
            assert writer.written_frame_count == WRITTEN_FRAME_COUNT
        with build_factory(backend).build(output_path) as reader:
            assert reader.metadata.fps == pytest.approx(15.0)
            assert [decode_frame_index(frame) for frame in reader] == list(
                range(WRITTEN_FRAME_COUNT)
            )

    def test_torchcodec_writer_round_trip(self, tmp_path: Path, backend: VideoBackend) -> None:
        output_path = output_path_in(tmp_path, "torchcodec.mp4")
        options = TorchCodecWriteOptions(device=Device.CPU, crf=0, batch_size=5)
        with TorchCodecVideoWriter(output_path, VideoWriteParameters(fps=15.0), options) as writer:
            for frame_index in range(WRITTEN_FRAME_COUNT):
                writer.write(FrameConverter.bgr_to_rgb_tensor(encode_frame_index(frame_index)))
        with build_factory(backend).build(output_path) as reader:
            assert reader.metadata.frame_count == WRITTEN_FRAME_COUNT
            assert [decode_frame_index(frame) for frame in reader] == list(
                range(WRITTEN_FRAME_COUNT)
            )

    def test_opencv_writer_rejects_size_change(self, tmp_path: Path) -> None:
        with OpenCVVideoWriter(output_path_in(tmp_path, "size.mp4")) as writer:
            writer.write(np.zeros((48, 64, 3), dtype=np.uint8))
            with pytest.raises(ValueError):
                writer.write(np.zeros((32, 64, 3), dtype=np.uint8))

    def test_torchcodec_writer_rejects_size_change(self, tmp_path: Path) -> None:
        options = TorchCodecWriteOptions(device=Device.CPU)
        with TorchCodecVideoWriter(output_path_in(tmp_path, "size.mp4"), options=options) as writer:
            writer.write(torch.zeros((3, 48, 64), dtype=torch.uint8))
            with pytest.raises(ValueError):
                writer.write(torch.zeros((3, 32, 64), dtype=torch.uint8))

    def test_opencv_frame_label_leaves_input_untouched(self, tmp_path: Path) -> None:
        frame = np.zeros((48, 64, 3), dtype=np.uint8)
        options = OpenCVWriteOptions(is_frame_label_enabled=True)
        with OpenCVVideoWriter(output_path_in(tmp_path, "label.mp4"), options=options) as writer:
            writer.write(frame)
        assert not frame.any()

    @pytest.mark.parametrize("is_tensor", [False, True], ids=["array", "tensor"])
    def test_factory_writers_keep_the_colors_of_either_layout(
        self, tmp_path: Path, backend: VideoBackend, is_tensor: bool
    ) -> None:
        output_path = output_path_in(tmp_path, "colors.mp4")
        bgr_frame = np.zeros((48, 64, 3), dtype=np.uint8)
        bgr_frame[:, :] = (200, 100, 20)
        with cpu_writer_factory(backend).build(output_path) as writer:
            assert isinstance(writer, VideoFrameWriter)
            for _ in range(3):
                writer.write(
                    FrameConverter.bgr_to_rgb_tensor(bgr_frame) if is_tensor else bgr_frame
                )
        with build_factory(VideoBackend.OPENCV).build(output_path) as reader:
            decoded = FrameConverter.to_bgr(next(reader)).reshape(-1, 3).mean(axis=0)
        assert decoded == pytest.approx((200, 100, 20), abs=12)

    def test_torchcodec_writer_copies_frames_it_buffers(self, tmp_path: Path) -> None:
        output_path = output_path_in(tmp_path, "reused.mp4")
        options = TorchCodecWriteOptions(device=Device.CPU, crf=0, batch_size=16)
        reused = torch.zeros((3, 48, 64), dtype=torch.uint8)
        with TorchCodecVideoWriter(output_path, options=options) as writer:
            for frame_index in range(WRITTEN_FRAME_COUNT):
                reused.copy_(FrameConverter.bgr_to_rgb_tensor(encode_frame_index(frame_index)))
                writer.write(reused)
        with build_factory(VideoBackend.OPENCV).build(output_path) as reader:
            assert [decode_frame_index(frame) for frame in reader] == list(
                range(WRITTEN_FRAME_COUNT)
            )

    @pytest.mark.parametrize("is_started", [False, True], ids=["unused", "started"])
    def test_a_released_writer_refuses_to_write(
        self, tmp_path: Path, backend: VideoBackend, is_started: bool
    ) -> None:
        frame = np.zeros((48, 64, 3), dtype=np.uint8)
        writer = cpu_writer_factory(backend).build(output_path_in(tmp_path, "released.mp4"))
        if is_started:
            writer.write(frame)
        writer.release()
        writer.release()
        with pytest.raises(RuntimeError):
            writer.write(frame)

    def test_the_file_is_finalized_when_the_caller_fails(
        self, tmp_path: Path, backend: VideoBackend
    ) -> None:
        output_path = output_path_in(tmp_path, "interrupted.mp4")
        with (
            pytest.raises(KeyError),
            cpu_writer_factory(backend).build(output_path) as writer,
        ):
            writer.write(np.zeros((48, 64, 3), dtype=np.uint8))
            raise KeyError
        with build_factory(VideoBackend.OPENCV).build(output_path) as reader:
            assert len(list(reader)) == 1

    def test_default_device_never_warns(self, tmp_path: Path) -> None:
        writer = TorchCodecVideoWriter(output_path_in(tmp_path, "device.mp4"))
        assert writer.device is (Device.CUDA if torch.cuda.is_available() else Device.CPU)

    def test_a_file_that_cannot_be_created_is_reported(
        self, tmp_path: Path, backend: VideoBackend
    ) -> None:
        writer = cpu_writer_factory(backend).build(output_path_in(tmp_path, "video.unknown"))
        with pytest.raises(RuntimeError):
            writer.write(np.zeros((48, 64, 3), dtype=np.uint8))
        assert writer.written_frame_count == 0
        writer.release()

    def test_nothing_is_created_without_a_frame(
        self, tmp_path: Path, backend: VideoBackend
    ) -> None:
        output_path = tmp_path / "new" / "folder" / "unused.mp4"
        cpu_writer_factory(backend).build(str(output_path)).release()
        assert output_path.parent.is_dir()
        assert not output_path.exists()

    def test_frame_label_is_written_when_enabled(self, tmp_path: Path) -> None:
        frame = np.zeros((48, 160, 3), dtype=np.uint8)
        for is_enabled in (False, True):
            output_path = output_path_in(tmp_path, f"label-{is_enabled}.mp4")
            options = OpenCVWriteOptions(is_frame_label_enabled=is_enabled)
            with OpenCVVideoWriter(output_path, options=options) as writer:
                writer.write(frame)
            with build_factory(VideoBackend.OPENCV).build(output_path) as reader:
                brightest = int(FrameConverter.to_bgr(next(reader)).max())
            assert (brightest > 200) == is_enabled

    @pytest.mark.parametrize("codec", list(VideoCodec))
    def test_fourcc_holds_the_codec_name_in_reading_order(self, codec: VideoCodec) -> None:
        assert codec.fourcc.to_bytes(4, "little").decode("ascii") == codec.value
