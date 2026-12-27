from importlib.resources import files

import pytest
from dictconfig_handler import DictConfigHandler
from omegaconf import DictConfig, OmegaConf
from torch_modules import Device

from video_handler import (
    SeekMode,
    StopCriteria,
    TorchCodecReadOptions,
    VideoBackend,
    VideoCombinatorParameters,
    VideoReaderFactory,
    VideoWriterFactory,
)


def handler_of(text: str) -> DictConfigHandler:
    cfg = OmegaConf.create({"section": OmegaConf.create(text)})
    assert isinstance(cfg, DictConfig)
    return DictConfigHandler(cfg)


def preset(path: str) -> DictConfigHandler:
    return handler_of((files("video_handler") / "config" / f"{path}.yaml").read_text())


class TestConfigPresets:
    def test_reader_preset_holds_the_defaults(self, backend: VideoBackend) -> None:
        built = preset(f"reader/{backend.value}").build_dataclass(VideoReaderFactory, "section")
        assert built == VideoReaderFactory(backend)

    def test_writer_preset_holds_the_defaults(self, backend: VideoBackend) -> None:
        built = preset(f"writer/{backend.value}").build_dataclass(VideoWriterFactory, "section")
        assert built == VideoWriterFactory(backend)

    @pytest.mark.parametrize("stop_criteria", list(StopCriteria))
    def test_combinator_preset_holds_the_defaults(self, stop_criteria: StopCriteria) -> None:
        built = preset(f"combinator/{stop_criteria.value}").build_dataclass(
            VideoCombinatorParameters, "section"
        )
        assert built == VideoCombinatorParameters(stop_criteria=stop_criteria)

    def test_nested_options_build_from_text(self) -> None:
        text = "{backend: torchcodec, torchcodec_options: {device: cpu, seek_mode: approximate}}"
        built = handler_of(text).build_dataclass(VideoReaderFactory, "section")
        assert built.torchcodec_options == TorchCodecReadOptions(
            device=Device.CPU, seek_mode=SeekMode.APPROXIMATE
        )
