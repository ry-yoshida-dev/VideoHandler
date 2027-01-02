import warnings

import pytest
import torch
from torch_modules import Device

from video_handler.device_resolver import TorchCodecDeviceResolver


@pytest.mark.parametrize("is_cuda_available", [False, True])
class TestTorchCodecDeviceResolver:
    @pytest.fixture(autouse=True)
    def set_cuda(self, monkeypatch: pytest.MonkeyPatch, is_cuda_available: bool) -> None:
        monkeypatch.setattr(torch.cuda, "is_available", lambda: is_cuda_available)

    def test_usable_devices_are_kept_silently(self, is_cuda_available: bool) -> None:
        best = Device.CUDA if is_cuda_available else Device.CPU
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            assert TorchCodecDeviceResolver.resolve(None) is best
            assert TorchCodecDeviceResolver.resolve(Device.CPU) is Device.CPU
            assert TorchCodecDeviceResolver.resolve(best) is best

    def test_metal_always_falls_back(self, is_cuda_available: bool) -> None:
        with pytest.warns(UserWarning, match="falling back"):
            assert TorchCodecDeviceResolver.resolve(Device.MPS) is Device.CPU


def test_missing_cuda_falls_back(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.warns(UserWarning, match="falling back"):
        assert TorchCodecDeviceResolver.resolve(Device.CUDA) is Device.CPU
