# video_handler

## Overview

Backend-agnostic video I/O. Every public symbol is re-exported from
[\_\_init\_\_.py](__init__.py).

## Components

| Component | Description |
|-----------|-------------|
| [backend.py](backend.py) | `VideoBackend` enum (`OPENCV` / `TORCHCODEC`) |
| [types.py](types.py) | `BGRFrame`, `RGBTensorFrame` and `VideoFrame` aliases |
| [metadata.py](metadata.py) | `VideoMetadata`: frame count, fps and frame size |
| [device_resolver.py](device_resolver.py) | `TorchCodecDeviceResolver`: picks the default device and falls back to CPU for devices `torchcodec` cannot use |
| [location/](location/README.md) | `VideoLocationReader`: where a video was recorded, from its container |
| [frame/](frame/README.md) | Frame validation, layout conversion and `IndexedFrame` |
| [reader/](reader/README.md) | `VideoFrameReader` protocol, the reader of each backend and `VideoReaderFactory` |
| [writer/](writer/README.md) | `VideoFrameWriter` protocol, the writer of each backend and `VideoWriterFactory` |
| [combinator/](combinator/README.md) | `VideoCombinator`: grid composition of several videos |
| [config/](config/README.md) | YAML presets of the reader, writer and combinator settings |
