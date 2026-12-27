# VideoHandler

## Overview

VideoHandler (`video_handler`) reads and writes video through one interface
over two backends:

| Backend | Frame type | Layout | Device |
|---------|------------|--------|--------|
| `VideoBackend.OPENCV` | `BGRFrame` (`NDArray[np.uint8]`) | `(H, W, 3)` BGR | CPU |
| `VideoBackend.TORCHCODEC` | `RGBTensorFrame` (`torch.Tensor`) | `(3, H, W)` RGB | CPU or CUDA (NVDEC / NVENC) |

Readers of both backends implement the `VideoFrameReader` protocol and writers
implement `VideoFrameWriter`, so backend-agnostic code picks a backend at
runtime with `VideoReaderFactory` and `VideoWriterFactory`. Writers take frames
of either layout, `FrameConverter` converts between the two, and `VideoCombinator` tiles several videos into one grid video.
`VideoLocationReader` reads where a MP4 or QuickTime video was recorded from its
container, without decoding it.

## Installation

```bash
pip install -e .
```

The `torchcodec` backend needs the system FFmpeg (versions 4 to 9), e.g.
`brew install ffmpeg` on macOS. An application can make FFmpeg available at
start, downloading it on Windows, with [FFmpegInstaller](https://github.com/ry-yoshida-dev/FFmpegInstaller)
before torchcodec is imported.

The torchcodec on PyPI decodes on the CPU only. Decoding on a CUDA GPU (NVDEC)
needs the CUDA build, which PyTorch publishes on its own index and which must
match the installed torch. This repository's `uv` environment takes both from
the CUDA 13.2 index on Linux. A uv project depending on VideoHandler gets the
same by adding to its `pyproject.toml`:

```toml
[project]
dependencies = ["torch", "torchcodec", ...]

[[tool.uv.index]]
name = "pytorch-cu132"
url = "https://download.pytorch.org/whl/cu132"
explicit = true

[tool.uv.sources]
torch = [{ index = "pytorch-cu132", marker = "sys_platform == 'linux'" }]
torchcodec = [{ index = "pytorch-cu132", marker = "sys_platform == 'linux'" }]
```

## Usage

### Reading

```python
from video_handler import OpenCVVideoReader, VideoReadParameters

parameters = VideoReadParameters(start_frame=10, frame_step=5, stop_frame=200)

with OpenCVVideoReader("input.mp4", parameters) as reader:
    print(reader.metadata)
    for frame in reader:
        print(reader.last_frame_index, frame.shape)

    frame_100 = reader.read_frame_at(100)
```

Selecting the backend at runtime:

```python
from torch_modules import Device

from video_handler import TorchCodecReadOptions, VideoBackend, VideoReaderFactory

factory = VideoReaderFactory(
    backend=VideoBackend.TORCHCODEC,
    torchcodec_options=TorchCodecReadOptions(device=Device.CUDA),
)

with factory.build("input.mp4") as reader:
    for frame in reader:
        ...
```

Frames are addressed by index exactly, also where the frame rate varies. On very
large files `SeekMode.APPROXIMATE` in the options of either backend avoids
scanning the file, at the risk of returning another frame.

The frame rate in the metadata is an average. `read_frame_seconds` returns when
each frame is shown, or None when the file does not tell:

```python
import numpy as np

with OpenCVVideoReader("input.mp4") as reader:
    seconds = reader.read_frame_seconds()
    if seconds is not None:
        frame_at_3_seconds = reader.read_frame_at(
            int(np.searchsorted(seconds, 3.0, side="right")) - 1
        )
```

### Writing

```python
import numpy as np

from video_handler import OpenCVVideoWriter, OpenCVWriteOptions, VideoCodec, VideoWriteParameters

options = OpenCVWriteOptions(codec=VideoCodec.MP4V, is_frame_label_enabled=True)

with OpenCVVideoWriter("output.mp4", VideoWriteParameters(fps=30), options) as writer:
    for _ in range(100):
        writer.write(np.zeros((480, 640, 3), dtype=np.uint8))
```

Quality, preset and pixel format are options of the torchcodec backend:

```python
from video_handler import TorchCodecWriteOptions, VideoBackend, VideoWriterFactory

factory = VideoWriterFactory(
    backend=VideoBackend.TORCHCODEC,
    torchcodec_options=TorchCodecWriteOptions(codec="libx264", pixel_format="yuv420p", crf=20.0),
)
```

### Location

```python
from video_handler import VideoLocationReader

location = VideoLocationReader().read("IMG_0001.MOV")  # None when none is recorded
if location is not None:
    print(location.latitude, location.longitude, location.altitude_meter)
```

### Combining

```python
from video_handler import StopCriteria, VideoCombinator, VideoCombinatorParameters

combinator = VideoCombinator(
    video_paths=["a.mp4", "b.mp4", "c.mp4"],
    output_path="grid.mp4",
    parameters=VideoCombinatorParameters(
        rows=2,
        cell_height=480,
        cell_width=640,
        stop_criteria=StopCriteria.LONGEST_VIDEO_END,
    ),
)
written_frame_count = combinator.combine()
```

### Configuration

Every settings class builds from a YAML or Hydra section with
[DataclassInitializer](https://github.com/ry-yoshida-dev/DataclassInitializer);
[config/](src/video_handler/config/README.md) holds presets of the defaults.

```python
from dataclass_initializer import DataclassInitializer

from video_handler import VideoReaderFactory

factory = DataclassInitializer.build(
    VideoReaderFactory,
    {"backend": "opencv", "opencv_options": {"is_prefetch_enabled": True}},
)
```
