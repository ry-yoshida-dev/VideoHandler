# torchcodec

## Overview

`VideoFrameWriter` backed by `torchcodec`'s streaming `Encoder`.

## Components

| Component | Description |
|-----------|-------------|
| [video_writer.py](video_writer.py) | `TorchCodecVideoWriter` |
| [options.py](options.py) | `TorchCodecWriteOptions`: device, FFmpeg codec, pixel format, CRF, preset, batch size |
