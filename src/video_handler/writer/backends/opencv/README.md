# opencv

## Overview

`VideoFrameWriter` backed by `cv2.VideoWriter`.

## Components

| Component | Description |
|-----------|-------------|
| [video_writer.py](video_writer.py) | `OpenCVVideoWriter` |
| [options.py](options.py) | `OpenCVWriteOptions`: codec and frame-label settings |
| [codec.py](codec.py) | `VideoCodec`: FourCC enum with `.fourcc` |
| [frame_label_drawer.py](frame_label_drawer.py) | `FrameLabelDrawer`: draws `Frame: {n}` onto a copy of each frame |
