# opencv

## Overview

`VideoFrameReader[BGRFrame]` backed by `cv2.VideoCapture`.

## Components

| Component | Description |
|-----------|-------------|
| [video_reader.py](video_reader.py) | `OpenCVVideoReader` |
| [options.py](options.py) | `OpenCVReadOptions`: seek and prefetch settings |
| [capture.py](capture.py) | `OpenCVCapture`: reads frames by index, decoding through short gaps and checking where seeks land |
| [frame_timeline.py](frame_timeline.py) | `FrameTimeline`: time of every frame, telling which frame a time belongs to |
| [frame_timeline_scanner.py](frame_timeline_scanner.py) | `FrameTimelineScanner`: reads the timeline from the packets without decoding them |
| [cursor.py](cursor.py) | `OpenCVFrameCursor`: iteration over the selected frames |
