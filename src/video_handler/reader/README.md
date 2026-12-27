# reader

## Overview

Sequential and random-access frame reading. The readers of both backends implement
`VideoFrameReader` and can prefetch frames in a background thread.

## Components

| Component | Description |
|-----------|-------------|
| [protocol.py](protocol.py) | `VideoFrameReader`: the surface every reader implements |
| [video_reader.py](video_reader.py) | `BaseVideoReader`: iteration, random access and lifetime shared by the backends |
| [parameters.py](parameters.py) | `VideoReadParameters`: `start_frame`, `frame_step`, `stop_frame` |
| [seek_mode.py](seek_mode.py) | `SeekMode`: `EXACT` / `APPROXIMATE` |
| [factory.py](factory.py) | `VideoReaderFactory`: builds a reader for a runtime-selected `VideoBackend` |
| [frame_source.py](frame_source.py) | `FrameSource`: protocol of the sources a reader iterates |
| [frame_timeline.py](frame_timeline.py) | `FrameTimeline`: time of every frame, telling which frame a time belongs to |
| [frame_timeline_scanner.py](frame_timeline_scanner.py) | `FrameTimelineScanner`: reads the timeline from the packets without decoding them |
| [prefetch/](prefetch/README.md) | `PrefetchBuffer`: background-thread prefetch over any `FrameSource` |
| [backends/](backends/README.md) | The reader of each backend |
