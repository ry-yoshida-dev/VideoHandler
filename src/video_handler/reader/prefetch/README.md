# prefetch

## Overview

Decoding ahead of the consumer in a background thread.

## Components

| Component | Description |
|-----------|-------------|
| [buffer.py](buffer.py) | `PrefetchBuffer`: bounded prefetch over any `FrameSource`, itself one |
| [stream_end.py](stream_end.py) | `StreamEnd`: end-of-stream sentinel of its queue |
