# config

## Overview

YAML presets holding every setting at its default, one folder per package they configure. Copy a
preset into an application config to change it.

`device: null` takes CUDA where available, else the CPU.

## Components

| Component | Builds |
|-----------|--------|
| [reader/](reader) | `VideoReaderFactory`, one preset per `VideoBackend` |
| [writer/](writer) | `VideoWriterFactory`, one preset per `VideoBackend` |
| [combinator/](combinator) | `VideoCombinatorParameters`, one preset per `StopCriteria`; the padding color is blue, green, red |

## Examples

```python
handler = DictConfigHandler(cfg)
factory = handler.build_dataclass(VideoReaderFactory, "reader")
```
