# writer

## Overview

Sequential frame encoding. The writers of both backends implement `VideoFrameWriter` and take
frames of either layout.

## Components

| Component | Description |
|-----------|-------------|
| [protocol.py](protocol.py) | `VideoFrameWriter`: the surface every writer implements |
| [video_writer.py](video_writer.py) | `BaseVideoWriter`: frame checks and lifetime shared by the backends |
| [parameters.py](parameters.py) | `VideoWriteParameters`: output `fps` |
| [factory.py](factory.py) | `VideoWriterFactory`: builds a writer for a runtime-selected `VideoBackend` |
| [backends/](backends/README.md) | The writer of each backend |
