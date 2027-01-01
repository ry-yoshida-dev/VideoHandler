# tests

## Overview

Pytest suite. A generated sample video encodes each frame's index in its
intensity, so tests verify exactly which frames a reader returned. Reader and
writer tests run against both backends.

## Components

| Component | Description |
|-----------|-------------|
| [conftest.py](conftest.py) | Sample video fixture, backend parametrization and helpers |
| [test_reader_contract.py](test_reader_contract.py) | `VideoFrameReader` behavior for both backends, with and without prefetch |
| [test_exact_seeking.py](test_exact_seeking.py) | Frames reached by seeking with variable frame rates, trimmed videos and other containers; needs the `ffmpeg` command |
| [test_frame_timeline.py](test_frame_timeline.py) | `FrameTimeline` matching decoded times to frames |
| [test_device_resolver.py](test_device_resolver.py) | Devices torchcodec runs on, and the fallback to the CPU |
| [test_prefetch_buffer.py](test_prefetch_buffer.py) | `PrefetchBuffer` order, end, release and decoding errors |
| [test_read_parameters.py](test_read_parameters.py) | `VideoReadParameters` validation and range logic |
| [test_frame_converter.py](test_frame_converter.py) | `FrameConverter` conversions and validation |
| [test_writers.py](test_writers.py) | Round trips, colors and lifetime of both writers |
| [test_frame_label_drawer.py](test_frame_label_drawer.py) | Numbers and look of the label drawn on written frames |
| [test_grid_composer.py](test_grid_composer.py) | Cells of `GridComposer` and padding of `LetterboxResizer` |
| [test_combinator.py](test_combinator.py) | `VideoCombinator` grid size and stop behavior, and letterboxing |
| [test_settings_validation.py](test_settings_validation.py) | Types and ranges of every settings class |
| [test_config_presets.py](test_config_presets.py) | Every YAML preset builds and holds the defaults |
| [test_location_reader.py](test_location_reader.py) | ISO 6709 parsing and locations read from QuickTime metadata, `©xyz` and `loci` |
