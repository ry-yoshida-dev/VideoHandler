# combinator

## Overview

Tile several videos into one grid video, read and written with any backend.

## Components

| Component | Description |
|-----------|-------------|
| [video_combinator.py](video_combinator.py) | `VideoCombinator`: reads, composes and writes |
| [parameters.py](parameters.py) | `VideoCombinatorParameters`: rows, cell size, stop criteria, output limit, padding color |
| [stop_criteria.py](stop_criteria.py) | `StopCriteria`: `SHORTEST_VIDEO_END` / `LONGEST_VIDEO_END` |
| [grid_composer.py](grid_composer.py) | `GridComposer`: row-major placement of frames on a canvas |
| [letterbox.py](letterbox.py) | `LetterboxResizer`: aspect-preserving resize with padding |
