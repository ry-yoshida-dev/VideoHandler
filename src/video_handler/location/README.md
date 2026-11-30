# location

## Overview

Where a video was recorded, read from the movie box of its MP4 or QuickTime container without
reading its media data.

## Components

| Component | Description |
|-----------|-------------|
| [location.py](location.py) | `VideoLocation`: latitude, longitude and altitude |
| [iso6709.py](iso6709.py) | `Iso6709Parser`: reads a point written in ISO 6709 |
| [reader.py](reader.py) | `VideoLocationReader`: finds the location in the metadata item or user data of a video |
