"""Video output shared by the renderers: canvas, sink and command line."""

import argparse
import sys
from dataclasses import dataclass

import cv2


@dataclass(frozen=True)
class Canvas:
    """A screen ``size`` pixels high and ``aspect`` times as wide."""

    size: int = 480
    aspect: float = 1.0

    @property
    def shape(self):
        """Canvas (height, width)."""
        return self.size, max(8, int(round(self.size * self.aspect)))


def open_writer(path, fps, shape):
    """Open an XVID writer for frames of ``shape`` (height, width)."""
    height, width = shape
    return cv2.VideoWriter(
        str(path), cv2.VideoWriter_fourcc(*"XVID"), fps, (width, height)
    )


class VideoSink:
    """Sink that shows rendered frames and writes them to a video file."""

    title = "video"

    def __init__(self, path, shape, fps, monitor=False):
        self.monitor = monitor
        self.frames = 0
        self.writer = open_writer(path, fps, shape) if path else None

    def emit(self, image):
        """Show and append one rendered frame."""
        if self.monitor:
            cv2.imshow(self.title, image)
            cv2.waitKey(1)
        if self.writer is not None:
            self.writer.write(image)
        self.frames += 1
        return image

    def close(self):
        """Finalise the file."""
        if self.writer is not None:
            self.writer.release()


def add_arguments(group, outfile, fps, monitor=False, fps_help=None):
    """Attach the video output options to an argument parser group."""
    flag = argparse.BooleanOptionalAction
    group.add_argument("--outfile", default=outfile, type=str)
    group.add_argument("--fps", default=fps, type=float, help=fps_help)
    group.add_argument("--video", action=flag, default=True)
    group.add_argument("--monitor", action=flag, default=monitor)
    return group


def run(process, args, source, errors):
    """Render ``source`` with ``process``, reporting the frame count or failure."""
    try:
        frames = process(args)
    except errors as error:
        print(f"cannot read {source}: {error}", file=sys.stderr)
        return 1
    print(f"rendered {frames} frames")
    return 0
