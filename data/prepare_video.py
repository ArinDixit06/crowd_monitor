"""Convert an ordered folder of image frames into a playable MP4."""

from __future__ import annotations

import argparse
import re
from collections.abc import Iterable
from pathlib import Path

import cv2

IMAGE_EXTENSIONS = frozenset({".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff"})


def _natural_sort_key(path: Path) -> list[object]:
    return [
        int(part) if part.isdigit() else part.casefold()
        for part in re.split(r"(\d+)", path.name)
    ]


def find_frame_files(
    frame_directory: str | Path,
    extensions: Iterable[str] = IMAGE_EXTENSIONS,
) -> list[Path]:
    """Return supported image files in sequential filename order."""
    directory = Path(frame_directory)
    if not directory.is_dir():
        raise NotADirectoryError(f"Frame directory does not exist: {directory}")
    supported = {extension.casefold() for extension in extensions}
    frames = [path for path in directory.iterdir() if path.suffix.casefold() in supported]
    if not frames:
        raise FileNotFoundError(f"No supported image frames found in: {directory}")
    return sorted(frames, key=_natural_sort_key)


def stitch_frames_to_mp4(
    frame_directory: str | Path,
    output_path: str | Path,
    fps: float = 30.0,
) -> Path:
    """Write sequential frames as an MP4 accepted by ``VideoCapacityRunner``."""
    if fps <= 0:
        raise ValueError("fps must be positive")
    frames = find_frame_files(frame_directory)
    first_frame = cv2.imread(str(frames[0]))
    if first_frame is None:
        raise ValueError(f"Could not decode frame: {frames[0]}")
    height, width = first_frame.shape[:2]
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(destination), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
    )
    if not writer.isOpened():
        raise OSError(f"Could not create MP4 file: {destination}")

    try:
        for frame_path in frames:
            frame = cv2.imread(str(frame_path))
            if frame is None:
                raise ValueError(f"Could not decode frame: {frame_path}")
            if frame.shape[:2] != (height, width):
                raise ValueError(
                    f"Frame dimensions differ from the first frame: {frame_path}"
                )
            writer.write(frame)
    finally:
        writer.release()
    return destination


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Stitch a sequential image-frame folder into an MP4."
    )
    parser.add_argument("frame_directory", type=Path)
    parser.add_argument("output_path", type=Path)
    parser.add_argument("--fps", type=float, default=30.0)
    args = parser.parse_args()
    print(stitch_frames_to_mp4(args.frame_directory, args.output_path, args.fps))


if __name__ == "__main__":
    main()
