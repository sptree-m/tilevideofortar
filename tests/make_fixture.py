#!/usr/bin/env python3
"""Create deterministic synthetic uncompressed .tar inputs.

Example: python tests/make_fixture.py /tmp/tar-demo --archives 49 --frames 300
"""

from __future__ import annotations

import argparse
import io
from pathlib import Path
import tarfile

from PIL import Image, ImageDraw


def image_bytes(index: int, archive_index: int = 0, width: int = 160, height: int = 90) -> bytes:
    """An ordinary RGB JPEG with a visible moving object and source frame ID."""
    color = ((archive_index * 47 + 30) % 190, (archive_index * 73 + 40) % 190, 50)
    image = Image.new("RGB", (width, height), color)
    draw = ImageDraw.Draw(image)
    x = (index * 3) % max(1, width - 24)
    y = (index // 7) % max(1, height - 24)
    draw.rectangle((x, y, x + 20, y + 20), fill=(235, 220, 35))
    draw.text((3, height - 16), f"tar {archive_index:03d} frame {index:04d}", fill="white")
    encoded = io.BytesIO()
    image.save(encoded, format="JPEG", quality=85)
    return encoded.getvalue()


def write_archive(
    path: Path,
    frames: int = 21,
    *,
    archive_index: int = 0,
    image_dir: str = "camera/front",
    corrupt: set[int] | None = None,
    reverse: bool = True,
    image_size: tuple[int, int] = (160, 90),
) -> None:
    """Write names without zero padding, in reverse order to test natural sorting."""
    path.parent.mkdir(parents=True, exist_ok=True)
    indices = range(frames - 1, -1, -1) if reverse else range(frames)
    with tarfile.open(path, "w") as archive:
        for frame in indices:
            data = (b"not-an-image" if frame in (corrupt or ()) else
                    image_bytes(frame, archive_index, *image_size))
            member = tarfile.TarInfo(f"{image_dir}/frame{frame}.jpg")
            member.size = len(data)
            member.mtime = 0
            archive.addfile(member, io.BytesIO(data))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--archives", type=int, default=47)
    parser.add_argument("--frames", type=int, default=300)
    parser.add_argument("--width", type=int, default=480)
    parser.add_argument("--height", type=int, default=328)
    parser.add_argument("--image-dir", default="camera/front")
    args = parser.parse_args()
    if args.archives < 1 or args.frames < 0:
        parser.error("archives must be positive and frames must be nonnegative")
    if args.width < 1 or args.height < 1:
        parser.error("width and height must be positive")
    targets = [args.output / f"group{index // 16}" / f"sample{index + 1}.tar"
               for index in range(args.archives)]
    if any(path.exists() for path in targets):
        parser.error("fixture target already exists; use a new directory")
    for index, path in enumerate(targets):
        write_archive(path, args.frames, archive_index=index + 1, image_dir=args.image_dir,
                      image_size=(args.width, args.height))
    print(f"Created {len(targets)} tar archives, {args.frames} frames each, under {args.output}")


if __name__ == "__main__":
    main()
