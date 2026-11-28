"""Build fixed 4K tile frames with labels rendered once per page."""

from __future__ import annotations

from pathlib import Path
import sys
import unicodedata

import numpy as np
from PIL import Image, ImageDraw, ImageFont


WIDTH, HEIGHT = 3840, 2160
COLUMNS, ROWS = 8, 6
CLIPS_PER_PAGE = COLUMNS * ROWS - 1
CELL_WIDTH, CELL_HEIGHT = 480, 360
IMAGE_WIDTH, IMAGE_HEIGHT = 480, 328
LABEL_HEIGHT = CELL_HEIGHT - IMAGE_HEIGHT
_LABEL_WIDTH = CELL_WIDTH - 8


def _visible(text: str) -> str:
    """Keep control/bidi characters out of rendered names, preserving input elsewhere."""
    return "".join(" " if unicodedata.category(c).startswith("C") else c for c in text)


class Renderer:
    def __init__(self, font_path: str | None = None, font_size: int = 14):
        if not 8 <= font_size <= 24:
            raise ValueError("font_size must be between 8 and 24")
        self.warnings: list[str] = []
        self.font_path: str | None = None
        self.font_size = font_size
        self._counter_key: tuple | None = None
        self._counter_static: np.ndarray | None = None
        self._counter_time_key: tuple | None = None
        self._counter_time_pixels: np.ndarray | None = None
        self._state_frames: dict[str, np.ndarray] = {}
        if font_path is not None:
            self.font = ImageFont.truetype(str(font_path), font_size)
            self.font_path = str(Path(font_path).resolve())
            return
        candidates = (
            "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
            "/usr/share/fonts/opentype/noto/NotoSansCJKjp-Regular.otf",
            "/usr/share/fonts/truetype/noto/NotoSansJP-Regular.ttf",
            "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf",
        )
        bundle_root = getattr(sys, "_MEIPASS", None)
        if getattr(sys, "frozen", False) and bundle_root:
            bundled_font = str(Path(bundle_root) / "assets" / "NotoSansCJK-Regular.ttc")
            candidates = (bundled_font, *candidates)
        for candidate in candidates:
            if Path(candidate).is_file():
                try:
                    # Noto Sans CJK collections have Japanese as index zero.
                    self.font = ImageFont.truetype(candidate, font_size)
                    self.font_path = candidate
                    if "NotoSans" not in candidate:
                        self.warnings.append(
                            "日本語対応フォントが見つかりません。日本語名には --font でNoto Sans CJK等を指定してください。"
                        )
                    break
                except OSError:
                    continue
        else:
            self.font = ImageFont.load_default(size=font_size)
            self.warnings.append(
                "日本語対応フォントが見つかりません。--font でフォントファイルを指定してください。"
            )

    def _fits(self, value: str) -> bool:
        # getlength is the advance; bbox also accounts for glyph overhang.
        box = self.font.getbbox(value, anchor="lt")
        return max(self.font.getlength(value), box[2] - box[0]) <= _LABEL_WIDTH

    def _prefix_length(self, value: str) -> int:
        low, high = 0, len(value)
        while low < high:
            mid = (low + high + 1) // 2
            if self._fits(value[:mid]):
                low = mid
            else:
                high = mid - 1
        return low

    def _elide(self, value: str) -> str:
        if self._fits(value):
            return value
        low, high = 0, len(value)
        while low < high:
            mid = (low + high + 1) // 2
            left, right = (mid + 1) // 2, mid // 2
            candidate = value[:left] + "…" + (value[-right:] if right else "")
            if self._fits(candidate):
                low = mid
            else:
                high = mid - 1
        left, right = (low + 1) // 2, low // 2
        return value[:left] + "…" + (value[-right:] if right else "")

    def _height(self, value: str) -> int:
        box = self.font.getbbox(value or " ", anchor="lt")
        return max(1, box[3] - box[1])

    def _lines(self, value: str) -> list[str]:
        if self._fits(value):
            return [value]
        cut = self._prefix_length(value)
        first = value[:cut]
        second = self._elide(value[cut:])
        # Two lines are used only if actual ink, including descenders, fits.
        if first and self._height(first) + self._height(second) <= LABEL_HEIGHT:
            return [first, second]
        return [self._elide(value)]

    def state_frame(self, state: str) -> np.ndarray:
        """Return a cached status image, separate from the filename label band."""
        labels = {"empty": "EMPTY", "ended": "ENDED", "error": "NO IMAGES"}
        if state not in labels:
            raise ValueError(f"Unknown tile state: {state!r}")
        if state not in self._state_frames:
            font = self.font.font_variant(size=24)
            text = labels[state]
            box = font.getbbox(text, anchor="lt")
            x = (IMAGE_WIDTH - (box[2] - box[0])) // 2 - box[0]
            y = (IMAGE_HEIGHT - (box[3] - box[1])) // 2 - box[1]
            canvas = Image.new("RGB", (IMAGE_WIDTH, IMAGE_HEIGHT), "black")
            ImageDraw.Draw(canvas).text((x, y), text, font=font, fill="white", anchor="lt")
            pixels = np.array(canvas, dtype=np.uint8)
            # The same image is shared across tiles and pages. Callers compose
            # from it rather than modifying the cached state itself.
            pixels.setflags(write=False)
            self._state_frames[state] = pixels
        return self._state_frames[state]

    def base_frame(self, clips: list[tuple[int, str, bool]]) -> np.ndarray:
        if len(clips) > CLIPS_PER_PAGE:
            raise ValueError("At most 47 clips fit on a page; the first cell is reserved for the counter")
        canvas = Image.new("RGB", (WIDTH, HEIGHT), "black")
        draw = ImageDraw.Draw(canvas)
        for slot, (tile_id, name, error) in enumerate(clips, start=1):
            x = slot % COLUMNS * CELL_WIDTH
            y = slot // COLUMNS * CELL_HEIGHT + IMAGE_HEIGHT
            status = "ERROR " if error else ""
            value = f"{tile_id:06d} {status}{_visible(name)}"
            lines = self._lines(value)
            heights = [self._height(line) for line in lines]
            gap = 1 if sum(heights) + len(lines) - 1 <= LABEL_HEIGHT else 0
            total_height = sum(heights) + (len(lines) - 1) * gap
            ink_y = y + (LABEL_HEIGHT - total_height) // 2
            for line, line_height in zip(lines, heights):
                draw.text((x + 4, ink_y), line, font=self.font, fill="white", anchor="lt")
                ink_y += line_height + gap
        # Own the memory: the caller keeps this page template while composing.
        frame = np.array(canvas, dtype=np.uint8)
        if len(clips) < CLIPS_PER_PAGE:
            empty = self.state_frame("empty")
            for slot in range(len(clips) + 1, COLUMNS * ROWS):
                x = slot % COLUMNS * CELL_WIDTH
                y = slot // COLUMNS * CELL_HEIGHT
                frame[y:y + IMAGE_HEIGHT, x:x + IMAGE_WIDTH] = empty
        return frame

    @staticmethod
    def _counter_time(part_frame: int, fps: int) -> str:
        milliseconds = part_frame * 1000 // fps
        seconds, milliseconds = divmod(milliseconds, 1000)
        minutes, seconds = divmod(seconds, 60)
        hours, minutes = divmod(minutes, 60)
        return f"TIME {hours:02d}:{minutes:02d}:{seconds:02d}.{milliseconds:03d}"

    def draw_counter(
        self,
        frame: np.ndarray,
        *,
        tar_start: int,
        tar_end: int,
        total_archives: int,
        page: int,
        total_pages: int,
        part_number: int,
        part_frame: int,
        fps: int,
    ) -> None:
        """Update only the reserved top-left cell, leaving the rest untouched.

        Page/part text is cached. Each frame renders only its small time strip;
        no full-frame Pillow conversion or unchanged-label redraw is needed.
        """
        if frame.shape != (HEIGHT, WIDTH, 3) or frame.dtype != np.uint8:
            raise ValueError("frame must be uint8 with shape (2160, 3840, 3)")
        if fps <= 0 or part_frame < 0:
            raise ValueError("fps must be positive and part_frame nonnegative")
        key = (tar_start, tar_end, total_archives, page, total_pages, part_number)
        if key != self._counter_key:
            # Counters are intentionally larger than filename labels.
            self._counter_font = self.font.font_variant(size=24)
            texts = [
                f"TAR {tar_start:06d}-{tar_end:06d} / {total_archives}",
                f"PAGE {page} / {total_pages}",
                f"PART {part_number}",
            ]
            for size in range(24, 19, -1):
                self._counter_font = self.font.font_variant(size=size)
                if all(self._counter_font.getlength(text) <= CELL_WIDTH - 32 for text in texts):
                    break
            # Large dataset counts may need a second line at the same size.
            if self._counter_font.getlength(texts[0]) > CELL_WIDTH - 32:
                texts[:1] = [f"TAR {tar_start:06d}-{tar_end:06d}", f"/ {total_archives}"]
            panel = Image.new("RGB", (CELL_WIDTH, CELL_HEIGHT), "black")
            draw = ImageDraw.Draw(panel)
            for line, text in enumerate(texts):
                draw.text((16, 48 + line * 48), text, font=self._counter_font, fill="white", anchor="lt")
            self._counter_static = np.array(panel, dtype=np.uint8)
            self._counter_key = key
            self._counter_time_key = None
        time_key = (part_frame, fps)
        if self._counter_time_key != time_key:
            time_strip = Image.new("RGB", (CELL_WIDTH, 48), "black")
            ImageDraw.Draw(time_strip).text(
                (16, 4), self._counter_time(part_frame, fps),
                font=self._counter_font, fill="white", anchor="lt",
            )
            self._counter_time_pixels = np.array(time_strip, dtype=np.uint8)
            self._counter_time_key = time_key
        frame[:CELL_HEIGHT, :CELL_WIDTH] = self._counter_static
        frame[276:324, :CELL_WIDTH] = self._counter_time_pixels


def compose_frame(base: np.ndarray, images: list[np.ndarray | None]) -> np.ndarray:
    if base.shape != (HEIGHT, WIDTH, 3) or base.dtype != np.uint8:
        raise ValueError("base must be uint8 with shape (2160, 3840, 3)")
    if len(images) > CLIPS_PER_PAGE:
        raise ValueError("At most 47 images fit on a page; the first cell is reserved for the counter")
    frame = base.copy()
    for slot, pixels in enumerate(images, start=1):
        if pixels is None:
            continue
        if pixels.shape != (IMAGE_HEIGHT, IMAGE_WIDTH, 3) or pixels.dtype != np.uint8:
            raise ValueError("tile must be uint8 with shape (328, 480, 3)")
        x = slot % COLUMNS * CELL_WIDTH
        y = slot // COLUMNS * CELL_HEIGHT
        frame[y:y + IMAGE_HEIGHT, x:x + IMAGE_WIDTH] = pixels
    return frame
