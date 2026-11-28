import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch, sentinel

import numpy as np

from tarvideo.render import CLIPS_PER_PAGE, Renderer, compose_frame, _visible


class RenderTests(unittest.TestCase):
    def test_frozen_bundle_font_is_found_from_other_cwd_in_readonly_install(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            bundle = root / "install"
            assets = bundle / "assets"
            assets.mkdir(parents=True)
            font = assets / "NotoSansCJK-Regular.ttc"
            font.write_bytes(b"bundled font fixture")
            elsewhere = root / "different-cwd"
            elsewhere.mkdir()
            previous = Path.cwd()
            font.chmod(0o444)
            assets.chmod(0o555)
            bundle.chmod(0o555)

            def load_font(path, size):
                self.assertEqual(Path(path).read_bytes(), b"bundled font fixture")
                return sentinel.font

            try:
                os.chdir(elsewhere)
                with patch.object(sys, "frozen", True, create=True), \
                        patch.object(sys, "_MEIPASS", str(bundle), create=True), \
                        patch("tarvideo.render.ImageFont.truetype", side_effect=load_font) as load:
                    renderer = Renderer()
                self.assertEqual(renderer.font_path, str(font))
                self.assertIs(renderer.font, sentinel.font)
                self.assertEqual(renderer.warnings, [])
                load.assert_called_once_with(str(font), 14)
            finally:
                os.chdir(previous)
                bundle.chmod(0o755)
                assets.chmod(0o755)
                font.chmod(0o644)

    def test_explicit_font_has_priority_over_frozen_bundled_font(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            assets = root / "assets"
            assets.mkdir()
            (assets / "NotoSansCJK-Regular.ttc").write_bytes(b"bundle")
            explicit = root / "custom.ttf"
            explicit.write_bytes(b"explicit")
            with patch.object(sys, "frozen", True, create=True), \
                    patch.object(sys, "_MEIPASS", str(root), create=True), \
                    patch("tarvideo.render.ImageFont.truetype", return_value=sentinel.font) as load:
                renderer = Renderer(font_path=str(explicit), font_size=18)
            self.assertEqual(renderer.font_path, str(explicit.resolve()))
            load.assert_called_once_with(str(explicit), 18)

    def test_frozen_missing_bundled_font_falls_back_to_system(self):
        system_font = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
        with tempfile.TemporaryDirectory() as temporary:
            with patch.object(sys, "frozen", True, create=True), \
                    patch.object(sys, "_MEIPASS", temporary, create=True), \
                    patch("tarvideo.render.Path.is_file", autospec=True,
                          side_effect=lambda path: str(path) == system_font), \
                    patch("tarvideo.render.ImageFont.truetype", return_value=sentinel.font) as load:
                renderer = Renderer()
            self.assertEqual(renderer.font_path, system_font)
            self.assertEqual(renderer.warnings, [])
            load.assert_called_once_with(system_font, 14)

    def test_regular_python_ignores_meipass_without_frozen_flag(self):
        system_font = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
        with tempfile.TemporaryDirectory() as temporary:
            with patch.object(sys, "frozen", False, create=True), \
                    patch.object(sys, "_MEIPASS", temporary, create=True), \
                    patch("tarvideo.render.Path.is_file", autospec=True, return_value=True) as exists, \
                    patch("tarvideo.render.ImageFont.truetype", return_value=sentinel.font) as load:
                renderer = Renderer()
            self.assertEqual(renderer.font_path, system_font)
            exists.assert_called_once_with(Path(system_font))
            load.assert_called_once_with(system_font, 14)

    def test_tiles_and_labels_stay_inside_cells(self):
        renderer = Renderer()
        base = renderer.base_frame([
            (1, "日本語の長いtarファイル名_" * 20 + ".tar.gz", False),
            (2, "quotes_'_and_\"_and_controls\n\u202e.tar", True),
        ])
        self.assertEqual(base.shape, (2160, 3840, 3))
        self.assertEqual(base.dtype, np.uint8)
        self.assertTrue(np.any(base[328:360, 480:960]))
        self.assertTrue(np.any(base[328:360, 960:1440]))
        self.assertFalse(np.any(base[:360, :480]))
        self.assertFalse(np.any(base[:328, 480:1440]))
        self.assertFalse(np.any(base[328:360, 1440:]))
        np.testing.assert_array_equal(base[:328, 1440:1920], renderer.state_frame("empty"))

    def test_large_font_does_not_overflow_label_band(self):
        renderer = Renderer(font_size=24)
        base = renderer.base_frame([(1, "gyp日本語_long_file_" * 30, False)])
        self.assertTrue(np.any(base[328:360, 480:960]))
        self.assertFalse(np.any(base[:328, 480:960]))
        np.testing.assert_array_equal(base[:328, 960:1440], renderer.state_frame("empty"))
        lines = renderer._lines("000001 " + "gyp日本語_long_file_" * 30)
        self.assertEqual(len(lines), 1)
        self.assertIn("…", lines[0])

    def test_two_lines_when_ink_fits_the_band(self):
        renderer = Renderer()
        value = "000001 very_long_filename_with_many_parts_and_timestamp_2026_11_28_and_camera_front_0000000000000123456789.tar.gz"
        lines = renderer._lines(value)
        self.assertLessEqual(len(lines), 2)
        self.assertTrue(all(renderer._fits(line) for line in lines))
        self.assertLessEqual(sum(renderer._height(line) for line in lines), 32)

    def test_composition_preserves_template_and_labels(self):
        renderer = Renderer()
        base = renderer.base_frame([(n + 1, f"{n}.tar", False) for n in range(CLIPS_PER_PAGE)])
        original = base.copy()
        tile = np.full((328, 480, 3), (12, 34, 56), dtype=np.uint8)
        images = [None] * CLIPS_PER_PAGE
        images[46] = tile
        output = compose_frame(base, images)
        np.testing.assert_array_equal(base, original)
        np.testing.assert_array_equal(output[1800:2128, 3360:3840], tile)
        np.testing.assert_array_equal(output[2128:2160], base[2128:2160])
        self.assertFalse(np.any(output[:328]))

    def test_counter_updates_only_reserved_cell_and_reuses_static_text(self):
        renderer = Renderer()
        tile = np.full((328, 480, 3), 78, dtype=np.uint8)
        base = renderer.base_frame([(1, "日本語.tar", False)])
        output = compose_frame(base, [tile])
        original = output.copy()
        args = dict(tar_start=1, tar_end=47, total_archives=48,
                    page=1, total_pages=2, part_number=1, fps=30)
        renderer.draw_counter(output, part_frame=0, **args)
        self.assertTrue(np.any(output[:360, :480]))
        self.assertFalse(np.any(base[:360, :480]))
        np.testing.assert_array_equal(output[:, 480:], original[:, 480:])
        np.testing.assert_array_equal(output[360:, :480], original[360:, :480])
        static = renderer._counter_static
        first = output[:360, :480].copy()
        renderer.draw_counter(output, part_frame=1, **args)
        self.assertIs(renderer._counter_static, static)
        np.testing.assert_array_equal(output[:276, :480], first[:276])
        self.assertFalse(np.array_equal(output[276:324, :480], first[276:324]))
        np.testing.assert_array_equal(output[324:360, :480], first[324:360])
        np.testing.assert_array_equal(output[:, 480:], original[:, 480:])

    def test_counter_time_rounding_and_part_reset(self):
        self.assertEqual(Renderer._counter_time(0, 30), "TIME 00:00:00.000")
        self.assertEqual(Renderer._counter_time(1, 30), "TIME 00:00:00.033")
        self.assertEqual(Renderer._counter_time(29, 30), "TIME 00:00:00.966")
        self.assertEqual(Renderer._counter_time(30, 30), "TIME 00:00:01.000")
        self.assertEqual(Renderer._counter_time(108_001, 30), "TIME 01:00:00.033")
        renderer = Renderer()
        output = renderer.base_frame([])
        args = dict(tar_start=48, tar_end=48, total_archives=48,
                    page=2, total_pages=2, fps=30)
        renderer.draw_counter(output, part_number=1, part_frame=29, **args)
        previous = renderer._counter_static
        renderer.draw_counter(output, part_number=2, part_frame=0, **args)
        self.assertIsNot(renderer._counter_static, previous)
        self.assertEqual(renderer._counter_time_key, (0, 30))

    def test_first_and_last_images_skip_counter(self):
        renderer = Renderer()
        base = renderer.base_frame([])
        tile = np.full((328, 480, 3), 99, dtype=np.uint8)
        images = [None] * CLIPS_PER_PAGE
        images[0] = tile
        images[-1] = tile
        output = compose_frame(base, images)
        self.assertFalse(np.any(output[:360, :480]))
        np.testing.assert_array_equal(output[:328, 480:960], tile)
        np.testing.assert_array_equal(output[1800:2128, 3360:3840], tile)
        np.testing.assert_array_equal(output[:328, 960:1440], renderer.state_frame("empty"))

    def test_state_images_are_distinct_cached_centered_white_on_black(self):
        renderer = Renderer()
        states = {}
        for name in ("empty", "ended", "error"):
            with self.subTest(state=name):
                state = renderer.state_frame(name)
                states[name] = state
                self.assertEqual(state.shape, (328, 480, 3))
                self.assertEqual(state.dtype, np.uint8)
                self.assertIs(state, renderer.state_frame(name))
                self.assertFalse(state.flags.writeable)
                np.testing.assert_array_equal(state[..., 0], state[..., 1])
                np.testing.assert_array_equal(state[..., 1], state[..., 2])
                self.assertEqual(int(state.max()), 255)
                self.assertFalse(np.any(state[:120]))
                self.assertFalse(np.any(state[208:]))
                self.assertFalse(np.any(state[:, :120]))
                self.assertFalse(np.any(state[:, 360:]))
                ys, xs = np.nonzero(state[..., 0])
                self.assertAlmostEqual((int(xs.min()) + int(xs.max())) / 2, 239.5, delta=3)
                self.assertAlmostEqual((int(ys.min()) + int(ys.max())) / 2, 163.5, delta=3)
        self.assertFalse(np.array_equal(states["empty"], states["ended"]))
        self.assertFalse(np.array_equal(states["ended"], states["error"]))
        self.assertFalse(np.array_equal(states["empty"], states["error"]))
        with self.assertRaises(ValueError):
            renderer.state_frame("unknown")

    def test_all_47_unused_slots_have_empty_and_blank_label_bands(self):
        renderer = Renderer()
        base = renderer.base_frame([])
        self.assertFalse(np.any(base[:360, :480]))
        expected = renderer.state_frame("empty")
        for slot in range(1, CLIPS_PER_PAGE + 1):
            with self.subTest(slot=slot):
                x, y = slot % 8 * 480, slot // 8 * 360
                np.testing.assert_array_equal(base[y:y + 328, x:x + 480], expected)
                self.assertFalse(np.any(base[y + 328:y + 360, x:x + 480]))
        np.testing.assert_array_equal(compose_frame(base, [None] * CLIPS_PER_PAGE), base)

    def test_state_changes_preserve_filename_labels_and_counter(self):
        renderer = Renderer()
        base = renderer.base_frame([(1, "日本語の短い動画.tar", False),
                                    (2, "画像なし.tar", True)])
        ended = renderer.state_frame("ended")
        error = renderer.state_frame("error")
        output = compose_frame(base, [ended, error])
        np.testing.assert_array_equal(output[:328, 480:960], ended)
        np.testing.assert_array_equal(output[:328, 960:1440], error)
        np.testing.assert_array_equal(output[:360, :480], base[:360, :480])
        for x in (480, 960):
            np.testing.assert_array_equal(output[328:360, x:x + 480], base[328:360, x:x + 480])
            self.assertTrue(np.any(output[328:360, x:x + 480]))
        np.testing.assert_array_equal(output[:328, 1440:1920], renderer.state_frame("empty"))
        self.assertFalse(np.any(base[:328, 480:1440]))

    def test_control_characters_and_validation(self):
        self.assertEqual(_visible("a\n\tb\u202ec"), "a  b c")
        with self.assertRaises(ValueError):
            Renderer(font_size=25)
        with self.assertRaises(ValueError):
            Renderer().base_frame([(1, "a.tar", False)] * 48)
        with self.assertRaises(ValueError):
            compose_frame(np.zeros((2160, 3840, 3), dtype=np.uint8), [None] * 48)
        with self.assertRaises(ValueError):
            compose_frame(np.zeros((1, 1, 3), dtype=np.uint8), [])


if __name__ == "__main__":
    unittest.main()
