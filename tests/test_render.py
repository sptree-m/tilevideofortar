import unittest

import numpy as np

from tarvideo.render import CLIPS_PER_PAGE, Renderer, compose_frame, _visible


class RenderTests(unittest.TestCase):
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
        self.assertFalse(np.any(base[:328]))
        self.assertFalse(np.any(base[360:]))
        self.assertFalse(np.any(base[328:360, 1440:]))

    def test_large_font_does_not_overflow_label_band(self):
        renderer = Renderer(font_size=24)
        base = renderer.base_frame([(1, "gyp日本語_long_file_" * 30, False)])
        self.assertTrue(np.any(base[328:360, 480:960]))
        self.assertFalse(np.any(base[:328]))
        self.assertFalse(np.any(base[360:]))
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
        base = Renderer().base_frame([])
        tile = np.full((328, 480, 3), 99, dtype=np.uint8)
        images = [None] * CLIPS_PER_PAGE
        images[0] = tile
        images[-1] = tile
        output = compose_frame(base, images)
        self.assertFalse(np.any(output[:360, :480]))
        np.testing.assert_array_equal(output[:328, 480:960], tile)
        np.testing.assert_array_equal(output[1800:2128, 3360:3840], tile)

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
