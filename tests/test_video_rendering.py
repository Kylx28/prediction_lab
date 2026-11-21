"""Synchronization, layout, mode display, and actual MP4 encoder checks."""
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

import numpy as np

from benchmark.evaluation.video_rendering import (create_scene, frame_times,
                                                 interpolate_path, render_video)
import matplotlib.pyplot as plt


def example():
    truth = np.array([[1., 0.], [2., 0.], [3., 0.]])
    modes = [{"xy_m": (truth + [0, i * 0.5]).tolist(), "probability": (6 - i) / 21}
             for i in range(6)]
    return {
        "scenario_id": "synthetic", "reference": {"target_track_id": "1"},
        "target": {"states": [{"x": -1., "y": 0.}, {"x": 0., "y": 0.}]},
        "origin": np.zeros(2), "truth": truth, "steps": 3, "dt_s": 1.,
        "observed": {"actors": [], "map_geometry": {"lane_segments": {}, "pedestrian_crossings": {}}},
        "predictions": {"simpl": {"status": "ok", "modes": modes},
                        "centerline": {"status": "ok", "modes": modes[:1]}},
        "scores": {"simpl": {"ade": [i * 0.5 for i in range(6)],
                              "fde": [i * 0.5 for i in range(6)]},
                   "centerline": {"ade": [0.], "fde": [0.]}}, "travel_m": 3.,
    }


class VideoTests(unittest.TestCase):
    def test_fractional_timing_interpolation_and_endpoint_hold(self):
        times = frame_times(0.7, fps=3, speed=0.5, hold=1)
        self.assertEqual(times[0], 0)
        self.assertEqual(times[-1], 0.7)
        self.assertTrue(np.all(np.diff(times) >= 0))
        self.assertEqual(sum(times == 0.7), 4)
        point = interpolate_path(np.array([[0, 0], [2, 4]]), 0.25, 0.5)
        np.testing.assert_allclose(point, [1, 2])

    def test_synchronized_panels_equal_scale_and_outside_legend(self):
        case = example()
        fig, update = create_scene(case, 3)
        try:
            np.testing.assert_allclose(update(1.5), [1.5, 0])
            self.assertEqual(fig.axes[0].get_xlim(), fig.axes[1].get_xlim())
            self.assertEqual(fig.axes[0].get_ylim(), fig.axes[1].get_ylim())
            self.assertEqual(fig.axes[0].get_aspect(), 1)
            self.assertEqual(fig.axes[1].get_aspect(), 1)
            fig.canvas.draw()
            legend = fig.legends[0].get_window_extent(fig.canvas.get_renderer())
            self.assertLess(legend.y1, min(ax.get_window_extent().y0 for ax in fig.axes))
            self.assertEqual(len(fig.legends[0].get_texts()), 9)
            all_mode_lines = len(fig.axes[0].lines)
            update(3)
            truth_dot = fig.axes[0].lines[2]
            np.testing.assert_allclose(truth_dot.get_xdata(), [3])
        finally:
            plt.close(fig)
        fig, _ = create_scene(case, 3, "top1")
        try:
            self.assertEqual(len(fig.axes[0].lines), all_mode_lines - 10)
            self.assertEqual(len(fig.legends[0].get_texts()), 4)
        finally:
            plt.close(fig)

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "ffmpeg/ffprobe required")
    def test_mp4_frame_count_dimensions_and_overwrite_protection(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "comparison.mp4"
            result = render_video(example(), output, 3, fps=2, speed=3, hold=0, dpi=50)
            probe = json.loads(subprocess.check_output([
                "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                "stream=width,height,nb_frames,pix_fmt", "-of", "json", str(output)]))
            stream = probe["streams"][0]
            self.assertEqual((stream["width"], stream["height"]), (800, 450))
            self.assertEqual(int(stream["nb_frames"]), result["frames"])
            self.assertEqual(stream["pix_fmt"], "yuv420p")
            self.assertGreater(output.stat().st_size, 1000)
            with self.assertRaises(FileExistsError):
                render_video(example(), output, 3)
            self.assertFalse(list(Path(temporary).glob("*.partial.mp4")))


if __name__ == "__main__":
    unittest.main()
