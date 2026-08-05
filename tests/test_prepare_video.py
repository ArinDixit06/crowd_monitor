import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from data.prepare_video import find_frame_files, stitch_frames_to_mp4


class PrepareVideoTests(unittest.TestCase):
    def test_frames_are_naturally_ordered_and_stitched_to_mp4(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            frame_directory = root / "frames"
            frame_directory.mkdir()
            for index in (10, 2, 1):
                image = np.full((12, 16, 3), index, dtype=np.uint8)
                self.assertTrue(
                    cv2.imwrite(str(frame_directory / f"frame_{index}.png"), image)
                )

            self.assertEqual(
                [path.name for path in find_frame_files(frame_directory)],
                ["frame_1.png", "frame_2.png", "frame_10.png"],
            )
            output = stitch_frames_to_mp4(frame_directory, root / "dataset.mp4", fps=5)

            capture = cv2.VideoCapture(str(output))
            try:
                self.assertTrue(capture.isOpened())
                self.assertEqual(int(capture.get(cv2.CAP_PROP_FRAME_COUNT)), 3)
                self.assertAlmostEqual(capture.get(cv2.CAP_PROP_FPS), 5.0)
            finally:
                capture.release()


if __name__ == "__main__":
    unittest.main()
