import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from grassseghb_vision.runtime_core import (
    center_crop,
    load_preprocess,
    prediction_from_logits,
    prepare_image,
)


class RuntimeCoreTests(unittest.TestCase):
    def test_center_crop_removes_symmetric_horizontal_sides(self) -> None:
        frame = np.zeros((4, 8, 3), dtype=np.uint8)
        frame[:, :, 0] = np.arange(8, dtype=np.uint8)
        cropped = center_crop(frame, 1.0)
        self.assertEqual(cropped.shape, (4, 4, 3))
        np.testing.assert_array_equal(cropped[0, :, 0], np.asarray([2, 3, 4, 5]))

    def test_prepare_image_uses_rgb_chw_batch(self) -> None:
        try:
            import cv2  # noqa: F401
        except ImportError:
            self.skipTest("OpenCV is not installed in the host-only test runtime")
        frame = np.zeros((2, 2, 3), dtype=np.uint8)
        frame[:, :, 0] = 255  # BGR blue becomes RGB channel 2.
        config = {
            "height": 2,
            "width": 2,
            "mean": [0.0, 0.0, 0.0],
            "std": [1.0, 1.0, 1.0],
        }
        tensor = prepare_image(frame, config)
        self.assertEqual(tensor.shape, (1, 3, 2, 2))
        np.testing.assert_array_equal(tensor[0, 0], np.zeros((2, 2)))
        np.testing.assert_array_equal(tensor[0, 2], np.ones((2, 2)))

    def test_mowable_mask_requires_both_heads_and_confidence(self) -> None:
        lawn = np.asarray(
            [[[[0.0, 3.0], [0.0, 0.2]], [[3.0, 0.0], [3.0, 0.0]]]],
            dtype=np.float32,
        )
        cover = np.asarray(
            [
                [
                    [[3.0, 3.0], [0.0, 0.2]],
                    [[0.0, 0.0], [3.0, 0.0]],
                    [[0.0, 0.0], [0.0, 0.0]],
                ]
            ],
            dtype=np.float32,
        )
        prediction = prediction_from_logits(
            lawn,
            cover,
            min_lawn_confidence=0.70,
            min_cover_none_confidence=0.70,
        )
        expected = np.asarray([[255, 0], [0, 0]], dtype=np.uint8)
        np.testing.assert_array_equal(prediction.mowable_mask, expected)

    def test_preprocess_file_validation(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "preprocess.json"
            path.write_text(
                json.dumps(
                    {
                        "color_order": "RGB",
                        "geometry": "center_crop_to_model_aspect_then_resize",
                        "height": 512,
                        "width": 672,
                        "mean": [0.1, 0.2, 0.3],
                        "std": [0.4, 0.5, 0.6],
                    }
                ),
                encoding="utf-8",
            )
            config = load_preprocess(path)
            self.assertEqual(config["width"], 672)


if __name__ == "__main__":
    unittest.main()
