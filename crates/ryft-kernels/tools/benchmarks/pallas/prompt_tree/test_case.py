"""Check the conversion from the global control's 64-row visits to Pallas tensor core rows."""

import unittest

import numpy as np

from case import _merge_rows


class CaseTest(unittest.TestCase):
    def test_merge_rows(self):
        # The first pair shares one tile. The second fills an entire window with alternating visits.
        slots = np.full((4, 2, 256), 91, dtype=np.uint8)
        slots[0, 0, :2] = [1, 5]
        slots[1, 0, :2] = [2, 5]
        slots[1, 1, 0] = 0
        slots[2, 1, :128] = np.arange(0, 256, 2)
        slots[3, 1, :128] = np.arange(1, 256, 2)
        counts = np.array([[2, 0], [2, 1], [0, 128], [0, 128]], dtype=np.uint32)

        tiles, counts = _merge_rows(slots.reshape(4, -1), np.arange(256) < counts[..., None])
        self.assertEqual(tiles.dtype, np.uint8)
        self.assertEqual(counts.dtype, np.uint32)
        np.testing.assert_array_equal(counts, [[3, 1], [0, 256]])
        np.testing.assert_array_equal(tiles[0, :3], [1, 2, 5])
        self.assertEqual(tiles[0, 256], 0)
        np.testing.assert_array_equal(tiles[1, 256:], np.arange(256))


if __name__ == "__main__":
    unittest.main()
