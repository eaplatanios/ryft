"""Check the block lists against a mask evaluated for every pair of tokens."""

import unittest

import torch

from prompt_tree import block_lists


class BlockListsTest(unittest.TestCase):
    def test_block_lists(self):
        # Two prompts share 16 tokens, another starts at token 192 and the last token stands alone. The 1,000-token
        # chain makes full blocks and leaves the last block short.
        branches = torch.empty(256, dtype=torch.int64)
        branches[:16], branches[16:99], branches[99:192], branches[192:255], branches[255] = 192, 99, 192, 255, 256
        for ends in (branches, torch.full((1000,), 1000)):
            index = torch.arange(len(ends))
            mask = (index <= index[:, None]) & (index[:, None] < ends)
            for query_size, key_size in ((32, 32), (128, 128), (256, 128)):
                with self.subTest(tokens=len(ends), query_size=query_size, key_size=key_size):
                    padding = (0, -len(ends) % key_size, 0, -len(ends) % query_size)
                    blocks = torch.nn.functional.pad(mask, padding)
                    blocks = blocks.unflatten(1, (-1, key_size)).unflatten(0, (-1, query_size))
                    some, every = blocks.any(dim=3).any(dim=1), blocks.all(dim=3).all(dim=1)
                    lists = block_lists(ends, query_size, key_size)
                    self.assertTrue(all(x.is_contiguous() for x in lists))
                    counts, indices, full_counts, full_indices = lists
                    for row in range(len(some)):
                        partial = indices[0, 0, row, :counts[0, 0, row]]
                        full = full_indices[0, 0, row, :full_counts[0, 0, row]]
                        self.assertEqual(partial.tolist(), (some & ~every)[row].nonzero().flatten().tolist())
                        self.assertEqual(full.tolist(), every[row].nonzero().flatten().tolist())


if __name__ == "__main__":
    unittest.main()
