import statistics
import unittest

from utils.config import DATASET_CONFIGS
from utils.dataset_utils import order_for_sampling


class Rows:

    def __init__(self, rows):
        self.rows = list(rows)

    def __len__(self):
        return len(self.rows)

    def __iter__(self):
        return iter(self.rows)

    def select(self, indices):
        return Rows(self.rows[i] for i in indices)


def ids(data):
    return [row["id"] for row in data]


SORTED = Rows(
    {"id": f"q{i}", "difficulty": 9.0 - 8.0 * i / 999} for i in range(1000)
)
SEEDED = {"shuffle_seed": 7, "shuffle_key": "id"}


class OrderForSamplingTest(unittest.TestCase):
    def test_no_seed_keeps_stored_order(self):
        data, info = order_for_sampling(SORTED, {})
        self.assertIsNone(info)
        self.assertEqual(ids(data), ids(SORTED))

    def test_seeded_order_is_a_permutation(self):
        data, info = order_for_sampling(SORTED, SEEDED)
        self.assertEqual(info, SEEDED)
        self.assertEqual(sorted(ids(data)), sorted(ids(SORTED)))
        self.assertNotEqual(ids(data), ids(SORTED))

    def test_order_depends_on_identity_not_stored_order(self):
        forward, _ = order_for_sampling(SORTED, SEEDED)
        backward, _ = order_for_sampling(Rows(reversed(SORTED.rows)), SEEDED)
        self.assertEqual(ids(forward), ids(backward))

    def test_seed_changes_the_order(self):
        a, _ = order_for_sampling(SORTED, SEEDED)
        b, _ = order_for_sampling(SORTED, {"shuffle_seed": 8})
        self.assertNotEqual(ids(a), ids(b))

    def test_leading_slice_represents_the_whole(self):
        overall = statistics.fmean(r["difficulty"] for r in SORTED)
        stored_first = statistics.fmean(r["difficulty"] for r in SORTED.rows[:200])
        data, _ = order_for_sampling(SORTED, SEEDED)
        seeded_first = statistics.fmean(r["difficulty"] for r in data.rows[:200])
        self.assertGreater(stored_first - overall, 3.0)
        self.assertLess(abs(seeded_first - overall), 0.5)

    def test_smaller_subset_is_inside_larger(self):
        data, _ = order_for_sampling(SORTED, SEEDED)
        self.assertTrue(set(ids(data)[:200]) <= set(ids(data)[:500]))

    def test_missing_key_is_a_clear_error(self):
        with self.assertRaises(KeyError):
            order_for_sampling(Rows([{"question": "x"}]), SEEDED)

    def test_omni_math_2_is_seeded(self):
        config = DATASET_CONFIGS["omni-math-2"]
        self.assertIsNotNone(config.get("shuffle_seed"))
        self.assertEqual(config.get("shuffle_key"), "id")


if __name__ == "__main__":
    unittest.main()
