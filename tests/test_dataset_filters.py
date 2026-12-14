import unittest

from utils.dataset_utils import DATASET_FILTERS

eligible = DATASET_FILTERS["omni_math_2"]


class OmniMath2EligibilityTest(unittest.TestCase):
    def test_untagged_number_answer_is_kept(self):
        self.assertTrue(eligible({"answer": "42", "tags": []}))
        self.assertTrue(eligible({"answer": "3.5"}))

    def test_non_number_answer_is_dropped(self):
        self.assertFalse(eligible({"answer": "\\frac{1}{2}", "tags": []}))
        self.assertFalse(eligible({"answer": None, "tags": []}))

    def test_tagged_problems_are_dropped_even_with_a_number_answer(self):
        for tags in (["estimation"], ["image"], ["proof"], ["should delete", "duplicate"]):
            with self.subTest(tags=tags):
                self.assertFalse(eligible({"answer": "42", "tags": tags}))


if __name__ == "__main__":
    unittest.main()
