"""Answer key and answer agreement among repeated samples."""
import importlib.util
import math
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

try:
    import numpy as np

    _spec = importlib.util.spec_from_file_location("rq3_agreement", ROOT / "scripts/analysis/rq3_agreement.py")
    A = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(A)
    HAVE_DEPS = True
except ImportError:
    HAVE_DEPS = False


@unittest.skipUnless(HAVE_DEPS, "needs numpy, pandas, scipy and scikit-learn")
class AnswerKeyTest(unittest.TestCase):
    def test_same_number_in_different_formats(self):
        same = ["125", r"\$125", "$125$", r"\boxed{125}", "125.00", r"125 \text{ miles}", "125 dollars"]
        keys = {A.answer_key(s) for s in same}
        self.assertEqual(keys, {"num:125"})
        self.assertEqual(A.answer_key(r"\$2,\!971"), "num:2971")
        self.assertEqual(A.answer_key("25\\%"), "num:25")

    def test_latex_variants(self):
        self.assertEqual(A.answer_key(r"\left(3, \frac{\pi}{2}\right)"), A.answer_key(r"(3, \dfrac{\pi}{2})"))
        self.assertNotEqual(A.answer_key(r"(3, 0)"), A.answer_key(r"(3, \frac{\pi}{2})"))

    def test_expressions_and_missing(self):
        self.assertEqual(A.answer_key("3x"), "tex:3x")
        self.assertIsNone(A.answer_key(None))
        self.assertIsNone(A.answer_key(float("nan")))
        self.assertIsNone(A.answer_key("   "))


@unittest.skipUnless(HAVE_DEPS, "needs numpy, pandas, scipy and scikit-learn")
class AgreementTest(unittest.TestCase):
    def test_share_of_other_samples_with_an_answer(self):
        keys = np.array(["a", "a", "b", None, "a", "c", "c"], dtype=object)
        groups = np.array([1, 1, 1, 1, 1, 2, 2])
        out = A.agreement(keys, groups)
        np.testing.assert_allclose(out[[0, 1, 2, 4]], [2 / 3, 2 / 3, 0.0, 2 / 3])
        self.assertTrue(math.isnan(out[3]))
        np.testing.assert_allclose(out[[5, 6]], [1.0, 1.0])

    def test_single_answer_question_has_no_agreement(self):
        out = A.agreement(np.array(["a", None], dtype=object), np.array([1, 1]))
        self.assertTrue(np.isnan(out).all())

    def test_auc_with_ties(self):
        y = np.array([1, 1, 0, 0])
        self.assertAlmostEqual(A.auc(y, np.array([0.9, 0.5, 0.5, 0.1])), (1 + 1 + 0.5 + 1) / 4)


if __name__ == "__main__":
    unittest.main()
