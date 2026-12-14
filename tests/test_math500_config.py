import unittest

try:
    from utils.config import DATASET_CONFIGS
    from utils.reasoning_pipeline import evaluate_response, prepare_sample

    HAVE_DEPS = True
except ImportError:
    HAVE_DEPS = False

ROW = {
    "problem": "Convert the point $(0,3)$ in rectangular coordinates to polar coordinates.",
    "solution": "We have that $r = 3$. The angle is $\\frac{\\pi}{2}$, so the answer is "
                "$\\boxed{\\left( 3, \\frac{\\pi}{2} \\right)}.$",
    "answer": "\\left( 3, \\frac{\\pi}{2} \\right)",
    "subject": "Precalculus",
    "level": 2,
    "unique_id": "test/precalculus/807.json",
}


@unittest.skipUnless(HAVE_DEPS, "needs numpy")
class Math500ConfigTest(unittest.TestCase):
    def setUp(self):
        self.config = DATASET_CONFIGS["math-500"]

    def test_entry_points_at_math_500(self):
        self.assertEqual(self.config["path"], "HuggingFaceH4/MATH-500")
        self.assertEqual(self.config["split"], "test")
        self.assertEqual(self.config["question_key"], "problem")
        self.assertEqual(self.config["answer_key"], "answer")
        self.assertEqual(self.config["task_type"], "math_boxed")

    def test_the_full_math_entry_is_gone(self):
        self.assertNotIn("math", DATASET_CONFIGS)
        self.assertNotIn("hf_configs", self.config)

    def test_it_is_neither_filtered_nor_reordered(self):
        self.assertNotIn("dataset_filter", self.config)
        self.assertNotIn("shuffle_seed", self.config)

    def test_sample_takes_the_answer_column_as_ground_truth(self):
        sample = prepare_sample(0, ROW, self.config)
        self.assertEqual(sample["ground_truth"], ROW["answer"])
        self.assertEqual(sample["question"], ROW["problem"])
        self.assertEqual(
            sample["extra"],
            {"unique_id": ROW["unique_id"], "subject": "Precalculus", "level": 2},
        )

    def test_prompt_shows_the_problem_and_leaks_neither_answer_nor_solution(self):
        prompt = prepare_sample(0, ROW, self.config)["prompt"]
        self.assertIn(ROW["problem"], prompt)
        self.assertNotIn(ROW["answer"], prompt)
        self.assertNotIn("We have that", prompt)

    def score(self, response, answer=ROW["answer"]):
        return evaluate_response(response, answer, self.config["task_type"], "qwen3-0.6b")

    def test_a_correct_boxed_answer_scores_correct(self):
        result = self.score("Thinking it through, the answer is $\\boxed{\\left(3, \\frac{\\pi}{2}\\right)}$.")
        self.assertTrue(result.is_correct)
        self.assertEqual(result.answer_parse_status, "parsed")

    def test_dfrac_and_frac_agree(self):
        self.assertTrue(self.score("$\\boxed{\\dfrac{3}{2}}$", answer="\\frac{3}{2}").is_correct)

    def test_numbers_compare_as_numbers(self):
        self.assertTrue(self.score("$\\boxed{12.0}$", answer="12").is_correct)

    def test_a_wrong_answer_scores_wrong(self):
        self.assertFalse(self.score("$\\boxed{\\frac{3}{4}}$", answer="\\frac{3}{2}").is_correct)

    def test_a_response_without_a_box_is_not_scored_correct(self):
        self.assertFalse(self.score("The answer is 12.", answer="12").is_correct)


if __name__ == "__main__":
    unittest.main()
