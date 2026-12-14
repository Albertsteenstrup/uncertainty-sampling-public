import unittest

from utils.answer_extraction import EXTRACTION_PROTOCOL, extract_final_answer
from utils.reasoning_pipeline import build_result_entry, evaluate_response
from utils.reasoning_types import GenerationResult


class AnswerExtractionTest(unittest.TestCase):
    def check_answer(self, text, answer, task="math"):
        result = extract_final_answer(text, task)
        self.assertEqual(result.answer, answer)
        self.assertEqual(result.status, "parsed")
        self.assertEqual(text[result.start:result.end], answer)
        self.assertEqual(result.protocol, EXTRACTION_PROTOCOL)
        return result

    def test_exact_saved_llama_prose_recovers_an_existing_span(self):
        self.check_answer("So, the robe takes 3 bolts of fiber in total.", "3")
        self.check_answer("Reasoning: 16, 3, 4, 2.\n\nTherefore, Janet makes $18 every day at the farmers' market.", "18")
        self.check_answer("Therefore, Janet makes $0 every day at the farmers' market.", "0")

    def test_final_declarations_preserve_decimals_signs_and_thousands(self):
        for text, answer in (("The answer is 12.5.", "12.5"), ("Final answer: -2.25.", "-2.25"),
                             ("Therefore, the total is $1,234.", "1,234"), ("\n\n$18$\n", "18")):
            with self.subTest(text=text):
                self.check_answer(text, answer)

    def test_boxed_expressions_are_preserved_and_thinking_boxes_are_ignored(self):
        self.check_answer(r"<think>\boxed{7}</think>" + "\n" + r"\boxed{(3, \frac{\pi}{2})}",
                          r"(3, \frac{\pi}{2})", "math_boxed")
        for text in (r"<think>\boxed{18}", r"<think>\boxed{18}</think>No final answer."):
            self.assertIsNone(extract_final_answer(text, "math").answer)

    def test_ambiguous_expressions_and_qualifiers_are_not_reduced_to_a_number(self):
        for text in ("Therefore, it is 18 or 0.", "The answer is 1/2.", "Therefore, it is 2 π.",
                     "Therefore, the result is x - 2.", "Therefore, it is not 18.",
                     "Therefore, it is at least 18.", "The answer is 50 percent."):
            with self.subTest(text=text):
                result = extract_final_answer(text, "math")
                self.assertIsNone(result.answer)
                self.assertEqual(result.status, "ambiguous_answer")

    def test_no_conclusion_incomplete_box_and_truncation_remain_excluded(self):
        self.assertEqual(extract_final_answer("Calculating 16 minus 3...", "math").status, "missing_answer")
        self.assertEqual(extract_final_answer(r"\boxed{18} then \boxed{", "math").status, "incomplete_box")
        for text in (r"Then, $ T = \sum_{m=2}^\infty \left( \frac{1}{m", r"\boxed{18}"):
            result = extract_final_answer(text, "math", truncated=True)
            self.assertIsNone(result.answer)
            self.assertEqual(result.status, "truncated")

    def test_magnitudes_and_relations_do_not_become_exact_scalars(self):
        for text in ("The answer is 18 million.",
                     "Therefore, the answer is less than 18.",
                     "The answer is greater than 18.",
                     "The answer is 18 squared.",
                     "Therefore, the result is 3 dozen."):
            with self.subTest(text=text):
                result = extract_final_answer(text, "math")
                self.assertIsNone(result.answer)
                self.assertEqual(result.status, "ambiguous_answer")

    def test_nested_box_evidence_points_to_the_returned_outer_content(self):
        self.check_answer(r"Reasoning.\n\boxed{\boxed{18}}", r"\boxed{18}", "math_boxed")

    def test_same_answer_extraction_is_independent_of_reference_and_model(self):
        text = "Therefore, Janet makes $0 every day at the farmers' market."
        for model in ("llama-3.2-1b", "qwen2.5-0.5b", "deepseek-r1-distill-qwen-1.5b"):
            for reference in ("0", "18"):
                result = evaluate_response(text, reference, "math", model)
                self.assertEqual(result.predicted_answer, "0")
                self.assertEqual(result.is_correct, reference == "0")
        self.assertIsNone(evaluate_response(text, "0", "math", "llama-3.2-1b", truncated=True).predicted_answer)

    def test_generation_record_stores_the_protocol_and_original_text_evidence(self):
        text = "The answer is 12.5."
        sample = {"index": 0, "question": "total?", "ground_truth": "12.5", "reference_answer": "12.5", "prompt": "total?"}
        result = evaluate_response(text, "12.5", "math", "llama-3.2-1b")
        row = build_result_entry(sample, GenerationResult(text, "stop", 8), result, {})
        self.assertEqual(row["answer_extraction_protocol"], EXTRACTION_PROTOCOL)
        evidence = row["answer_extraction_evidence"]
        self.assertEqual(row["model_response"][evidence["start"]:evidence["end"]], "12.5")
