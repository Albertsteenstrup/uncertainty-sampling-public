import unittest


class GraniteRegistrationTest(unittest.TestCase):
    def test_registry_and_family(self):
        from utils.config import MODEL_PATHS, get_model_family
        self.assertEqual(MODEL_PATHS["granite-4.2-3b"], "ibm-granite/granite-4.2-3b")
        self.assertEqual(get_model_family("granite-4.2-3b"), "qwen3")
        self.assertEqual(get_model_family("qwen3-0.6b"), "qwen3")

    def test_thinking_budget(self):
        from utils.reasoning_types import supports_thinking_budget
        self.assertTrue(supports_thinking_budget("granite-4.2-3b"))
        self.assertTrue(supports_thinking_budget("deepseek-r1-distill-qwen-1.5b"))
        self.assertFalse(supports_thinking_budget("llama-3.2-1b"))

    def test_chat_template_type(self):
        try:
            from utils.model_utils import get_model_type
        except ModuleNotFoundError as exc:
            self.skipTest(str(exc))
        self.assertEqual(get_model_type("granite-4.2-3b"), "qwen3")
        self.assertEqual(get_model_type("llama-3.2-1b"), "other")


if __name__ == "__main__":
    unittest.main()
