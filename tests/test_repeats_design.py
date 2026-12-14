import contextlib
import io
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from utils import repeats as R


class DrawAndSeedTest(unittest.TestCase):
    def test_draw_is_fixed_nested_and_inside_the_500(self):
        for ds in ("gsm8k", "math-500"):
            ids, epi = R.draw_questions(ds)
            self.assertEqual((ids, epi), R.draw_questions(ds))
            self.assertEqual((len(ids), len(set(ids)), len(epi)), (200, 200, 100))
            self.assertTrue(set(epi) <= set(ids) and all(0 <= i < 500 for i in ids))
        self.assertNotEqual(R.draw_questions("gsm8k")[0], R.draw_questions("math-500")[0])

    def test_seeds_are_unique_across_benchmarks_and_far_from_1234(self):
        seeds = [R.sample_seed(ds, q, s) for ds in ("gsm8k", "math-500") for q in range(1319) for s in range(64)]
        self.assertEqual(len(seeds), len(set(seeds)))
        self.assertGreater(min(seeds), 1234 + 64)
        self.assertEqual(R.sample_seed("gsm8k", 7, 3), 1_007_003)
        with self.assertRaises(ValueError):
            R.sample_seed("gsm8k", 1, 1000)

    def test_token_limits_follow_the_production_setting_2_runs(self):
        self.assertEqual(R.token_limit("qwen3-0.6b", "math-500"), 4096)
        self.assertEqual(R.token_limit("deepseek-r1-distill-qwen-1.5b", "math-500"), 4096)
        self.assertEqual(R.token_limit("qwen3-0.6b", "gsm8k"), 3072)
        self.assertEqual(R.token_limit("llama-3.2-1b", "math-500"), 3072)
        with self.assertRaises(ValueError):
            R.token_limit("qwen2.5-0.5b", "gsm8k")
        self.assertEqual(R.token_limit("qwen2.5-0.5b", "gsm8k", 3072), 3072)

    def test_epistemic_subset_is_the_first_16_completed_samples(self):
        rows = [{"question_index": q, "sample_index": s, "truncated": s < 5} for q in (3, 9) for s in range(64)]
        rows += [{"question_index": 4, "sample_index": s, "truncated": s >= 10} for s in range(64)]
        chosen = R.epistemic_selection(rows, epistemic_ids=[3, 4])
        self.assertEqual([s for q, s in chosen if q == 3], list(range(5, 21)))
        self.assertEqual([s for q, s in chosen if q == 4], list(range(10)))
        self.assertFalse(any(q == 9 for q, _ in chosen))


class PerRequestSeedTest(unittest.TestCase):
    def test_each_prompt_gets_its_own_sampling_params_and_seed(self):
        from utils.sampling import get_sampler
        from utils.vllm_utils import generate_vllm_responses
        made = []

        class Params:
            def __init__(self, **kwargs):
                made.append(kwargs)

        class Tok:
            def encode(self, text, add_special_tokens=False):
                return [1]

        class LLM:
            def __init__(self, **kwargs):
                pass

            def get_tokenizer(self):
                return Tok()

            def chat(self, conversations, sampling_params=None, **kwargs):
                assert isinstance(sampling_params, list) and len(sampling_params) == len(conversations)
                return [SimpleNamespace(prompt_token_ids=[4], outputs=[SimpleNamespace(
                    text="4", token_ids=[2], finish_reason="stop", logprobs=None)]) for _ in conversations]

        with patch("utils.vllm_utils._load_vllm", return_value=(LLM, Params, Params, "0.31.0")):
            rows, meta = generate_vllm_responses(
                ["Q", "Q", "R"], model_name="llama-3.2-1b", model_path="x", model_type="other",
                sampler=get_sampler("topp0.95-t0.6"), max_new_tokens=8, seeds=[11, 12, 13])
        self.assertEqual([p["seed"] for p in made], [11, 12, 13])
        self.assertTrue(all(p["n"] == 1 for p in made))
        self.assertEqual(len(rows), 3)
        self.assertEqual(meta["vllm_sampling_params"]["seed"], "per request")
        with self.assertRaises(ValueError):
            generate_vllm_responses(["Q", "R"], model_name="llama-3.2-1b", model_path="x",
                                    sampler=get_sampler("topp0.95-t0.6"), seeds=[1, 1])
        with self.assertRaises(ValueError):
            generate_vllm_responses(["Q"], model_name="llama-3.2-1b", model_path="x",
                                    sampler=get_sampler("topp0.95-t0.6"), n=2, seeds=[1])


class Rq3ModeTest(unittest.TestCase):
    def test_rq3_mode_uses_the_draw_one_seed_per_sample_and_marks_the_epistemic_subset(self):
        from datasets import Dataset
        from scripts import pilot_variance as repeat
        from utils.io_utils import load_results
        from utils.reasoning_types import TRUNCATION_POLICY, GenerationResult
        from utils.sampling import get_sampler

        dataset = Dataset.from_list([{"question": f"What is {i}+1?", "answer": f"#### {i + 1}"} for i in range(600)])
        seen = {}

        def generate(prompts, **kwargs):
            seen.update(n=kwargs["n"], seeds=kwargs["seeds"], prompts=len(prompts), limit=kwargs["max_new_tokens"])
            out = []
            for s in kwargs["seeds"]:
                truncated = (s % 1000) < 3
                out.append([GenerationResult("4", "length" if truncated else "stop", 5, thinking_budget_forced_positions=[])])
            return out, {"n_per_prompt": 1, "truncation_policy": TRUNCATION_POLICY, "thinking_token_budget": None,
                         "sampling": get_sampler("topp0.95-t0.6").provenance()}

        with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()), \
                patch.dict(os.environ, {"HF_API_TOKEN": ""}), patch.object(repeat, "get_token", return_value=None), \
                patch.object(repeat, "load_raw_dataset", return_value=dataset), \
                patch.object(repeat, "generate_vllm_responses", side_effect=generate):
            args = SimpleNamespace(model="qwen3-0.6b", dataset="gsm8k", sampler="topp0.95-t0.6", seed=1234,
                                   n=64, sample_size=200, data_dir=folder, overwrite=False, no_thinking=False,
                                   max_new_tokens=3072, answer_budget=1024, rq3_design=True)
            repeat.main(args)
            data = load_results(str(Path(folder) / "qwen3-0.6b_gsm8k_repeats-topp0.95-t0.6.pkl"))
            with self.assertRaises(SystemExit):
                repeat.main(SimpleNamespace(**{**vars(args), "max_new_tokens": 4096, "overwrite": True}))
        ids, epi = R.draw_questions("gsm8k")
        df = data["results"]
        self.assertEqual((seen["n"], seen["prompts"], seen["limit"]), (1, 200 * 64, 3072))
        self.assertEqual(seen["seeds"][:2], [R.sample_seed("gsm8k", ids[0], 0), R.sample_seed("gsm8k", ids[0], 1)])
        self.assertEqual(sorted(set(df["question_index"])), ids)
        self.assertEqual(len(df), 12_800)
        self.assertTrue((df["seed"] == [R.sample_seed("gsm8k", q, s) for q, s in zip(df["question_index"], df["sample_index"])]).all())
        sel = df[df["epistemic_selected"]]
        self.assertEqual(sorted(set(sel["question_index"])), epi)
        self.assertEqual(sorted(set(sel["sample_index"])), list(range(3, 19)))
        self.assertEqual(data["metadata"]["rq3_design"]["question_draw"]["question_ids"], ids)
        with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()), \
                patch.dict(os.environ, {"HF_API_TOKEN": ""}), patch.object(repeat, "get_token", return_value=None), \
                patch.object(repeat, "load_raw_dataset", return_value=dataset), \
                patch.object(repeat, "generate_vllm_responses", side_effect=generate):
            repeat.main(SimpleNamespace(**{**vars(args), "data_dir": folder, "chunk": 2, "chunks": 8}))
            part = load_results(str(Path(folder) / "qwen3-0.6b_gsm8k_repeats-topp0.95-t0.6_part02of08.pkl"))
        pdf = part["results"]
        self.assertEqual(sorted(set(pdf["question_index"])), ids[50:75])
        self.assertEqual(len(pdf), 25 * 64)
        merged = df.set_index(["question_index", "sample_index"])
        for col in ("seed", "epistemic_selected"):
            self.assertTrue((pdf.set_index(["question_index", "sample_index"])[col] == merged.loc[pdf.set_index(["question_index", "sample_index"]).index, col]).all())
        self.assertEqual(R.question_chunk(ids, 7, 8), ids[175:200])
        completed, epistemic = R.scoring_subsets(data)
        self.assertEqual(len(completed["results"]), 200 * 61)
        self.assertEqual(len(epistemic["results"]), 100 * 16)
        self.assertFalse(completed["results"]["truncated"].any())


if __name__ == "__main__":
    unittest.main()


class GraniteRepeatsTest(unittest.TestCase):

    def test_granite_token_limits_follow_its_production_setting2_run(self):
        self.assertEqual(R.token_limit("granite-4.2-3b", "gsm8k"), 3072)
        self.assertEqual(R.token_limit("granite-4.2-3b", "math-500"), 4096)

    def test_pilot_variance_sets_granite_context_length(self):
        text = (Path(__file__).resolve().parents[1] / "scripts/pilot_variance.py").read_text()
        self.assertIn('common["max_model_len"] = 8192', text)
        self.assertIn('args.model.startswith("granite-4.2")', text)
