import math
import contextlib
import io
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
import pandas as pd
from tokenizers import Tokenizer, decoders, models
from transformers import PreTrainedTokenizerFast

from scripts import calculate_uncertainties as scoring
from tests.test_epistemic import tiny_model
from utils.config import SegmentStrategy
from utils.reasoning_pipeline import build_result_entry, build_generation_audit
from utils.reasoning_types import EvaluationResult, GenerationResult, TRUNCATION_POLICY
from utils.sampling import get_sampler
from utils.token_replay import response_tokens, validate_generation_greedy
from utils.vllm_utils import generate_vllm_responses
from utils.io_utils import load_results, save_results


def tokenizer():
    backend = Tokenizer(models.BPE(
        {"A": 0, "\n": 1, "\n\n": 2, "B": 3, "Q": 4,
         "<think>": 5, "</think>": 6, "<eos>": 7, "<unk>": 8},
        merges=[("\n", "\n")], unk_token="<unk>",
    ))
    backend.decoder = decoders.Fuse()
    tok = PreTrainedTokenizerFast(
        tokenizer_object=backend, eos_token="<eos>", unk_token="<unk>"
    )
    tok.add_tokens(["<think>", "</think>"])
    return tok


class TokenReplayTest(unittest.TestCase):
    def setUp(self):
        self.tok = tokenizer()
        self.entry = {"question": "Q", "model_response": "A\n\nB",
                      "reasoning_trace": "A\n", "final_answer": "\nB",
                      "split_result": {"success": True}}

    def test_split_inside_bpe_token_does_not_create_tokens_or_change_scores(self):
        model = tiny_model(False)
        out = scoring.process_entry(
            self.entry, model, self.tok, torch.device("cpu"),
            {"mode": "question"}, "qwen3", [SegmentStrategy.TOKEN],
            {"entropy"}, sampler=get_sampler("greedy"),
        )
        self.assertNotIn("error", out)
        self.assertEqual(out["reasoning_token_count"], 1)
        self.assertEqual(out["scored_token_count"], 3)
        self.assertEqual(out["final_answer_tokens"], ["\n\n", "B"])
        self.assertEqual(out["segmentations"]["token"]["segment_tokens"], [["A"]])
        with torch.no_grad():
            logits = model(input_ids=torch.tensor([[4, 0, 2, 3]])).logits[0, 0].double()
            p = logits.softmax(-1)
            expected = -(p * p.log()).sum().item()
        self.assertAlmostEqual(
            out["segmentations"]["token"]["segment_entropies"][0], expected, places=5
        )

    def test_noncanonical_generated_ids_are_preserved_and_only_eos_is_omitted(self):
        self.entry.update(prompt_token_ids=[4], output_token_ids=[0, 1, 1, 3, 7])
        got = response_tokens(self.entry, self.tok, [4])
        self.assertEqual(got.ids, [0, 1, 1, 3])
        self.assertEqual(got.reasoning_count, 2)
        self.assertEqual(got.provenance["mode"], "generation_ids")
        self.assertTrue(got.provenance["omitted_terminal_stop"])

    def test_budget_forcing_removes_only_effective_entropy_at_the_forced_token(self):
        model = tiny_model(False)
        entry = {"question": "Q", "prompt_token_ids": [4],
                 "output_token_ids": [5, 0, 0, 6, 3],
                 "model_response": "<think>AA</think>B",
                 "reasoning_trace": "<think>AA</think>", "final_answer": "B",
                 "thinking_budget_forced_positions": [3],
                 "split_result": {"success": True}}
        args = (entry, model, self.tok, torch.device("cpu"),
                {"mode": "question", "thinking_token_budget": 2}, "qwen3",
                [SegmentStrategy.TOKEN], {"entropy", "entropy_scaled", "entropy_effective"})
        out = scoring.process_entry(*args, sampler=get_sampler("topp0.95-t0.6"))
        self.assertNotIn("error", out)
        seg = out["segmentations"]["token"]
        self.assertEqual(seg["segment_entropies_effective"][3], 0.)
        self.assertGreater(seg["segment_entropies_scaled"][3], 0.)
        self.assertGreater(seg["segment_entropies_effective"][2], 0.)
        with torch.no_grad():
            logits = model(input_ids=torch.tensor([[4, 5, 0, 0, 6, 3]])).logits[0, 3].double()
            p = logits.softmax(-1)
        self.assertAlmostEqual(seg["segment_entropies"][3], -(p*p.log()).sum().item(), places=5)
        entry["thinking_budget_forced_positions"] = [2]
        self.assertIn("Saved forcing positions differ", scoring.process_entry(
            *args, sampler=get_sampler("topp0.95-t0.6"))["error"])

    def test_wrong_prompt_and_wrong_decoded_response_fail(self):
        self.entry.update(prompt_token_ids=[4], output_token_ids=[0, 2, 3])
        with self.assertRaisesRegex(ValueError, "prompt IDs differ"):
            response_tokens(self.entry, self.tok, [0, 4])
        self.entry["output_token_ids"] = [0, 3]
        with self.assertRaisesRegex(ValueError, "do not decode"):
            response_tokens(self.entry, self.tok, [4])

    def test_scoring_uses_the_models_unregistered_eos_declaration(self):
        self.tok.add_tokens(["<eom>"])
        stop = self.tok.convert_tokens_to_ids("<eom>")
        self.assertNotIn(stop, self.tok.all_special_ids)
        model = tiny_model(False)
        model.generation_config.eos_token_id = [stop]
        entry = {"question": "Q", "prompt_token_ids": [4],
                 "output_token_ids": [0, 3, stop], "model_response": "AB",
                 "reasoning_trace": "A", "final_answer": "B",
                 "finish_reason": "stop", "truncated": False,
                 "split_result": {"success": True}}
        out = scoring.process_entry(
            entry, model, self.tok, torch.device("cpu"), {"mode": "question"},
            "other", [SegmentStrategy.TOKEN], {"entropy"})
        self.assertNotIn("error", out)
        self.assertEqual(out["reasoning_token_count"], 1)
        self.assertEqual(out["final_answer_tokens"], ["B"])
        self.assertEqual(entry["output_token_ids"], [0, 3, stop])

    def test_stream_buffered_terminal_bytes_keep_every_generated_token(self):
        backend = Tokenizer(models.BPE(
            {"Q": 0, "A": 1, "\u0120\u00c3": 2, "\u00a9": 3,
             "<eos>": 4, "<unk>": 5}, [], unk_token="<unk>"))
        backend.decoder = decoders.ByteLevel()
        tok = PreTrainedTokenizerFast(
            tokenizer_object=backend, eos_token="<eos>", unk_token="<unk>")
        entry = {"question": "Q", "prompt_token_ids": [0],
                 "output_token_ids": [1, 2], "model_response": "A",
                 "reasoning_trace": "A", "final_answer": "",
                 "finish_reason": "length", "truncated": True,
                 "split_result": {"success": True}}
        got = response_tokens(entry, tok, [0])
        self.assertEqual(got.ids, [1, 2])
        self.assertEqual(got.reasoning_count, 2)
        self.assertEqual(got.offsets, [(0, 1), (1, 1)])
        self.assertEqual(got.provenance["terminal_stream_buffer"]["token_positions"], [1])
        self.assertEqual(entry["model_response"], "A")
        self.assertEqual(entry["output_token_ids"], [1, 2])

        for changes in ({"model_response": "", "reasoning_trace": ""},
                        {"output_token_ids": [1, 1]},
                        {"finish_reason": "stop"}, {"truncated": False},
                        {"prompt_token_ids": [1]}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                response_tokens({**entry, **changes}, tok, [0])

        stopped = {**entry, "output_token_ids": [1, 2, 4], "finish_reason": "stop", "truncated": False}
        got_stop = response_tokens(stopped, tok, [0])
        self.assertEqual(got_stop.ids, [1, 2])
        self.assertTrue(got_stop.provenance["omitted_terminal_stop"])
        self.assertEqual(got_stop.provenance["terminal_stream_buffer"]["token_positions"], [1])

    def test_scoring_buffered_token_uses_its_exact_id_and_original_context(self):
        backend = Tokenizer(models.BPE(
            {"Q": 0, "A": 1, "\u0120\u00c3": 2, "<unk>": 3}, [], unk_token="<unk>"))
        backend.decoder = decoders.ByteLevel()
        tok = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="<unk>")
        entry = {"question": "Q", "prompt_token_ids": [0],
                 "output_token_ids": [1, 2], "model_response": "A",
                 "reasoning_trace": "A", "final_answer": "",
                 "finish_reason": "length", "truncated": True,
                 "split_result": {"success": True}}
        model = tiny_model(False)
        out = scoring.process_entry(
            entry, model, tok, torch.device("cpu"), {"mode": "question"},
            "qwen2.5", [SegmentStrategy.TOKEN], {"entropy"})
        self.assertNotIn("error", out)
        self.assertEqual(out["reasoning_token_count"], 2)
        with torch.no_grad():
            logits = model(input_ids=torch.tensor([[0, 1, 2]])).logits[0, :2].double()
            p = logits.softmax(-1)
            expected = (-(p * p.log()).sum(-1)).tolist()
        actual = out["segmentations"]["token"]["segment_entropies"][:2]
        self.assertEqual(len(actual), 2)
        for got, want in zip(actual, expected):
            self.assertAlmostEqual(got, want, places=5)

    def test_generation_result_keeps_token_evidence_in_persisted_row(self):
        evidence = [{"token_id": 0, "selected_logprob": -0.1, "top_logprob": -0.1}]
        generation = GenerationResult("A", "stop", 1, [4], [0], evidence)
        sample = {"index": 0, "question": "Q", "ground_truth": "A",
                  "reference_answer": "A", "prompt": "Q"}
        row = build_result_entry(sample, generation, EvaluationResult("A", True, "parsed"), {})
        self.assertEqual(row["prompt_token_ids"], [4])
        self.assertEqual(row["output_token_ids"], [0])
        self.assertEqual(row["generation_greedy_logprobs"], evidence)

    def test_legacy_scores_are_not_silently_reused_after_replay_fix(self):
        entry = {"segmentations": {"token": {"segment_entropies": [0.1, 0.2]}}}
        self.assertFalse(scoring.already_done(entry, [SegmentStrategy.TOKEN], {"entropy"}))
        entry["token_replay"] = None
        self.assertFalse(scoring.already_done(entry, [SegmentStrategy.TOKEN], {"entropy"}))
        entry["token_replay"] = {"version": 1}
        self.assertTrue(scoring.already_done(entry, [SegmentStrategy.TOKEN], {"entropy"}))

    def test_interruption_keeps_finished_row_and_resume_only_scores_missing_row(self):
        rows = [dict(self.entry, index=i) for i in range(2)]
        model = tiny_model(False)
        original = scoring.process_entry

        def interrupt_second(entry, *args, **kwargs):
            if entry["index"] == 1:
                raise KeyboardInterrupt("simulated interruption")
            return original(entry, *args, **kwargs)

        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
            path = str(Path(directory) / "resume.pkl")
            save_results({"metadata": {}, "results": pd.DataFrame(rows)}, path)
            args = (path, model, self.tok, torch.device("cpu"), {"mode": "question"},
                    "qwen3", [SegmentStrategy.TOKEN], {"entropy"})
            with patch.object(scoring, "process_entry", side_effect=interrupt_second), self.assertRaises(KeyboardInterrupt):
                scoring.process_file(*args)
            partial = load_results(path)
            p = partial["metadata"]["uncertainty_processing"]
            self.assertEqual(p["samples_ready"], 1)
            self.assertTrue(p["checkpoint_partial"])
            first = partial["results"].iloc[0]["segmentations"]
            with patch.object(scoring, "process_entry", wraps=original) as called:
                ok, exceeded = scoring.process_file(*args)
            self.assertTrue(ok)
            self.assertFalse(exceeded)
            self.assertEqual(called.call_count, 1)
            self.assertEqual(called.call_args.args[0]["index"], 1)
            result = load_results(path)
            p = result["metadata"]["uncertainty_processing"]
            self.assertEqual(p["samples_ready"], 2)
            self.assertEqual(p["samples_processed"], 1)
            self.assertEqual(p["samples_skipped"], 1)
            self.assertFalse(p["checkpoint_partial"])
            self.assertEqual(result["results"].iloc[0]["segmentations"], first)

    def test_failed_serialization_keeps_previous_checkpoint_readable(self):
        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
            path = Path(directory) / "atomic.pkl"
            self.assertTrue(save_results({"metadata": {"version": "old"}, "results": pd.DataFrame([{"x": 1}])}, str(path)))
            original = path.read_bytes()
            meta = path.with_name("atomic_metadata.json")
            original_meta = meta.read_bytes()
            with patch("utils.io_utils.json.dump", side_effect=OSError("disk full")):
                self.assertFalse(save_results({"metadata": {}, "results": pd.DataFrame([{"x": 2}])}, str(path)))
            self.assertEqual(path.read_bytes(), original)
            self.assertEqual(meta.read_bytes(), original_meta)
            self.assertEqual(load_results(str(path))["results"].iloc[0]["x"], 1)

    def test_interrupted_rescoring_does_not_reuse_old_rows_as_new_settings(self):
        for change in ("timing", "skip", "force"):
            with self.subTest(change=change), tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
                path = str(Path(directory) / "copied-reference.pkl")
                save_results({"metadata": {}, "results": pd.DataFrame(
                    [dict(self.entry, index=i) for i in range(2)])}, path)
                args = (path, tiny_model(False), self.tok, torch.device("cpu"),
                        {"mode": "question"}, "qwen3", [SegmentStrategy.TOKEN], {"entropy", "epistemic"})
                scoring.process_file(*args)
                original = scoring.process_entry
                def interrupt_second(entry, *a, **kw):
                    if entry["index"] == 1:
                        raise KeyboardInterrupt("allocation ended")
                    return original(entry, *a, **kw)
                settings = {"record_timing": change == "timing"}
                if change == "skip":
                    settings["epistemic_skip_bounds"] = (0.01, 0.99)
                with patch.object(scoring, "process_entry", side_effect=interrupt_second), self.assertRaises(KeyboardInterrupt):
                    scoring.process_file(*args, **settings, force=change == "force")
                partial = load_results(path)
                self.assertEqual(partial["metadata"]["uncertainty_processing"]["samples_ready"], 1)
                first = partial["results"].iloc[0].to_dict()
                with patch.object(scoring, "process_entry", wraps=original) as called:
                    ok, exceeded = scoring.process_file(*args, **settings)
                self.assertTrue(ok)
                self.assertFalse(exceeded)
                self.assertEqual(called.call_count, 1)
                self.assertEqual(called.call_args.args[0]["index"], 1)
                saved = load_results(path)
                processing = saved["metadata"]["uncertainty_processing"]
                self.assertEqual((processing["samples_skipped"], processing["samples_processed"], processing["samples_ready"]), (1, 1, 2))
                self.assertEqual(saved["results"].iloc[0]["segmentations"], first["segmentations"])
                if change == "timing":
                    self.assertGreater(saved["results"].iloc[1]["uncertainty_timing"]["forward_seconds"], 0)

    def test_either_generation_limit_truncates_and_overlap_is_counted_once(self):
        sample = {"index": 0, "question": "Q", "ground_truth": "B",
                  "reference_answer": "B", "prompt": "Q"}
        rows = []
        for finish, forced, reasons in [
            ("stop", [], []),
            ("stop", [3], ["thinking_budget"]),
            ("length", [], ["total_length"]),
            ("length", [3], ["thinking_budget", "total_length"]),
        ]:
            generation = GenerationResult("B", finish, 5,
                                          thinking_budget_forced_positions=forced)
            row = build_result_entry(sample, generation, EvaluationResult("B", True, "parsed"), {})
            self.assertEqual(row["truncation_reasons"], reasons)
            self.assertEqual(row["truncated"], bool(reasons))
            self.assertEqual(row["truncation_policy"], TRUNCATION_POLICY)
            rows.append(row)
        audit = build_generation_audit(rows)
        self.assertEqual(audit["truncated"], 3)
        self.assertEqual(audit["truncation_rate"], 0.75)
        self.assertEqual(audit["completed"], 1)
        self.assertEqual(audit["truncation_reasons"]["thinking_budget"], 2)
        self.assertEqual(audit["truncation_reasons"]["total_length"], 2)


class GenerationGreedyTest(unittest.TestCase):
    def setUp(self):
        self.tok = tokenizer()
        self.entry = {"prompt_token_ids": [4], "output_token_ids": [5, 0, 0, 6, 3]}
        self.entry["generation_greedy_logprobs"] = [
            {"token_id": i, "selected_logprob": -0.1, "top_logprob": -0.1}
            for i in self.entry["output_token_ids"]
        ]
        self.entry["generation_greedy_logprobs"][3]["selected_logprob"] = -30.0

    def test_only_the_actual_budget_end_sequence_can_be_non_argmax(self):
        got = validate_generation_greedy(self.entry, self.tok, 2)
        self.assertEqual(got["forced_end_positions"], [3])
        self.assertEqual(got["unexpected_non_argmax_positions"], [])
        self.assertEqual(got["status"], "verified")
        self.entry["generation_greedy_logprobs"][1]["selected_logprob"] = -0.2
        with self.assertRaisesRegex(ValueError, "outside forced tokens"):
            validate_generation_greedy(self.entry, self.tok, 2)

    def test_missing_or_corrupt_evidence_cannot_verify_a_greedy_run(self):
        self.entry["generation_greedy_logprobs"].pop()
        with self.assertRaisesRegex(ValueError, "cover every token"):
            validate_generation_greedy(self.entry, self.tok, 2)
        self.entry.pop("generation_greedy_logprobs")
        self.assertEqual(validate_generation_greedy(self.entry, self.tok, 2)["status"], "unavailable")

    def test_raw_scoring_violation_remains_visible_when_backends_disagree(self):
        entry = {"prompt_token_ids": [4], "output_token_ids": [0],
                 "generation_greedy_logprobs": [{
                     "token_id": 0, "selected_logprob": math.log(0.51),
                     "top_logprob": math.log(0.51)}]}
        self.assertEqual(validate_generation_greedy(entry, self.tok, None)["status"], "verified")
        entropy = -(0.49 * math.log(0.49) + 0.51 * math.log(0.51))
        self.assertEqual(scoring.greedy_invariant_violations(
            {"entropy": torch.tensor([entropy])}, torch.tensor([math.log(0.49)])
        ), 1)


class VllmTokenRecordTest(unittest.TestCase):
    def test_adapter_keeps_decoder_ids_and_only_observes_greedy_probabilities(self):
        received = {}

        class Params:
            def __init__(self, **kwargs):
                received["sampling"] = kwargs

        class LLM:
            def __init__(self, **kwargs):
                received["engine"] = kwargs

            def get_tokenizer(self):
                return tokenizer()

            def chat(self, conversations, **kwargs):
                ids = received.get("fixture_ids", [0, 1, 1, 3])
                probs = [{i: SimpleNamespace(logprob=-0.1)} for i in ids]
                return [SimpleNamespace(prompt_token_ids=[4], outputs=[SimpleNamespace(
                    text=tokenizer().decode(ids), token_ids=ids,
                    finish_reason=received.get("fixture_finish", "length"),
                    logprobs=probs,
                )])]

        for name in ("greedy", "topp0.95-t0.6"):
            with self.subTest(sampler=name), patch(
                "utils.vllm_utils._load_vllm",
                return_value=(LLM, Params, Params, "0.31.0"),
            ):
                sampler = get_sampler(name)
                rows, meta = generate_vllm_responses(
                    ["Q"], model_name="qwen3-0.6b", model_path="Qwen/Qwen3-0.6B",
                    model_type="qwen3", sampler=sampler,
                    max_new_tokens=1024, answer_budget=256, enforce_eager=True,
                    max_model_len=2048,
                )
                row = rows[0][0]
                self.assertEqual(row.prompt_token_ids, [4])
                self.assertEqual(row.output_token_ids, [0, 1, 1, 3])
                self.assertEqual(row.text, "A\n\nB")
                self.assertEqual(meta["thinking_token_budget"], 1024)
                expected = {**sampler.to_vllm_kwargs(), "n": 1, "max_tokens": 1280,
                            "thinking_token_budget": 1024}
                if sampler.is_greedy:
                    expected["logprobs"] = 1
                    self.assertEqual([p["token_id"] for p in row.generation_greedy_logprobs], [0, 1, 1, 3])
                else:
                    self.assertIsNone(row.generation_greedy_logprobs)
                self.assertEqual(received["sampling"], expected)
                self.assertEqual(row.thinking_budget_forced_positions, [])

        received.update(fixture_ids=[5, 0, 0, 6, 3], fixture_finish="stop")
        for name in ("greedy", "topp0.95-t0.6"):
            with self.subTest(forced_sampler=name), patch(
                "utils.vllm_utils._load_vllm", return_value=(LLM, Params, Params, "0.31.0")
            ):
                rows, meta = generate_vllm_responses(
                    ["Q"], model_name="qwen3-0.6b", model_path="Qwen/Qwen3-0.6B",
                    model_type="qwen3", sampler=get_sampler(name), max_new_tokens=2,
                )
                self.assertEqual(rows[0][0].thinking_budget_forced_positions, [3])
                self.assertEqual(rows[0][0].finish_reason, "stop")
                self.assertEqual(meta["truncation_policy"], TRUNCATION_POLICY)
