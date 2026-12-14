import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import pandas as pd

from utils.stats_utils import (
    build_feature_matrix, extract_uncertainty_traces, load_and_prepare, paper_profile_features,
)
from utils.analysis_inputs import join_final_labels, reasoning_token_values
from utils.correctness_judge import PINNED_MODEL, PROTOCOL, digest
from utils.io_utils import load_results, save_results
from utils.reasoning_pipeline import evaluate_response


class AnalysisRepairRegressionTest(unittest.TestCase):
    def test_answer_summary_cannot_change_a_reasoning_feature(self):
        frame = pd.DataFrame([{
            "reasoning_token_count": 4,
            "segmentations": {"token": {"segment_entropies": [0., 1., 2., 3., 1000.]}},
        }])
        result = extract_uncertainty_traces(frame, min_length=0)
        trace = result.iloc[0]["token.segment_entropies"]
        self.assertEqual(list(trace), [0., 1., 2., 3.])
        self.assertAlmostEqual(paper_profile_features(trace)["slope"], 1.)
        self.assertEqual(frame.iloc[0]["segmentations"]["token"]["segment_entropies"][-1], 1000.)

    def test_saved_llama_conclusions_recover_correct_and_wrong_answers(self):
        for answer, correct in (("18", True), ("0", False)):
            with self.subTest(answer=answer):
                text = f"Therefore, Janet makes ${answer} every day at the farmers' market."
                result = evaluate_response(text, "18", "math", "llama-3.2-1b")
                self.assertEqual(result.predicted_answer, answer)
                self.assertEqual(result.answer_parse_status, "parsed")
                self.assertEqual(result.is_correct, correct)

    def test_recorded_token_shape_is_checked_instead_of_blindly_dropping_last(self):
        for count, values in ((4, [1., 2., 3., 4.]), (True, [1., 2.]),
                              (None, [1.]), (4, [1., 2., float("nan"), 4., 0.])):
            with self.subTest(count=count, values=values), self.assertRaises(RuntimeError):
                reasoning_token_values({"reasoning_token_count": count, "segmentations": {
                    "token": {"segment_entropies": values}}}, "segment_entropies")

    def test_length_filter_counts_only_reasoning_tokens(self):
        frame = pd.DataFrame([{"reasoning_token_count": 4, "segmentations": {
            "token": {"segment_entropies": [0., 1., 2., 3., 1000.]}}}])
        self.assertTrue(extract_uncertainty_traces(frame, min_length=4).empty)


class FinalLabelJoinTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.source = self.root / "fixture.pkl"
        rows = [
            {"question": "half?", "reference_answer": "1/2", "predicted_answer": "0.5",
             "answer_parse_status": "parsed", "is_correct": False, "truncated": False},
            {"question": "half?", "reference_answer": "1/2", "predicted_answer": "7",
             "answer_parse_status": "parsed", "is_correct": False, "truncated": False},
            {"question": "half?", "reference_answer": "1/2", "predicted_answer": None,
             "answer_parse_status": "missing_answer", "is_correct": False, "truncated": False},
            {"question": "half?", "reference_answer": "1/2", "predicted_answer": "1/2",
             "answer_parse_status": "parsed", "is_correct": True, "truncated": True},
        ]
        for i, row in enumerate(rows):
            row.update(question_index=0, sample_index=i, reasoning_token_count=4,
                       segmentations={"token": {"segment_entropies": [0., 1., 2., 3., 1000.]}})
        self.assertTrue(save_results({"metadata": {}, "results": pd.DataFrame(rows)}, str(self.source)))
        self.frame = load_results(str(self.source))["results"]
        source_hash = hashlib.sha256(self.source.read_bytes()).hexdigest()
        metadata = self.source.with_name("fixture_metadata.json")
        source = {"file": str(self.source), "sha256": source_hash,
                  "metadata_file": str(metadata), "metadata_sha256": hashlib.sha256(metadata.read_bytes()).hexdigest()}
        planned = []
        for i, row in enumerate(self.frame.to_dict("records")):
            rh = digest(row)
            planned.append({"id": digest({"source": source_hash, "ordinal": i, "row": rh}),
                            "source_file": str(self.source), "ordinal": i, "source_row_sha256": rh,
                            "question": row["question"], "reference_answer": row["reference_answer"],
                            "predicted_answer": None if row["predicted_answer"] is None else str(row["predicted_answer"]),
                            "base_is_correct": row["is_correct"],
                            "parsed": i != 2, "truncated": row["truncated"]})
        self.plan = {"protocol": PROTOCOL, "pinned_model": PINNED_MODEL,
                     "gpt5_comparison": False, "sources": [source], "rows": planned}
        verdicts = [("judged", True), ("judged", False), ("unparsed_excluded", None), ("exact", True)]
        labels = [{**{k: r[k] for k in ("id", "source_file", "ordinal", "source_row_sha256")},
                   "status": status, "is_correct": correct}
                  for r, (status, correct) in zip(planned, verdicts)]
        self.result = {"protocol": PROTOCOL, "pinned_model": PINNED_MODEL, "gpt5_comparison": False,
                       "state": "complete", "source_plan_sha256": digest(self.plan), "labels": labels}
        self.plan_path, self.labels_path = self.root / "plan.json", self.root / "labels.json"
        self.plan_path.write_text(json.dumps(self.plan))
        self.labels_path.write_text(json.dumps(self.result))

    def join(self, frame=None):
        return join_final_labels(self.frame if frame is None else frame, self.source, self.plan_path, self.labels_path)

    def test_join_uses_response_identity_and_preserves_exclusions_and_raw_bytes(self):
        before = self.source.read_bytes()
        joined = self.join()
        self.assertEqual(joined["is_correct_provisional"].tolist(), [False, False, False, True])
        self.assertEqual(joined["analysis_eligible"].tolist(), [True, True, False, False])
        self.assertIs(joined.loc[0, "is_correct"].item(), True)
        self.assertTrue(pd.isna(joined.loc[2, "is_correct"]))
        features = build_feature_matrix(extract_uncertainty_traces(joined, min_length=0))
        self.assertEqual(features["sample_index"].tolist(), [0, 1])
        self.assertEqual(features["is_correct"].tolist(), [True, False])
        self.assertEqual(features["label_kind"].tolist(), ["final", "final"])
        self.assertEqual(self.source.read_bytes(), before)
        self.assertFalse(self.frame.loc[0, "is_correct"])

    def test_public_loader_joins_before_filtering_and_refuses_silent_provisional_labels(self):
        with self.assertRaisesRegex(ValueError, "Final labels are required"):
            load_and_prepare("fixture", str(self.root), min_length=0)
        _, loaded = load_and_prepare("fixture", str(self.root), min_length=0,
                                     judge_plan=self.plan_path, judge_labels=self.labels_path)
        self.assertEqual(build_feature_matrix(loaded)["is_correct"].tolist(), [True, False])
        raw = extract_uncertainty_traces(self.frame, min_length=0)
        with self.assertRaisesRegex(ValueError, "Join verified final labels"):
            build_feature_matrix(raw)

    def test_reordered_filtered_or_edited_source_rows_are_rejected(self):
        for frame in (self.frame.iloc[::-1], self.frame.iloc[:2], self.frame.assign(question="changed")):
            with self.subTest(rows=len(frame)), self.assertRaises(ValueError):
                self.join(frame)

    def test_changed_source_bytes_and_duplicate_or_incomplete_labels_are_rejected(self):
        for corrupt in (self.result["labels"][:-1], self.result["labels"] + [self.result["labels"][0]]):
            self.labels_path.write_text(json.dumps({**self.result, "labels": corrupt}))
            with self.assertRaisesRegex(ValueError, "duplicate or incomplete"):
                self.join()
        self.labels_path.write_text(json.dumps(self.result))
        self.source.write_bytes(self.source.read_bytes() + b"changed")
        with self.assertRaisesRegex(ValueError, "source artifact changed"):
            self.join()


if __name__ == "__main__":
    unittest.main()
