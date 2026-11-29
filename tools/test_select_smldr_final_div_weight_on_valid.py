"""Regression checks for split isolation and validation-only lambda selection."""

import argparse
import ast
import importlib.util
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch
import sys

import numpy as np
import pandas as pd

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))
sys.path.insert(0, str(TOOLS.parent / "recstest" / "SMLDR"))

import select_smldr_final_div_weight_on_valid as select

if importlib.util.find_spec("torch") is not None:
    import smldr_transfer_common as common
else:
    # Exercise the actual data-helper function bodies on lightweight machines.
    # No model/CUDA inference is emulated by this regression suite.
    helper_path = TOOLS.parent / "recstest" / "SMLDR" / "smldr_transfer_common.py"
    source = ast.parse(helper_path.read_text(encoding="utf-8-sig"))
    names = {"build_split_paths", "get_benchmark_paths", "ensure_benchmark_files",
             "read_split_frame", "sort_split_frame", "parse_token_seq",
             "reconstruct_train_sequences", "collect_split_targets", "convert_tokens_to_ids",
             "build_d3rec_eval_payload"}
    common = types.ModuleType("actual_data_helpers_without_torch_imports")
    common.__dict__.update({"np": np, "pd": pd, "Path": Path})
    functions = [node for node in source.body if isinstance(node, ast.FunctionDef) and node.name in names]
    assert len(functions) == len(names)
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(helper_path), "exec"), common.__dict__)


class TokenDataset:
    def token2id(self, field, tokens):
        return np.array([int(token) for token in tokens])


class ValidationSelectionTests(unittest.TestCase):
    def test_validation_history_mask_and_targets_exclude_future(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            dataset_dir = root / "fixture"
            dataset_dir.mkdir()
            header = "user_id:token\titem_id_list:token_seq\titem_id:token\ttimestamp:float\n"
            (dataset_dir / "fixture.train.inter").write_text(
                header + "u1\t1\t2\t2\nu1\t1 2\t3\t3\n", encoding="utf-8"
            )
            (dataset_dir / "fixture.valid.inter").write_text(
                header + "u1\t1 2 3\t4\t4\nu1\t1 2 3 4\t5\t5\ncold\t9\t10\t10\n", encoding="utf-8"
            )
            test_path = dataset_dir / "fixture.test.inter"
            test_path.write_text("INVALID TEST CONTENT: VALIDATION MUST NEVER READ ME", encoding="utf-8")
            config = {"dataset": "fixture", "data_path": str(root),
                      "benchmark_filename": ["train", "valid", "test"],
                      "ITEM_ID_FIELD": "item_id", "MAX_ITEM_LIST_LENGTH": 2}
            with patch.object(common, "read_split_frame", wraps=common.read_split_frame) as read:
                payload = select.build_validation_payload(config, TokenDataset(), common)
            self.assertEqual([Path(c.args[0]).name for c in read.call_args_list],
                             ["fixture.train.inter", "fixture.valid.inter"])
            self.assertEqual(len(payload), 1)
            self.assertEqual(payload[0]["item_seq"].tolist(), [2, 3])
            self.assertEqual(payload[0]["item_seq_len"], 2)
            self.assertEqual(payload[0]["seen_items"], {1, 2, 3})
            self.assertEqual(payload[0]["target_items"], {4, 5})
            # Final test protocol remains identical to the old evaluator.
            test_path.write_text(header + "u1\t1 2 3 4 5\t6\t6\n", encoding="utf-8")
            test_payload = common.build_d3rec_eval_payload(config, TokenDataset())
            self.assertEqual(test_payload[0]["item_seq"].tolist(), [2, 3])
            self.assertEqual(test_payload[0]["seen_items"], {1, 2, 3, 4, 5})
            self.assertEqual(test_payload[0]["target_items"], {6})

    def test_selection_is_locked_before_single_test(self):
        events = []
        scores = {0.0: 0.1, 0.1: 0.3, 0.5: 0.3}

        def evaluate_valid(weight):
            events.append(("valid", weight))
            return {"AlphaNDCG@20": scores[weight], "Recall@20": 0.2}

        def lock(best, rows):
            self.assertEqual(len(rows), 3)
            events.append(("lock", best["InferenceFinalDivWeight"]))

        def evaluate_test(weight):
            self.assertEqual(events[-1], ("lock", weight))
            events.append(("test", weight))
            # Even a much lower test score cannot trigger re-selection.
            return {"AlphaNDCG@20": 0.01}

        best, test = select.validate_then_test(
            [0.5, 0.0, 0.1, 0.5], "AlphaNDCG@20", evaluate_valid,
            lambda rows, best: None, lock, evaluate_test,
        )
        self.assertEqual(best["InferenceFinalDivWeight"], 0.1)
        self.assertEqual(test["AlphaNDCG@20"], 0.01)
        self.assertEqual(events, [("valid", 0.0), ("valid", 0.1), ("valid", 0.5),
                                  ("lock", 0.1), ("test", 0.1)])

    def test_validation_only_saves_selection_without_calling_test(self):
        events = []
        scores = {0.05: 0.2, 0.1: 0.3, 0.25: 0.25}

        def evaluate_valid(weight):
            events.append(("valid", weight))
            return {"AlphaNDCG@20": scores[weight]}

        def lock(best, rows):
            self.assertEqual(len(rows), 3)
            events.append(("lock", best["InferenceFinalDivWeight"]))

        def forbidden_test(weight):
            self.fail("Validation-only mode must never invoke the test evaluator")

        best, test = select.validate_then_test(
            [0.25, 0.05, 0.1], "AlphaNDCG@20", evaluate_valid,
            lambda rows, best: None, lock, forbidden_test, validation_only=True,
        )
        self.assertEqual(best["InferenceFinalDivWeight"], 0.1)
        self.assertIsNone(test)
        self.assertEqual(events, [("valid", 0.05), ("valid", 0.1), ("valid", 0.25), ("lock", 0.1)])

    def test_validation_only_command_line(self):
        base = ["--checkpoint", "unused.pth", "--output", "unused.csv"]
        self.assertFalse(select.parse_args(base).validation_only)
        self.assertTrue(select.parse_args(base + ["--validation-only"]).validation_only)
        with self.assertRaises(SystemExit):
            select.parse_args(base + ["--validation-only", "--save-predictions"])

    def test_missing_or_nonfinite_selection_metric_never_tests(self):
        for result in ({"Recall@20": 0.5}, {"AlphaNDCG@20": float("nan")},
                       {"AlphaNDCG@20": float("inf")}):
            with self.subTest(result=result):
                test_calls = []
                with self.assertRaises(ValueError):
                    select.validate_then_test(
                        [0.1], "AlphaNDCG@20", lambda weight: result,
                        lambda rows, best: None, lambda best, rows: None,
                        lambda weight: test_calls.append(weight),
                    )
                self.assertFalse(test_calls)

    def test_defaults_keep_wu_and_use_alpha_ndcg(self):
        args = select.parse_args(["--checkpoint", "unused.pth", "--output", "unused.csv"])
        self.assertFalse(args.disable_inference_wu)
        self.assertEqual(args.selection_metric, "AlphaNDCG@20")
        args = select.parse_args(["--checkpoint", "unused.pth", "--output", "unused.csv",
                                  "--enable-inference-wu", "--weights", "0.1", "0", "0.1"])
        self.assertFalse(args.disable_inference_wu)
        self.assertEqual(args.weights, [0.0, 0.1])
        args = select.parse_args(["--checkpoint", "unused.pth", "--output", "unused.csv",
                                  "--disable-inference-wu"])
        self.assertTrue(args.disable_inference_wu)

    def test_runner_and_sweep_keep_wu_by_default(self):
        # Exercise the real CLI functions without importing the GPU model stack.
        # This checks argument behavior only, not neural inference.
        scripts = {
            "run_smldr_framework_mmr_dpp_unified.py": [],
            "infer_smldr_final_div_weight_sweep.py":
                ["--checkpoint", "unused.pth", "--output", "unused.csv"],
        }
        for name, required in scripts.items():
            path = TOOLS / name
            tree = ast.parse(path.read_text(encoding="utf-8-sig"))
            function = next(node for node in tree.body
                            if isinstance(node, ast.FunctionDef) and node.name == "parse_args")
            namespace = {
                "argparse": argparse,
                "ALL_METHODS": ["baseline", "framework", "MMR", "DPP"],
                "framework_mod": types.SimpleNamespace(DATASET_NAME="fixture"),
            }
            exec(compile(ast.Module(body=[function], type_ignores=[]), str(path), "exec"), namespace)
            for flags, disabled in (([], False), (["--enable-inference-wu"], False),
                                    (["--disable-inference-wu"], True)):
                with self.subTest(script=name, flags=flags), patch.object(sys, "argv", [name, *required, *flags]):
                    self.assertEqual(namespace["parse_args"]().disable_inference_wu, disabled)

    def test_wrong_training_configuration_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "Checkpoint/config mismatch"):
            select.audit_checkpoint_config(
                {"config": {"lambda_acc_calibration": 1.5}}, {"lambda_acc_calibration": 0.0}
            )
        # The explicit inference w_u switch is permitted.
        self.assertEqual(select.audit_checkpoint_config(
            {"config": {"lambda_acc_calibration": 0.0, "inference_use_wu": True}},
            {"lambda_acc_calibration": 0.0, "inference_use_wu": False},
        ), [])


if __name__ == "__main__":
    unittest.main()
