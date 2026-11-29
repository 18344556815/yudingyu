"""Select inference lambda_f on grouped validation data, optionally test once.

Uses the existing benchmark's item mapping, metrics and test-history protocol.
Validation: input=train history, mask=train items, targets=validation items.
Test: input=train history, mask=train+validation items, targets=test items.
Reading the shared vocabulary is not used to select a weight. Test predictions
and metrics are computed only after the validation selection is saved to disk.
With --validation-only, stop after saving validation results without testing.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path


TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

SELECTION_METRICS = (
    "AlphaNDCG@20", "Recall@20", "NDCG@20", "MRR@20",
    "Entropy@20", "Coverage@20", "ILD@20",
)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="anime_d3rec_811")
    parser.add_argument("--backbone", choices=["SASRec", "BERT4Rec", "GRU4Rec"], default="BERT4Rec")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--weights", nargs="+", type=float,
                        default=[0.005, 0.01, 0.05, 0.10, 0.25, 0.30, 0.35, 0.40, 0.50, 0.60])
    parser.add_argument("--selection-metric", choices=SELECTION_METRICS, default="AlphaNDCG@20",
                        help="Validation metric to maximize; exact ties choose the smaller weight.")
    parser.add_argument("--seed", type=int, default=2024)
    parser.add_argument("--max-item-list-length", type=int, default=100)
    parser.add_argument("--train-batch-size", type=int, default=512)
    parser.add_argument("--eval-batch-size", type=int, default=1024)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--gpu-id", default="0")
    device_group = parser.add_mutually_exclusive_group()
    device_group.add_argument("--use-gpu", dest="use_gpu", action="store_true")
    device_group.add_argument("--cpu", dest="use_gpu", action="store_false")
    parser.set_defaults(use_gpu=True)
    wu_group = parser.add_mutually_exclusive_group()
    wu_group.add_argument("--disable-inference-wu", dest="disable_inference_wu", action="store_true",
                          help="Ablation only: replace personalized w_u by 1 at inference.")
    wu_group.add_argument("--enable-inference-wu", dest="disable_inference_wu", action="store_false",
                          help="Keep personalized w_u in validation and test score fusion (default).")
    parser.set_defaults(disable_inference_wu=False)
    parser.add_argument("--lambda-acc-calibration", type=float, default=0.0)
    parser.add_argument("--lambda-diversity", type=float, default=1.0)
    parser.add_argument("--lambda-aux-cat", type=float, default=0.5)
    parser.add_argument("--tau-kl", type=float, default=1.0)
    parser.add_argument("--div-rank-tau", type=float, default=0.8)
    parser.add_argument("--dispersion-weight", type=float, default=0.5)
    parser.add_argument("--div-topk", type=int, default=10)
    parser.add_argument("--div-window", type=int, default=10)
    parser.add_argument("--wt-mode", choices=["entropy", "kl", "hybrid"], default="entropy")
    parser.add_argument("--entropy-center", type=float, default=0.45)
    parser.add_argument("--entropy-temperature", type=float, default=0.3)
    parser.add_argument("--target-uniform-mix", type=float, default=0.25)
    parser.add_argument("--training-final-div-weight", "--final-div-weight",
                        dest="training_final_div_weight", type=float, default=0.25)
    parser.add_argument("--candidate-union-topk", type=int, default=50)
    parser.add_argument("--candidate-topk", type=int, default=50,
                        help="Accepted for command compatibility; framework full-sort evaluation does not use it.")
    parser.add_argument("--output", required=True, help="Output stem for validation/selection files; also writes a one-row TEST CSV unless --validation-only.")
    parser.add_argument("--validation-only", action="store_true",
                        help="Evaluate all validation weights and save the selection; do not evaluate test data.")
    parser.add_argument("--save-predictions", action="store_true", help="Save only the selected weight's test Top-20 predictions.")
    parser.add_argument("--prediction-output-dir", default=None)
    parser.add_argument("--overwrite", action="store_true", help="Replace existing result files for this output stem.")
    args = parser.parse_args(argv)
    if args.validation_only and args.save_predictions:
        parser.error("--save-predictions saves test predictions; omit it with --validation-only")
    if any(not math.isfinite(w) or w < 0 for w in args.weights):
        parser.error("--weights must contain finite non-negative values")
    if min(args.max_item_list_length, args.train_batch_size, args.eval_batch_size) <= 0:
        parser.error("Sequence length and batch sizes must be positive")
    if Path(args.output).suffix.lower() != ".csv":
        parser.error("--output must end in .csv")
    args.weights = sorted(set(args.weights))
    return args


def build_runner_args(args):
    adapted = argparse.Namespace(**vars(args))
    adapted.checkpoint_dir = None
    adapted.epochs = None
    adapted.loss_log_interval = 0
    adapted.final_div_weight = args.training_final_div_weight
    return adapted


def build_validation_payload(config, dataset, common):
    """Never read test targets or filter candidates using future test items."""
    import numpy as np

    paths = common.ensure_benchmark_files(config)
    train_sequences = common.reconstruct_train_sequences(common.read_split_frame(paths["train"]))
    validation_targets = common.collect_split_targets(common.read_split_frame(paths["valid"]))
    item_field = config["ITEM_ID_FIELD"]
    max_len = int(config["MAX_ITEM_LIST_LENGTH"])
    payload = []
    for user, targets in validation_targets.items():
        history = train_sequences.get(user, [])
        if not history or not targets:
            continue
        history_ids = common.convert_tokens_to_ids(dataset, item_field, history)
        target_ids = common.convert_tokens_to_ids(dataset, item_field, targets)
        trimmed = history_ids[-max_len:]
        item_seq = np.zeros(max_len, dtype=np.int64)
        item_seq[:len(trimmed)] = trimmed
        payload.append({
            "user_token": user,
            "item_seq": item_seq,
            "item_seq_len": len(trimmed),
            "seen_items": set(history_ids),
            "target_items": set(target_ids),
        })
    if not payload:
        raise ValueError("Validation payload is empty; no users have both training history and validation targets.")
    return payload


def metric_value(metrics, name):
    if name not in metrics:
        raise ValueError(
            f"Missing selection metric {name!r}. Available: {sorted(metrics)}. "
            "For AlphaNDCG@20, sync recstest/SMLDR/smldr_transfer_common.py and alpha_ndcg.py "
            "to the server. No fallback metric is selected automatically."
        )
    value = float(metrics[name])
    if not math.isfinite(value):
        raise ValueError(f"Non-finite validation metric {name}: {value}")
    return value


def select_on_validation(weights, metric, evaluate_validation, on_result):
    """The selector accepts a validation evaluator only, never test metrics."""
    best = None
    rows = []
    for weight in sorted(set(weights)):
        if not math.isfinite(weight) or weight < 0:
            raise ValueError("Weights must be finite and non-negative")
        metrics = evaluate_validation(weight)
        value = metric_value(metrics, metric)
        row = {"Split": "valid", "InferenceFinalDivWeight": weight, **metrics}
        rows.append(row)
        if best is None or value > metric_value(best, metric):
            best = row
        on_result(rows, best)
    if best is None:
        raise ValueError("No validation weights were evaluated")
    return best, rows


def validate_then_test(weights, metric, evaluate_validation, on_result, lock_selection, evaluate_test,
                       *, validation_only=False):
    best, rows = select_on_validation(weights, metric, evaluate_validation, on_result)
    lock_selection(best, rows)  # Persist choice BEFORE any test evaluation.
    if validation_only:
        return best, None
    test_result = evaluate_test(best["InferenceFinalDivWeight"])
    return best, test_result


def audit_checkpoint_config(checkpoint, config):
    saved = checkpoint.get("config") if isinstance(checkpoint, dict) else None
    if saved is None:
        print("WARNING: checkpoint has no saved config; verify supplied settings and item mapping manually.")
        return [{"warning": "Checkpoint has no saved config"}]
    saved = getattr(saved, "final_config_dict", saved)
    checked_keys = (
        "dataset", "model", "MAX_ITEM_LIST_LENGTH", "hidden_size", "embedding_size",
        "inner_size", "n_layers", "n_heads", "num_layers", "hidden_act",
        "lambda_acc_calibration", "lambda_diversity", "lambda_aux_cat", "lambda_ortho",
        "tau_kl", "div_rank_tau", "dispersion_weight", "div_topk", "div_window", "wt_mode",
        "entropy_center", "entropy_temperature", "target_uniform_mix", "final_div_weight",
        "candidate_union_topk", "ablation_w_mode", "ablation_fixed_w",
        "semantic_mask_enabled", "semantic_mask_mode", "intent_window", "sim_threshold",
        "mask_temperature", "semantic_min_keep", "div_mask_strength",
    )
    model_defaults = {"ablation_w_mode": "dynamic", "ablation_fixed_w": 0.5}
    mismatches = []
    for key in checked_keys:
        if key not in saved:
            continue
        current = config[key] if key in config else model_defaults.get(key)
        if saved[key] == current:
            continue
        mismatches.append({"key": key, "checkpoint": str(saved[key]), "requested": str(current)})
    if mismatches:
        raise ValueError(
            "Checkpoint/config mismatch. Use the checkpoint's training settings; "
            "changing a loss weight here does not retrain or ablate the model. "
            "Only inference lambda_f and inference_use_wu may change in this experiment:\n"
            + json.dumps(mismatches, indent=2, ensure_ascii=False)
        )
    print("Checkpoint configuration matches requested settings (where saved).")
    return mismatches


def file_sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, default=str, allow_nan=False) + "\n", encoding="utf-8")


def main(argv=None):
    args = parse_args(argv)
    checkpoint_path = Path(args.checkpoint).resolve()
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    output = Path(args.output).resolve()
    validation_output = output.with_name(output.stem + "_validation_sweep.csv")
    selection_output = output.with_name(output.stem + "_selection.json")
    prediction_dir = Path(args.prediction_output_dir).resolve() if args.prediction_output_dir else output.parent
    prediction_output = prediction_dir / (output.stem + "_test_top20.csv")
    outputs = [output, validation_output, selection_output]
    if args.save_predictions:
        outputs.append(prediction_output)
    existing = [str(p) for p in outputs if p.exists()]
    if existing and not args.overwrite:
        raise FileExistsError("Results already exist. Choose a new --output or use --overwrite:\n" + "\n".join(existing))

    # Delay ML imports so --help and selection tests do not require RecBole/CUDA.
    import pandas as pd
    import torch
    import run_smldr_framework_mmr_dpp_unified as runner
    import smldr_transfer_common as common

    config_dict = runner.build_config_dict(args.backbone, build_runner_args(args))
    config = runner.Config(model=args.backbone, config_dict=config_dict)
    # Fail early on dataset/backbone/training-setting conflicts, before loading
    # a potentially large (and possibly wrong) benchmark into memory.
    try:
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    except TypeError:
        checkpoint = torch.load(checkpoint_path, map_location="cpu")
    config_audit = audit_checkpoint_config(checkpoint, config)
    runner.init_seed(config["seed"], config["reproducibility"])
    runner.framework_mod.ensure_benchmark_files(config)
    runner.framework_mod.validate_benchmark_sequence_lengths(config)
    # Preserve the benchmark vocabulary and model initialization used by the old
    # runner. Dataset construction loads all split files to align IDs; no test
    # prediction or test metric is used during selection.
    dataset = runner.create_dataset(config)
    train_data, _, _ = runner.data_preparation(config, dataset)
    model = runner.framework_mod.FRAMEWORK_MODEL_REGISTRY[args.backbone](config, train_data.dataset).to(config["device"])
    state_dict = checkpoint["state_dict"] if isinstance(checkpoint, dict) and "state_dict" in checkpoint else checkpoint
    model.load_state_dict(state_dict, strict=True)
    model.inference_use_wu = not args.disable_inference_wu
    model.eval()
    del checkpoint, state_dict
    validation_payload = build_validation_payload(config, dataset, common)
    output.parent.mkdir(parents=True, exist_ok=True)
    print(f"Loaded checkpoint (no training): {checkpoint_path}", flush=True)
    print("Inference w_u: " + ("enabled (personalized)" if model.inference_use_wu else "disabled (w_u = 1)"), flush=True)
    print(f"Selection: maximize validation {args.selection_metric}; ties -> smaller lambda_f", flush=True)
    print(f"Grouped validation users: {len(validation_payload)}; weights: {args.weights}", flush=True)

    metadata = {
        "Dataset": args.dataset, "Backbone": args.backbone, "Checkpoint": str(checkpoint_path),
        "TrainingFinalDivWeight": args.training_final_div_weight,
        "InferenceUseWu": model.inference_use_wu, "SelectionMetric": args.selection_metric,
        "SelectedBy": "validation",
    }
    selection_record = {}

    def evaluate_validation(weight):
        model.final_div_weight = weight
        metrics, _ = runner.calculate_topk_metrics_and_predictions(
            model, dataset, validation_payload, topk=20,
            batch_size=config["eval_batch_size"], name=f"VALID_lambda_f_{weight:g}",
        )
        print(f"VALID lambda_f={weight:g}: {metrics}", flush=True)
        return metrics

    def save_validation(rows, best):
        pd.DataFrame([
            {**metadata, **row, "IsCurrentBest": row["InferenceFinalDivWeight"] == best["InferenceFinalDivWeight"]}
            for row in rows
        ]).to_csv(validation_output, index=False)

    def lock_selection(best, rows):
        selection_record.update({
            "status": "validation_only_completed" if args.validation_only else "selected_before_test",
            "selection_split": "valid", "test_evaluations": 0,
            "selected_lambda_f": best["InferenceFinalDivWeight"],
            "selection_metric": args.selection_metric,
            "validation_selection_value": metric_value(best, args.selection_metric),
            "validation_result": best, "weights": args.weights,
            "tie_break": "smallest lambda_f for an exact metric tie",
            "inference_use_wu": model.inference_use_wu,
            "checkpoint": str(checkpoint_path), "checkpoint_sha256": file_sha256(checkpoint_path),
            "checkpoint_config_audit": config_audit,
            "selected_at_utc": datetime.now(timezone.utc).isoformat(),
            "arguments": vars(args),
            "resolved_config": getattr(config, "final_config_dict", {}),
            "validation_protocol": "grouped targets=valid; input=train history; mask=train items",
            "test_protocol": "original grouped targets=test; input=train history; mask=train+valid items",
            "validation_csv": str(validation_output), "test_csv": None if args.validation_only else str(output),
        })
        write_json(selection_output, selection_record)
        print(f"Selected lambda_f={best['InferenceFinalDivWeight']:g} using validation only. Selection saved.", flush=True)

    def evaluate_test(weight):
        model.final_div_weight = weight
        test_payload = common.build_d3rec_eval_payload(config, dataset)
        if not test_payload:
            raise ValueError("Test payload is empty")
        result, predictions = runner.calculate_topk_metrics_and_predictions(
            model, dataset, test_payload, topk=20,
            batch_size=config["eval_batch_size"], name=f"TEST_selected_lambda_f_{weight:g}",
        )
        if args.save_predictions:
            runner.save_topk_predictions(dataset, test_payload, predictions, prediction_output)
        return result

    best, test_result = validate_then_test(
        args.weights, args.selection_metric, evaluate_validation,
        save_validation, lock_selection, evaluate_test, validation_only=args.validation_only,
    )
    if args.validation_only:
        print("Validation-only evaluation completed. Test set was not evaluated.", flush=True)
        print(f"Validation sweep: {validation_output}\nSelection record: {selection_output}", flush=True)
        return
    row = {**metadata, "Split": "test", "InferenceFinalDivWeight": best["InferenceFinalDivWeight"],
           "SelectionValueOnValidation": metric_value(best, args.selection_metric), **test_result}
    pd.DataFrame([row]).to_csv(output, index=False)
    selection_record.update({"status": "completed", "test_evaluations": 1, "test_result": test_result})
    write_json(selection_output, selection_record)
    print(f"TEST at selected lambda_f={best['InferenceFinalDivWeight']:g}: {test_result}", flush=True)
    print(f"Validation sweep: {validation_output}\nSelection record: {selection_output}\nFinal TEST result: {output}", flush=True)


if __name__ == "__main__":
    main()
