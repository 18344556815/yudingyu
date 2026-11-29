"""Evaluate one trained SMLDR checkpoint under several inference blend weights."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
import torch


TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import run_smldr_framework_mmr_dpp_unified as runner


def parse_args():
    parser = argparse.ArgumentParser(
        description="Inference-only sweep of SMLDR final-div-weight."
    )
    parser.add_argument("--dataset", default="anime_d3rec_811")
    parser.add_argument(
        "--backbone",
        choices=["SASRec", "BERT4Rec", "GRU4Rec"],
        default="SASRec",
    )
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument(
        "--weights",
        nargs="+",
        type=float,
        default=[0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.35, 0.50, 0.75, 1.0],
    )
    parser.add_argument("--seed", type=int, default=2024)
    parser.add_argument("--max-item-list-length", type=int, default=100)
    parser.add_argument("--train-batch-size", type=int, default=512)
    parser.add_argument("--eval-batch-size", type=int, default=1024)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--gpu-id", default="0")
    parser.add_argument("--use-gpu", action="store_true", default=True)
    wu_group = parser.add_mutually_exclusive_group()
    wu_group.add_argument(
        "--enable-inference-wu", dest="disable_inference_wu", action="store_false",
        help="Keep personalized w_u in inference score fusion (default).",
    )
    wu_group.add_argument(
        "--disable-inference-wu", dest="disable_inference_wu", action="store_true",
        help="Ablation only: replace personalized w_u by 1 at inference.",
    )
    parser.set_defaults(disable_inference_wu=False)
    parser.add_argument("--lambda-acc-calibration", type=float, default=1.5)
    parser.add_argument("--lambda-diversity", type=float, default=1.0)
    parser.add_argument("--lambda-aux-cat", type=float, default=0.5)
    parser.add_argument("--tau-kl", type=float, default=1.0)
    parser.add_argument("--div-rank-tau", type=float, default=1.0)
    parser.add_argument("--dispersion-weight", type=float, default=0.5)
    parser.add_argument("--div-topk", type=int, default=10)
    parser.add_argument("--div-window", type=int, default=10)
    parser.add_argument("--wt-mode", choices=["entropy", "kl", "hybrid"], default="entropy")
    parser.add_argument("--entropy-center", type=float, default=0.65)
    parser.add_argument("--entropy-temperature", type=float, default=0.15)
    parser.add_argument("--target-uniform-mix", type=float, default=0.35)
    parser.add_argument(
        "--training-final-div-weight",
        "--final-div-weight",
        dest="training_final_div_weight",
        type=float,
        default=0.25,
        help="The value used when the checkpoint was trained; inference values come from --weights.",
    )
    parser.add_argument("--candidate-union-topk", type=int, default=20)
    parser.add_argument("--candidate-topk", type=int, default=50)
    parser.add_argument("--output", required=True)
    parser.add_argument("--prediction-output-dir", default=None)
    parser.add_argument("--save-predictions", action="store_true")
    return parser.parse_args()


def build_runner_args(args):
    """Adapt sweep arguments to the existing data/config preparation helper."""
    return argparse.Namespace(
        dataset=args.dataset,
        max_item_list_length=args.max_item_list_length,
        gpu_id=args.gpu_id,
        use_gpu=args.use_gpu,
        seed=args.seed,
        checkpoint_dir=None,
        epochs=None,
        loss_log_interval=0,
        disable_inference_wu=args.disable_inference_wu,
        learning_rate=args.learning_rate,
        train_batch_size=args.train_batch_size,
        eval_batch_size=args.eval_batch_size,
        lambda_acc_calibration=args.lambda_acc_calibration,
        lambda_diversity=args.lambda_diversity,
        lambda_aux_cat=args.lambda_aux_cat,
        tau_kl=args.tau_kl,
        div_rank_tau=args.div_rank_tau,
        dispersion_weight=args.dispersion_weight,
        div_topk=args.div_topk,
        div_window=args.div_window,
        wt_mode=args.wt_mode,
        entropy_center=args.entropy_center,
        entropy_temperature=args.entropy_temperature,
        target_uniform_mix=args.target_uniform_mix,
        final_div_weight=args.training_final_div_weight,
        candidate_union_topk=args.candidate_union_topk,
    )


def load_checkpoint(model, checkpoint_path, device):
    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    try:
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    except TypeError:
        checkpoint = torch.load(checkpoint_path, map_location=device)

    state_dict = (
        checkpoint["state_dict"]
        if isinstance(checkpoint, dict) and "state_dict" in checkpoint
        else checkpoint
    )
    model.load_state_dict(state_dict)
    return model


def prediction_path(output_dir, dataset, backbone, weight):
    weight_text = f"{weight:.4f}".replace(".", "p")
    backbone_text = backbone.lower()
    return Path(output_dir) / (
        f"{dataset}_{backbone_text}_smldr_final_div_weight_{weight_text}_top20.csv"
    )


def main():
    args = parse_args()
    checkpoint_path = Path(args.checkpoint).resolve()
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    runner_args = build_runner_args(args)
    config, dataset, eval_payload, train_data, valid_data, _ = runner.prepare_data_for_backbone(
        args.backbone,
        runner_args,
    )

    model = runner.framework_mod.FRAMEWORK_MODEL_REGISTRY[args.backbone](
        config,
        train_data.dataset,
    ).to(config["device"])
    model = load_checkpoint(model, checkpoint_path, config["device"])
    # This flag affects score fusion only; it does not modify learned parameters.
    model.inference_use_wu = not args.disable_inference_wu
    model.eval()

    print(f"Loaded checkpoint: {checkpoint_path}")
    print(f"Fixed training final-div-weight: {args.training_final_div_weight}")
    print(
        "Inference w_u: "
        + ("enabled (personalized)" if model.inference_use_wu else "disabled (w_u = 1)")
    )
    print(f"Inference weights: {args.weights}")

    rows = []
    for weight in args.weights:
        weight = float(weight)
        if weight < 0:
            raise ValueError("Inference final-div-weight must be non-negative")

        # This changes only the score fusion coefficient; model parameters stay fixed.
        model.final_div_weight = weight
        result, predictions = runner.calculate_topk_metrics_and_predictions(
            model=model,
            dataset=dataset,
            eval_payload=eval_payload,
            topk=20,
            batch_size=config["eval_batch_size"],
            name=f"SMLDR_infer_weight_{weight:g}",
        )

        row = {
            "Dataset": args.dataset,
            "Backbone": args.backbone,
            "Checkpoint": str(checkpoint_path),
            "EntropyCenter": args.entropy_center,
            "TrainingFinalDivWeight": args.training_final_div_weight,
            "InferenceFinalDivWeight": weight,
            "InferenceUseWu": model.inference_use_wu,
        }
        row.update(result)
        rows.append(row)
        print(f"Inference weight {weight:g}: {result}")

        if args.save_predictions:
            prediction_dir = args.prediction_output_dir or output_path.parent / "predictions"
            runner.save_topk_predictions(
                dataset,
                eval_payload,
                predictions,
                prediction_path(prediction_dir, args.dataset, args.backbone, weight),
            )

    pd.DataFrame(rows).to_csv(output_path, index=False)
    print(f"Saved sweep metrics to: {output_path}")


if __name__ == "__main__":
    main()
