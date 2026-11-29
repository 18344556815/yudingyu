# -*- coding: utf-8 -*-

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from recbole.config import Config
from recbole.data import create_dataset, data_preparation
from recbole.utils import get_trainer, init_seed


WORKSPACE_ROOT = Path(__file__).resolve().parents[1]
SMLDR_DIR = WORKSPACE_ROOT / "recstest" / "SMLDR"

if str(SMLDR_DIR) not in sys.path:
    sys.path.insert(0, str(SMLDR_DIR))

import SMLDR_framework_transfer_multibackbone_rejectprior as framework_mod
import SMLDR_rerank_baselines_mmr_dpp as rerank_mod


os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

ALL_METHODS = ["baseline", "framework", "MMR", "DPP"]


def parse_args():
    parser = argparse.ArgumentParser(
        description="Unified benchmark runner for baseline, SMLDR framework, MMR, and DPP"
    )
    parser.add_argument("--backbone", choices=["BERT4Rec", "SASRec", "GRU4Rec", "all"], default="all")
    parser.add_argument(
        "--methods",
        nargs="+",
        choices=ALL_METHODS + ["all"],
        default=["all"],
        help="Methods to run. Use 'all' to run baseline, framework, MMR, and DPP together.",
    )
    parser.add_argument("--dataset", default=framework_mod.DATASET_NAME)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--seed", type=int, default=2024)
    parser.add_argument("--max-item-list-length", type=int, default=200)
    parser.add_argument("--learning-rate", type=float, default=None)
    parser.add_argument("--train-batch-size", type=int, default=None)
    parser.add_argument("--eval-batch-size", type=int, default=None)
    parser.add_argument("--gpu-id", default="0")
    parser.add_argument("--use-gpu", action="store_true", default=True)
    parser.add_argument(
        "--checkpoint-dir",
        default=None,
        help=(
            "Optional RecBole checkpoint directory. This is useful for "
            "keeping independently retrained control settings separate."
        ),
    )
    parser.add_argument(
        "--model-checkpoint",
        default=None,
        help="Load this trained checkpoint when --eval-only is used.",
    )
    parser.add_argument(
        "--eval-only",
        action="store_true",
        help="Skip training and evaluate the model loaded from --model-checkpoint.",
    )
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
    parser.add_argument(
        "--score-components-output",
        default=None,
        help="Optional CSV path for per-user Top-K s_acc, s_div, w_u, and fused-score details.",
    )
    parser.add_argument("--lambda-acc-calibration", type=float, default=None)
    parser.add_argument("--lambda-diversity", type=float, default=None)
    parser.add_argument("--lambda-aux-cat", type=float, default=None)
    parser.add_argument(
        "--loss-log-interval",
        type=int,
        default=20,
        help="Print averaged SMLDR loss components every N training batches; use 0 to disable.",
    )
    parser.add_argument("--tau-kl", type=float, default=None)
    parser.add_argument("--div-rank-tau", type=float, default=None)
    parser.add_argument("--dispersion-weight", type=float, default=None)
    parser.add_argument("--div-topk", type=int, default=None)
    parser.add_argument("--div-window", type=int, default=None)
    parser.add_argument("--wt-mode", choices=["entropy", "kl", "hybrid"], default=None)
    parser.add_argument("--entropy-center", type=float, default=None)
    parser.add_argument("--entropy-temperature", type=float, default=None)
    parser.add_argument("--target-uniform-mix", type=float, default=None)
    parser.add_argument("--final-div-weight", type=float, default=None)
    parser.add_argument("--candidate-union-topk", type=int, default=None)
    parser.add_argument("--candidate-topk", type=int, default=50)
    parser.add_argument("--mmr-lambda", type=float, default=0.75)
    parser.add_argument("--dpp-quality-scale", type=float, default=1.0)
    parser.add_argument("--dpp-epsilon", type=float, default=1e-10)
    parser.add_argument(
        "--save-predictions",
        action="store_true",
        help="Save per-user top20 prediction CSV files for baseline, framework, MMR, and DPP.",
    )
    parser.add_argument(
        "--prediction-output-dir",
        default=None,
        help="Directory for per-user top20 prediction CSV files. Defaults to the parent directory of --output.",
    )
    parser.add_argument("--output", default=None)
    return parser.parse_args()


def normalize_methods(methods):
    if not methods or "all" in methods:
        return list(ALL_METHODS)
    ordered = []
    for method in ALL_METHODS:
        if method in methods:
            ordered.append(method)
    return ordered


def build_config_dict(backbone, args):
    config_dict = dict(framework_mod.COMMON_CONFIG)
    config_dict.update(framework_mod.BACKBONE_CONFIG_OVERRIDES[backbone])
    config_dict["MAX_ITEM_LIST_LENGTH"] = args.max_item_list_length
    config_dict["dataset"] = args.dataset
    config_dict["gpu_id"] = args.gpu_id
    config_dict["use_gpu"] = args.use_gpu
    config_dict["seed"] = args.seed
    config_dict["loss_log_interval"] = max(0, args.loss_log_interval)
    config_dict["inference_use_wu"] = not args.disable_inference_wu

    if args.checkpoint_dir is not None:
        config_dict["checkpoint_dir"] = args.checkpoint_dir

    if args.epochs is not None:
        config_dict["epochs"] = args.epochs
    if args.learning_rate is not None:
        config_dict["learning_rate"] = args.learning_rate
    if args.train_batch_size is not None:
        config_dict["train_batch_size"] = args.train_batch_size
    if args.eval_batch_size is not None:
        config_dict["eval_batch_size"] = args.eval_batch_size
    if args.lambda_acc_calibration is not None:
        config_dict["lambda_acc_calibration"] = args.lambda_acc_calibration
    if args.lambda_diversity is not None:
        config_dict["lambda_diversity"] = args.lambda_diversity
    if args.lambda_aux_cat is not None:
        config_dict["lambda_aux_cat"] = args.lambda_aux_cat
    if args.tau_kl is not None:
        config_dict["tau_kl"] = args.tau_kl
    if args.div_rank_tau is not None:
        config_dict["div_rank_tau"] = args.div_rank_tau
    if args.dispersion_weight is not None:
        config_dict["dispersion_weight"] = args.dispersion_weight
    if args.div_topk is not None:
        config_dict["div_topk"] = args.div_topk
    if args.div_window is not None:
        config_dict["div_window"] = args.div_window
    if args.wt_mode is not None:
        config_dict["wt_mode"] = args.wt_mode
    if args.entropy_center is not None:
        config_dict["entropy_center"] = args.entropy_center
    if args.entropy_temperature is not None:
        config_dict["entropy_temperature"] = args.entropy_temperature
    if args.target_uniform_mix is not None:
        config_dict["target_uniform_mix"] = args.target_uniform_mix
    if args.final_div_weight is not None:
        config_dict["final_div_weight"] = args.final_div_weight
    if args.candidate_union_topk is not None:
        config_dict["candidate_union_topk"] = args.candidate_union_topk

    return config_dict


def prepare_data_for_backbone(backbone, args):
    config_dict = build_config_dict(backbone, args)
    config = Config(model=backbone, config_dict=config_dict)
    init_seed(config["seed"], config["reproducibility"])

    framework_mod.ensure_benchmark_files(config)
    config.final_config_dict["MAX_ITEM_LIST_LENGTH"] = int(config_dict["MAX_ITEM_LIST_LENGTH"])
    print("Resolved MAX_ITEM_LIST_LENGTH =", config["MAX_ITEM_LIST_LENGTH"])
    print(
        "Resolved batch sizes: "
        f"train={config['train_batch_size']}, eval={config['eval_batch_size']}"
    )

    framework_mod.validate_benchmark_sequence_lengths(config)
    dataset = create_dataset(config)
    eval_payload = framework_mod.build_d3rec_eval_payload(config, dataset)
    train_data, valid_data, test_data = data_preparation(config, dataset)
    return config, dataset, eval_payload, train_data, valid_data, test_data


def fit_and_restore_model(backbone, model, config, train_data, valid_data):
    if args.eval_only:
        if not args.model_checkpoint:
            raise ValueError("--eval-only requires --model-checkpoint")
        checkpoint_path = os.path.abspath(args.model_checkpoint)
        if not os.path.isfile(checkpoint_path):
            raise FileNotFoundError(f"Model checkpoint not found: {checkpoint_path}")
        try:
            checkpoint = torch.load(
                checkpoint_path,
                map_location=config["device"],
                weights_only=False,
            )
        except TypeError:
            checkpoint = torch.load(checkpoint_path, map_location=config["device"])
        state_dict = (
            checkpoint["state_dict"]
            if isinstance(checkpoint, dict) and "state_dict" in checkpoint
            else checkpoint
        )
        model.load_state_dict(state_dict)
        print(f"Loaded checkpoint for evaluation only: {checkpoint_path}")
        if hasattr(model, "inference_use_wu"):
            print(
                "Inference w_u: "
                + ("enabled (personalized)" if model.inference_use_wu else "disabled (w_u = 1)")
            )
        return model

    trainer_class = framework_mod.build_epoch_loss_logging_trainer(
        get_trainer(config["MODEL_TYPE"], backbone)
    )
    trainer = trainer_class(config, model)
    trainer.fit(train_data, valid_data, show_progress=True)

    saved_model_file = getattr(trainer, "saved_model_file", None)
    if saved_model_file and os.path.exists(saved_model_file):
        try:
            checkpoint = torch.load(
                saved_model_file,
                map_location=config["device"],
                weights_only=False,
            )
        except TypeError:
            checkpoint = torch.load(saved_model_file, map_location=config["device"])
        state_dict = (
            checkpoint["state_dict"]
            if isinstance(checkpoint, dict) and "state_dict" in checkpoint
            else checkpoint
        )
        model.load_state_dict(state_dict)
    return model


def get_prediction_output_dir(args):
    if args.prediction_output_dir is not None:
        return Path(args.prediction_output_dir)
    if args.output is not None:
        return Path(args.output).parent
    return Path.cwd()


def prediction_method_slug(method):
    return "smldr" if method == "framework" else method.lower()


def build_prediction_path(backbone, method, args):
    output_dir = get_prediction_output_dir(args)
    slug = prediction_method_slug(method)
    return output_dir / f"{args.dataset}_{backbone.lower()}_{slug}_top20_predictions.csv"


def item_ids_to_raw_tokens(dataset, item_ids):
    item_field = getattr(dataset, "iid_field", None) or "item_id"
    token_array = dataset.id2token(item_field, np.asarray(item_ids, dtype=np.int64))
    return [str(token) for token in np.asarray(token_array).reshape(-1).tolist()]


def save_topk_predictions(dataset, eval_payload, predict_items, output_path):
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    rows = []
    for sample, recs in zip(eval_payload, predict_items):
        rows.append(
            {
                "user_id": str(sample["user_token"]),
                "pred_item_ids": " ".join(item_ids_to_raw_tokens(dataset, recs)),
            }
        )
    pd.DataFrame(rows).to_csv(output_path, index=False)
    print(f"Saved per-user top20 predictions to: {output_path}")


def calculate_topk_metrics_and_predictions(
    model,
    dataset,
    eval_payload,
    topk=20,
    batch_size=1024,
    name="Method",
    score_components_output=None,
):
    cat_field = rerank_mod.find_category_field(dataset)
    cat_matrix = dataset.get_item_feature()[cat_field].cpu().numpy() if cat_field else None
    num_categories = dataset.num(cat_field) - 1 if cat_field else 0

    predict_items = []
    target_items = []
    score_component_rows = []

    model.eval()
    with torch.no_grad():
        for start_idx in tqdm(range(0, len(eval_payload), batch_size), desc=f"Evaluating {name} @{topk}"):
            batch = eval_payload[start_idx : start_idx + batch_size]
            item_seq = torch.tensor(
                np.stack([sample["item_seq"] for sample in batch]),
                dtype=torch.long,
                device=model.device,
            )
            item_seq_len = torch.tensor(
                [sample["item_seq_len"] for sample in batch],
                dtype=torch.long,
                device=model.device,
            )
            interaction = {
                model.ITEM_SEQ: item_seq,
                model.ITEM_SEQ_LEN: item_seq_len,
            }
            components = None
            if score_components_output is not None and hasattr(model, "score_items"):
                components = model.score_items(item_seq, item_seq_len)
                scores = components["final_scores"]
            else:
                scores = model.full_sort_predict(interaction)
            if scores.dim() == 1 or scores.size(0) != item_seq.size(0):
                scores = scores.view(item_seq.size(0), -1)

            scores[:, 0] = float("-inf")
            for row_idx, sample in enumerate(batch):
                seen_items = list(sample["seen_items"])
                if seen_items:
                    scores[row_idx, seen_items] = float("-inf")

            _, topk_indices = torch.topk(scores, topk, dim=-1)
            predict_items.extend(topk_indices.detach().cpu().numpy().tolist())
            target_items.extend(sample["target_items"] for sample in batch)

            if components is not None:
                scores_acc_raw = components["scores_acc"]
                scores_div_raw = components["scores_div"]
                scores_acc_norm = model.normalize_scores_for_blend(scores_acc_raw)
                scores_div_norm = model.normalize_scores_for_blend(scores_div_raw)
                w_u = components["w_t"].clamp(0.0, 1.0)
                effective_w = w_u if model.inference_use_wu else torch.ones_like(w_u)
                div_contribution = (
                    model.final_div_weight * effective_w.unsqueeze(1) * scores_div_norm
                )

                for row_idx, sample in enumerate(batch):
                    item_ids = topk_indices[row_idx]
                    raw_tokens = item_ids_to_raw_tokens(
                        dataset, item_ids.detach().cpu().numpy()
                    )
                    for rank_idx, (item_id, item_token) in enumerate(
                        zip(item_ids.tolist(), raw_tokens), start=1
                    ):
                        score_component_rows.append(
                            {
                                "user_id": str(sample["user_token"]),
                                "rank": rank_idx,
                                "item_id": item_token,
                                "w_u": float(w_u[row_idx].item()),
                                "effective_w": float(effective_w[row_idx].item()),
                                "s_acc_raw": float(scores_acc_raw[row_idx, item_id].item()),
                                "s_div_raw": float(scores_div_raw[row_idx, item_id].item()),
                                "s_acc_norm": float(scores_acc_norm[row_idx, item_id].item()),
                                "s_div_norm": float(scores_div_norm[row_idx, item_id].item()),
                                "div_contribution": float(div_contribution[row_idx, item_id].item()),
                                "final_score": float(scores[row_idx, item_id].item()),
                            }
                        )

    result = rerank_mod.compute_d3rec_style_metrics(
        target_items,
        predict_items,
        cat_matrix,
        num_categories,
        topk,
    )
    if score_components_output is not None:
        output_path = Path(score_components_output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(score_component_rows).to_csv(output_path, index=False)
        print(f"Saved Top-{topk} score components to: {output_path}")
    return result, predict_items


def calculate_rerank_metrics_and_predictions(
    model,
    dataset,
    eval_payload,
    topk,
    candidate_topk,
    batch_size,
    variants,
    mmr_lambda,
    dpp_quality_scale,
    dpp_epsilon,
    name,
):
    cat_field, cat_matrix, num_categories, similarity_features = rerank_mod.build_similarity_features(model, dataset)
    candidate_topk = max(int(candidate_topk), int(topk))

    predict_items = {variant: [] for variant in variants}
    target_items = []

    model.eval()
    with torch.no_grad():
        for start_idx in tqdm(range(0, len(eval_payload), batch_size), desc=f"Evaluating {name} @{topk}"):
            batch = eval_payload[start_idx : start_idx + batch_size]
            item_seq = torch.tensor(
                np.stack([sample["item_seq"] for sample in batch]),
                dtype=torch.long,
                device=model.device,
            )
            item_seq_len = torch.tensor(
                [sample["item_seq_len"] for sample in batch],
                dtype=torch.long,
                device=model.device,
            )
            interaction = {
                model.ITEM_SEQ: item_seq,
                model.ITEM_SEQ_LEN: item_seq_len,
            }
            scores = model.full_sort_predict(interaction)
            if scores.dim() == 1 or scores.size(0) != item_seq.size(0):
                scores = scores.view(item_seq.size(0), -1)

            scores[:, 0] = float("-inf")
            for row_idx, sample in enumerate(batch):
                seen_items = list(sample["seen_items"])
                if seen_items:
                    scores[row_idx, seen_items] = float("-inf")

            if "baseline" in variants:
                _, topk_indices = torch.topk(scores, topk, dim=-1)
                predict_items["baseline"].extend(topk_indices.detach().cpu().numpy().tolist())

            need_rerank = "MMR" in variants or "DPP" in variants
            if need_rerank:
                candidate_scores, candidate_indices = torch.topk(scores, candidate_topk, dim=-1)
                candidate_scores = candidate_scores.detach().cpu().numpy()
                candidate_indices = candidate_indices.detach().cpu().numpy()

                for row_idx in range(candidate_indices.shape[0]):
                    candidate_ids = candidate_indices[row_idx]
                    candidate_rel = candidate_scores[row_idx]
                    candidate_vecs = similarity_features[candidate_ids]

                    if "MMR" in variants:
                        predict_items["MMR"].append(
                            rerank_mod.rerank_mmr(candidate_ids, candidate_rel, candidate_vecs, topk, mmr_lambda)
                        )
                    if "DPP" in variants:
                        predict_items["DPP"].append(
                            rerank_mod.rerank_dpp(
                                candidate_ids,
                                candidate_rel,
                                candidate_vecs,
                                topk,
                                dpp_quality_scale,
                                dpp_epsilon,
                            )
                        )

            target_items.extend(sample["target_items"] for sample in batch)

    results = {}
    for variant, predictions in predict_items.items():
        results[variant] = rerank_mod.compute_d3rec_style_metrics(
            target_items,
            predictions,
            cat_matrix,
            num_categories,
            topk,
        )
    return results, predict_items


def evaluate_baseline_framework_rows(backbone, config, dataset, eval_payload, train_data, valid_data, methods):
    rows = []

    need_baseline_model = any(method in methods for method in ["baseline", "MMR", "DPP"])
    if need_baseline_model:
        baseline_model = framework_mod.BASELINE_MODEL_REGISTRY[backbone](config, train_data.dataset).to(config["device"])
        print(f"{backbone} baseline initialized")
        print(f"Users in grouped test evaluation: {len(eval_payload)}")
        baseline_model = fit_and_restore_model(backbone, baseline_model, config, train_data, valid_data)

        if "baseline" in methods:
            if args.save_predictions:
                result, predictions = calculate_topk_metrics_and_predictions(
                    baseline_model,
                    dataset,
                    eval_payload,
                    topk=20,
                    batch_size=config["eval_batch_size"],
                    name=f"{backbone}_BASELINE",
                )
                save_topk_predictions(
                    dataset,
                    eval_payload,
                    predictions,
                    build_prediction_path(backbone, "baseline", args),
                )
            else:
                result = framework_mod.calculate_comprehensive_metrics(
                    baseline_model,
                    dataset,
                    eval_payload,
                    topk=20,
                    batch_size=config["eval_batch_size"],
                    name=f"{backbone}_BASELINE",
                )
            print(f">>> {backbone}_BASELINE Result: {result}")
            row = {"Model": f"{backbone}_BASELINE", "Backbone": backbone, "Variant": "baseline"}
            row.update(result)
            rows.append(row)

        rerank_methods = [method for method in methods if method in {"MMR", "DPP"}]
        if rerank_methods:
            if args.save_predictions:
                result_map, prediction_map = calculate_rerank_metrics_and_predictions(
                    model=baseline_model,
                    dataset=dataset,
                    eval_payload=eval_payload,
                    topk=20,
                    candidate_topk=args.candidate_topk,
                    batch_size=config["eval_batch_size"],
                    variants=rerank_methods,
                    mmr_lambda=args.mmr_lambda,
                    dpp_quality_scale=args.dpp_quality_scale,
                    dpp_epsilon=args.dpp_epsilon,
                    name=backbone,
                )
            else:
                result_map = rerank_mod.calculate_rerank_metrics(
                    model=baseline_model,
                    dataset=dataset,
                    eval_payload=eval_payload,
                    topk=20,
                    candidate_topk=args.candidate_topk,
                    batch_size=config["eval_batch_size"],
                    variants=rerank_methods,
                    mmr_lambda=args.mmr_lambda,
                    dpp_quality_scale=args.dpp_quality_scale,
                    dpp_epsilon=args.dpp_epsilon,
                    name=backbone,
                )
            for method in rerank_methods:
                model_name = f"{backbone}_{method}"
                result = result_map[method]
                if args.save_predictions:
                    save_topk_predictions(
                        dataset,
                        eval_payload,
                        prediction_map[method],
                        build_prediction_path(backbone, method, args),
                    )
                print(f">>> {model_name} Result: {result}")
                row = {"Model": model_name, "Backbone": backbone, "Variant": method}
                row.update(result)
                rows.append(row)

    if "framework" in methods:
        framework_model = framework_mod.FRAMEWORK_MODEL_REGISTRY[backbone](config, train_data.dataset).to(config["device"])
        print(f"SMLDR_TRANSFER_{backbone} initialized")
        print(f"Users in grouped test evaluation: {len(eval_payload)}")
        framework_model = fit_and_restore_model(backbone, framework_model, config, train_data, valid_data)

        if args.save_predictions:
            result, predictions = calculate_topk_metrics_and_predictions(
                framework_model,
                dataset,
                eval_payload,
                topk=20,
                batch_size=config["eval_batch_size"],
                name=f"SMLDR_TRANSFER_{backbone}",
                score_components_output=args.score_components_output,
            )
            save_topk_predictions(
                dataset,
                eval_payload,
                predictions,
                build_prediction_path(backbone, "framework", args),
            )
        elif args.score_components_output is not None:
            result, _ = calculate_topk_metrics_and_predictions(
                framework_model,
                dataset,
                eval_payload,
                topk=20,
                batch_size=config["eval_batch_size"],
                name=f"SMLDR_TRANSFER_{backbone}",
                score_components_output=args.score_components_output,
            )
        else:
            result = framework_mod.calculate_comprehensive_metrics(
                framework_model,
                dataset,
                eval_payload,
                topk=20,
                batch_size=config["eval_batch_size"],
                name=f"SMLDR_TRANSFER_{backbone}",
            )
        print(f">>> SMLDR_TRANSFER_{backbone} Result: {result}")
        row = {
            "Model": f"SMLDR_TRANSFER_{backbone}",
            "Backbone": backbone,
            "Variant": "framework",
        }
        row.update(result)
        rows.append(row)

    return rows


def main():
    global args
    args = parse_args()
    methods = normalize_methods(args.methods)

    print("Start unified SMLDR/MMR/DPP benchmark @20")
    print(f"Benchmark data root: {framework_mod.BENCHMARK_DATA_ROOT}")
    print(f"Methods: {methods}")

    backbones = list(framework_mod.FRAMEWORK_MODEL_REGISTRY.keys()) if args.backbone == "all" else [args.backbone]

    all_rows = []
    try:
        for backbone in backbones:
            print(f"\n{'=' * 20} Running unified benchmark for {backbone} {'=' * 20}")
            config, dataset, eval_payload, train_data, valid_data, test_data = prepare_data_for_backbone(backbone, args)
            all_rows.extend(
                evaluate_baseline_framework_rows(
                    backbone,
                    config,
                    dataset,
                    eval_payload,
                    train_data,
                    valid_data,
                    methods,
                )
            )

        df_final = pd.DataFrame(all_rows).set_index("Model")
        cols = [
            "Backbone",
            "Variant",
            "Recall@20",
            "NDCG@20",
            "AlphaNDCG@20",
            "MRR@20",
            "Entropy@20",
            "Coverage@20",
            "ILD@20",
            "ICSI@20",
        ]
        df_final = df_final[cols]
        print("\n" + "=" * 80)
        print(f"Final unified benchmark result ({args.dataset} @20)")
        print("=" * 80)
        print(df_final.round(4).to_string())

        output_name = args.output
        if output_name is None:
            method_suffix = "_".join(methods)
            output_name = f"smldr_unified_{args.backbone.lower()}_{method_suffix}_{args.dataset}_top20.csv"
        df_final.to_csv(output_name)
    except Exception as e:
        print(f"Failed to run unified benchmark: {e}")
        import traceback

        traceback.print_exc()


if __name__ == "__main__":
    main()
