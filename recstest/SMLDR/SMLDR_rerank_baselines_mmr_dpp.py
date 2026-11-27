# -*- coding: utf-8 -*-

import argparse
import importlib.util
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from recbole.config import Config
from recbole.data import create_dataset, data_preparation
from recbole.model.sequential_recommender import BERT4Rec, GRU4Rec
from recbole.utils import get_trainer, init_seed

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

CURRENT_DIR = Path(__file__).resolve().parent
if str(CURRENT_DIR) not in sys.path:
    sys.path.insert(0, str(CURRENT_DIR))

try:
    from smldr_transfer_common import (
        build_d3rec_eval_payload,
        compute_d3rec_style_metrics,
        ensure_benchmark_files,
        find_category_field,
        validate_benchmark_sequence_lengths,
    )
except ModuleNotFoundError as exc:
    common_path = CURRENT_DIR / "smldr_transfer_common.py"
    if not common_path.exists():
        raise ModuleNotFoundError(
            f"Missing helper file: {common_path}. Put smldr_transfer_common.py in the same directory as this script."
        ) from exc

    spec = importlib.util.spec_from_file_location("smldr_transfer_common", common_path)
    module = importlib.util.module_from_spec(spec)
    if spec is None or spec.loader is None:
        raise ModuleNotFoundError(
            f"Unable to load helper module from: {common_path}"
        ) from exc
    spec.loader.exec_module(module)

    build_d3rec_eval_payload = module.build_d3rec_eval_payload
    compute_d3rec_style_metrics = module.compute_d3rec_style_metrics
    ensure_benchmark_files = module.ensure_benchmark_files
    find_category_field = module.find_category_field
    validate_benchmark_sequence_lengths = module.validate_benchmark_sequence_lengths


WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
BENCHMARK_DATA_ROOT = WORKSPACE_ROOT / "D3Rec" / "comparison_data"
DATASET_NAME = "movie_shared_811"

MODEL_REGISTRY = {
    "BERT4Rec": BERT4Rec,
    "GRU4Rec": GRU4Rec,
}

BACKBONE_CONFIG_OVERRIDES = {
    "BERT4Rec": {
        "train_batch_size": 256,
        "eval_batch_size": 256,
        "hidden_size": 64,
        "inner_size": 256,
        "n_layers": 2,
        "n_heads": 2,
        "hidden_dropout_prob": 0.2,
        "attn_dropout_prob": 0.2,
        "mask_ratio": 0.2,
        "initializer_range": 0.02,
        "loss_type": "CE",
    },
    "GRU4Rec": {
        "train_batch_size": 256,
        "eval_batch_size": 256,
        "embedding_size": 64,
        "hidden_size": 128,
        "num_layers": 1,
        "dropout_prob": 0.2,
        "loss_type": "CE",
    },
}

COMMON_CONFIG = {
    "dataset": DATASET_NAME,
    "data_path": str(BENCHMARK_DATA_ROOT),
    "benchmark_filename": ["train", "valid", "test"],
    "load_col": {
        "inter": ["user_id", "item_id_list", "item_id", "timestamp"],
        "item": ["item_id", "class"],
    },
    "alias_of_item_id": ["item_id_list"],
    "LIST_SUFFIX": "_list",
    "ITEM_LIST_LENGTH_FIELD": "item_length",
    "seq_separator": " ",
    "USER_ID_FIELD": "user_id",
    "ITEM_ID_FIELD": "item_id",
    "TIME_FIELD": "timestamp",
    "min_user_inter_num": 20,
    "min_item_inter_num": 20,
    "epochs": 50,
    "learner": "adam",
    "learning_rate": 0.001,
    "state": "INFO",
    "seed": 1,
    "reproducibility": True,
    "train_neg_sample_args": None,
    "metrics": ["Recall", "NDCG", "MRR"],
    "topk": [20],
    "valid_metric": "Recall@20",
    "MAX_ITEM_LIST_LENGTH": 200,
    "gpu_id": "0",
    "use_gpu": True,
}


def normalize_relevance(scores):
    scores = np.asarray(scores, dtype=np.float64)
    if scores.size == 0:
        return scores
    span = float(scores.max() - scores.min())
    if span <= 1e-12:
        return np.ones_like(scores, dtype=np.float64)
    return (scores - scores.min()) / span


def l2_normalize_rows(values):
    values = np.asarray(values, dtype=np.float64)
    if values.size == 0:
        return values
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    norms = np.clip(norms, 1e-12, None)
    return values / norms


def build_item_category_profiles(dataset, cat_field, cat_matrix, num_categories):
    if cat_field is None or cat_matrix is None or num_categories <= 0:
        return None

    profiles = np.zeros((len(cat_matrix), num_categories), dtype=np.float32)
    for item_id, row in enumerate(cat_matrix):
        if np.isscalar(row):
            values = [int(row)]
        else:
            values = [int(x) for x in np.asarray(row).reshape(-1).tolist()]
        valid_categories = [value for value in values if value != 0]
        if not valid_categories:
            continue
        weight = 1.0 / len(valid_categories)
        for category_id in valid_categories:
            if 1 <= category_id <= num_categories:
                profiles[item_id, category_id - 1] += weight
    return l2_normalize_rows(profiles)


def build_similarity_features(model, dataset):
    cat_field = find_category_field(dataset)
    cat_matrix = dataset.get_item_feature()[cat_field].cpu().numpy() if cat_field else None
    num_categories = dataset.num(cat_field) - 1 if cat_field else 0
    category_profiles = build_item_category_profiles(dataset, cat_field, cat_matrix, num_categories)
    if category_profiles is not None:
        return cat_field, cat_matrix, num_categories, category_profiles

    item_emb = model.item_embedding.weight.detach().cpu().numpy()
    return cat_field, cat_matrix, num_categories, l2_normalize_rows(item_emb)


def rerank_mmr(candidate_ids, candidate_scores, candidate_features, topk, mmr_lambda):
    candidate_ids = np.asarray(candidate_ids, dtype=np.int64)
    candidate_scores = np.asarray(candidate_scores, dtype=np.float64)
    candidate_features = np.asarray(candidate_features, dtype=np.float64)
    if candidate_ids.size == 0:
        return []

    topk = min(int(topk), candidate_ids.size)
    relevance = normalize_relevance(candidate_scores)
    features = l2_normalize_rows(candidate_features)
    similarity = np.clip(features @ features.T, 0.0, 1.0)

    selected = []
    remaining = list(range(candidate_ids.size))
    while remaining and len(selected) < topk:
        best_idx = None
        best_score = None
        for idx in remaining:
            if not selected:
                mmr_score = relevance[idx]
            else:
                redundancy = float(np.max(similarity[idx, selected]))
                mmr_score = mmr_lambda * relevance[idx] - (1.0 - mmr_lambda) * redundancy
            if best_score is None or mmr_score > best_score:
                best_score = mmr_score
                best_idx = idx
        selected.append(best_idx)
        remaining.remove(best_idx)
    return candidate_ids[selected].tolist()


def dpp_greedy(kernel_matrix, topk, epsilon):
    item_size = kernel_matrix.shape[0]
    if item_size == 0:
        return []

    max_length = min(int(topk), item_size)
    cis = np.zeros((max_length, item_size), dtype=np.float64)
    di2s = np.clip(np.diag(kernel_matrix).copy(), 0.0, None)

    selected_items = []
    selected_item = int(np.argmax(di2s))
    if di2s[selected_item] <= epsilon:
        return selected_items

    while len(selected_items) < max_length:
        selected_items.append(selected_item)
        k = len(selected_items) - 1
        if len(selected_items) == max_length:
            break

        ci_optimal = cis[:k, selected_item]
        di_optimal = np.sqrt(max(di2s[selected_item], epsilon))
        projection = np.dot(ci_optimal, cis[:k, :]) if k > 0 else 0.0
        eis = (kernel_matrix[selected_item, :] - projection) / di_optimal
        cis[k, :] = eis
        di2s = di2s - np.square(eis)
        di2s[selected_item] = -np.inf

        next_item = int(np.argmax(di2s))
        if di2s[next_item] <= epsilon:
            break
        selected_item = next_item

    return selected_items


def rerank_dpp(candidate_ids, candidate_scores, candidate_features, topk, quality_scale, epsilon):
    candidate_ids = np.asarray(candidate_ids, dtype=np.int64)
    candidate_scores = np.asarray(candidate_scores, dtype=np.float64)
    candidate_features = np.asarray(candidate_features, dtype=np.float64)
    if candidate_ids.size == 0:
        return []

    features = l2_normalize_rows(candidate_features)
    similarity = np.clip(features @ features.T, 0.0, 1.0)
    np.fill_diagonal(similarity, 1.0)

    relevance = normalize_relevance(candidate_scores)
    quality = np.exp(quality_scale * relevance)
    kernel_matrix = (quality[:, None] * similarity) * quality[None, :]
    kernel_matrix = kernel_matrix + epsilon * np.eye(kernel_matrix.shape[0], dtype=np.float64)

    selected_positions = dpp_greedy(kernel_matrix, topk, epsilon)
    return candidate_ids[selected_positions].tolist()


def calculate_rerank_metrics(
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
    cat_field, cat_matrix, num_categories, similarity_features = build_similarity_features(model, dataset)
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
                            rerank_mmr(candidate_ids, candidate_rel, candidate_vecs, topk, mmr_lambda)
                        )
                    if "DPP" in variants:
                        predict_items["DPP"].append(
                            rerank_dpp(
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
        results[variant] = compute_d3rec_style_metrics(
            target_items,
            predictions,
            cat_matrix,
            num_categories,
            topk,
        )
    return results


def parse_args():
    parser = argparse.ArgumentParser(description="MMR/DPP rerank baselines on the shared sequential benchmark")
    parser.add_argument("--backbone", choices=["BERT4Rec", "GRU4Rec", "all"], default="all")
    parser.add_argument("--variant", choices=["baseline", "MMR", "DPP", "all"], default="all")
    parser.add_argument("--dataset", default=DATASET_NAME)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--learning-rate", type=float, default=None)
    parser.add_argument("--train-batch-size", type=int, default=None)
    parser.add_argument("--eval-batch-size", type=int, default=None)
    parser.add_argument("--candidate-topk", type=int, default=30)
    parser.add_argument("--mmr-lambda", type=float, default=0.75)
    parser.add_argument("--dpp-quality-scale", type=float, default=4)
    parser.add_argument("--dpp-epsilon", type=float, default=1e-10)
    parser.add_argument("--gpu-id", default="0")
    parser.add_argument("--use-gpu", action="store_true", default=True)
    parser.add_argument("--output", default=None)
    return parser.parse_args()


def build_config_dict(backbone, args):
    config_dict = dict(COMMON_CONFIG)
    config_dict.update(BACKBONE_CONFIG_OVERRIDES[backbone])
    config_dict["dataset"] = args.dataset
    config_dict["gpu_id"] = args.gpu_id
    config_dict["use_gpu"] = args.use_gpu
    config_dict["seed"] = args.seed
    if args.epochs is not None:
        config_dict["epochs"] = args.epochs
    if args.learning_rate is not None:
        config_dict["learning_rate"] = args.learning_rate
    if args.train_batch_size is not None:
        config_dict["train_batch_size"] = args.train_batch_size
    if args.eval_batch_size is not None:
        config_dict["eval_batch_size"] = args.eval_batch_size
    return config_dict


def build_model_name(backbone, variant):
    if variant == "baseline":
        return f"{backbone}_BASELINE"
    return f"{backbone}_{variant}"


def run_single_backbone(backbone, args):
    config_dict = build_config_dict(backbone, args)
    print(f"\n{'=' * 20} Running {backbone} rerank baselines {'=' * 20}")

    config = Config(model=backbone, config_dict=config_dict)
    init_seed(config["seed"], config["reproducibility"])

    ensure_benchmark_files(config)
    validate_benchmark_sequence_lengths(config)
    dataset = create_dataset(config)
    eval_payload = build_d3rec_eval_payload(config, dataset)
    train_data, valid_data, test_data = data_preparation(config, dataset)

    model = MODEL_REGISTRY[backbone](config, train_data.dataset).to(config["device"])
    print(f"{backbone} baseline initialized")
    print(f"Users in grouped test evaluation: {len(eval_payload)}")

    trainer = get_trainer(config["MODEL_TYPE"], backbone)(config, model)
    trainer.fit(train_data, valid_data, show_progress=True)

    saved_model_file = getattr(trainer, "saved_model_file", None)
    if saved_model_file and os.path.exists(saved_model_file):
        checkpoint = torch.load(saved_model_file, map_location=config["device"])
        state_dict = checkpoint["state_dict"] if isinstance(checkpoint, dict) and "state_dict" in checkpoint else checkpoint
        model.load_state_dict(state_dict)

    variants = ["baseline", "MMR", "DPP"] if args.variant == "all" else [args.variant]
    result_map = calculate_rerank_metrics(
        model=model,
        dataset=dataset,
        eval_payload=eval_payload,
        topk=20,
        candidate_topk=args.candidate_topk,
        batch_size=config["eval_batch_size"],
        variants=variants,
        mmr_lambda=args.mmr_lambda,
        dpp_quality_scale=args.dpp_quality_scale,
        dpp_epsilon=args.dpp_epsilon,
        name=backbone,
    )

    rows = []
    for variant in variants:
        model_name = build_model_name(backbone, variant)
        result = result_map[variant]
        print(f">>> {model_name} Result: {result}")
        row = {"Model": model_name, "Backbone": backbone, "Variant": variant}
        row.update(result)
        rows.append(row)
    return rows


def main():
    args = parse_args()
    print("Start rerank baseline benchmark on the shared chronological MovieLens split @20")
    print(f"Benchmark data root: {BENCHMARK_DATA_ROOT}")

    backbones = list(MODEL_REGISTRY.keys()) if args.backbone == "all" else [args.backbone]

    all_rows = []
    try:
        for backbone in backbones:
            all_rows.extend(run_single_backbone(backbone, args))

        df_final = pd.DataFrame(all_rows).set_index("Model")
        cols = [
            "Backbone",
            "Variant",
            "Recall@20",
            "NDCG@20",
            "MRR@20",
            "Entropy@20",
            "Coverage@20",
            "ILD@20",
            "ICSI@20",
        ]
        df_final = df_final[cols]
        print("\n" + "=" * 80)
        print(f"Final rerank baseline result ({args.dataset} @20)")
        print("=" * 80)
        print(df_final.round(4).to_string())

        output_name = args.output
        if output_name is None:
            output_name = f"smldr_rerank_{args.backbone.lower()}_{args.variant}_{args.dataset}_top20.csv"
        df_final.to_csv(output_name)
    except Exception as e:
        print(f"Failed to run rerank benchmark: {e}")
        import traceback

        traceback.print_exc()


if __name__ == "__main__":
    main()
