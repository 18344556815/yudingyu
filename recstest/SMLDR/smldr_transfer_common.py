# -*- coding: utf-8 -*-

import copy
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm

from alpha_ndcg import DEFAULT_ALPHA, alpha_ndcg_at_k

# ==========================================
# 0. Environment and torch patch
# ==========================================
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

_original_torch_load = torch.load


def patched_torch_load(*args, **kwargs):
    if "weights_only" not in kwargs:
        kwargs["weights_only"] = False
    return _original_torch_load(*args, **kwargs)


torch.load = patched_torch_load

# RecBole components

EXPORT_HINT_COMMAND = "python preprocessing/export_movie_shared_benchmark.py --force-rebuild"


# ==========================================
# 1. Helper functions
# ==========================================
def gather_indexes_manual(output, gather_index):
    """Manual gather to avoid shape issues."""
    if output.dim() == 2:
        return output
    gather_index = gather_index.to(output.device)
    gather_index = gather_index.view(-1, 1, 1).expand(-1, -1, output.shape[-1])
    return output.gather(dim=1, index=gather_index).squeeze(1)


# ==========================================
# 3. Evaluation functions
# ==========================================
def find_category_field(dataset):
    for field in dataset.field2type:
        if "class" in field or "category" in field or "genre" in field:
            return field
    return None


def calculate_entropy(cnt_cate_list):
    if cnt_cate_list.sum() <= 0:
        return 0.0

    prob = cnt_cate_list / cnt_cate_list.sum()
    prob_pos = prob + 1e-7
    prob_pos = prob_pos / prob_pos.sum()
    return float(-np.sum(prob_pos * np.log2(prob_pos)))


def build_split_paths(dataset_dir, dataset_name, split_names):
    return {
        "train": dataset_dir / f"{dataset_name}.{split_names[0]}.inter",
        "valid": dataset_dir / f"{dataset_name}.{split_names[1]}.inter",
        "test": dataset_dir / f"{dataset_name}.{split_names[2]}.inter",
    }


def get_benchmark_paths(config):
    dataset_name = config["dataset"]
    base_dir = Path(config["data_path"])
    try:
        split_names = config["benchmark_filename"]
    except KeyError:
        split_names = ["train", "valid", "test"]

    if len(split_names) != 3:
        raise ValueError("benchmark_filename must contain train, valid, test split names.")

    candidate_dirs = []
    if base_dir.name == dataset_name:
        candidate_dirs.append(base_dir)
    else:
        candidate_dirs.append(base_dir / dataset_name)
        candidate_dirs.append(base_dir)

    deduped_dirs = []
    for candidate_dir in candidate_dirs:
        if candidate_dir not in deduped_dirs:
            deduped_dirs.append(candidate_dir)

    for candidate_dir in deduped_dirs:
        candidate_paths = build_split_paths(candidate_dir, dataset_name, split_names)
        if all(path.exists() for path in candidate_paths.values()):
            return candidate_paths

    return build_split_paths(deduped_dirs[0], dataset_name, split_names)


def ensure_benchmark_files(config):
    dataset_name = config["dataset"]
    base_dir = Path(config["data_path"])
    paths = get_benchmark_paths(config)
    missing = [str(path) for path in paths.values() if not path.exists()]

    if missing:
        hint_dirs = []
        if base_dir.name == dataset_name:
            hint_dirs.append(base_dir)
            hint_dirs.append(base_dir.parent / dataset_name)
        else:
            hint_dirs.append(base_dir / dataset_name)
            hint_dirs.append(base_dir)

        deduped_hints = []
        for hint_dir in hint_dirs:
            if hint_dir not in deduped_hints:
                deduped_hints.append(hint_dir)

        raise FileNotFoundError(
            "Missing benchmark files for the shared movie comparison. "
            f"Generate them first with: {EXPORT_HINT_COMMAND}\n"
            "Checked dataset directories:\n"
            + "\n".join(str(path) for path in deduped_hints)
            + "\nMissing files:\n"
            + "\n".join(missing)
        )

    return paths


def validate_benchmark_sequence_lengths(config):
    paths = ensure_benchmark_files(config)
    max_seq_len = int(config["MAX_ITEM_LIST_LENGTH"])

    for split_name, path in paths.items():
        df = pd.read_csv(path, sep="\t", dtype=str, usecols=["item_id_list:token_seq"])
        max_len = 0
        over_limit = 0

        for raw_value in df["item_id_list:token_seq"].fillna(""):
            seq_len = len(str(raw_value).split()) if str(raw_value).strip() else 0
            if seq_len > max_len:
                max_len = seq_len
            if seq_len > max_seq_len:
                over_limit += 1

        if over_limit > 0:
            raise ValueError(
                f"Benchmark split {split_name} contains {over_limit} rows with history length "
                f"greater than MAX_ITEM_LIST_LENGTH={max_seq_len} (max found: {max_len}). "
                "Re-export the benchmark with the shared movie exporter, e.g. "
                "python preprocessing/export_movie_shared_benchmark.py --max-seq-len 200 --force-rebuild"
            )


def read_split_frame(path):
    return pd.read_csv(path, sep="\t", dtype=str)


def sort_split_frame(df):
    df = df.copy()
    if "timestamp:float" in df.columns:
        df["timestamp:float"] = df["timestamp:float"].astype(float)
        df = df.sort_values(["user_id:token", "timestamp:float"], kind="stable")
    else:
        df = df.sort_values(["user_id:token"], kind="stable")
    return df


def parse_token_seq(raw_value):
    if pd.isna(raw_value):
        return []
    raw_value = str(raw_value).strip()
    if not raw_value:
        return []
    return raw_value.split()


def reconstruct_train_sequences(train_df):
    required_cols = {"user_id:token", "item_id_list:token_seq", "item_id:token"}
    missing_cols = required_cols - set(train_df.columns)
    if missing_cols:
        raise ValueError(
            "Train benchmark file is not in sequential benchmark format. "
            "Re-run python preprocessing/export_movie_shared_benchmark.py --force-rebuild. "
            f"Missing columns: {sorted(missing_cols)}"
        )

    train_df = sort_split_frame(train_df)
    grouped = {}

    for user, group in train_df.groupby("user_id:token", sort=False):
        group = group.reset_index(drop=True)
        first_history = parse_token_seq(group.iloc[0]["item_id_list:token_seq"]) if len(group) > 0 else []
        targets = group["item_id:token"].astype(str).tolist()
        grouped[str(user)] = first_history + targets if (first_history or targets) else []

    return grouped


def collect_split_targets(split_df):
    required_cols = {"user_id:token", "item_id:token"}
    missing_cols = required_cols - set(split_df.columns)
    if missing_cols:
        raise ValueError(f"Benchmark split is missing required columns: {sorted(missing_cols)}")

    split_df = sort_split_frame(split_df)
    grouped = {}
    for user, group in split_df.groupby("user_id:token", sort=False):
        grouped[str(user)] = group["item_id:token"].astype(str).tolist()
    return grouped


def convert_tokens_to_ids(dataset, field, tokens):
    if not tokens:
        return []
    ids = dataset.token2id(field, np.array(tokens))
    ids = np.atleast_1d(ids).astype(np.int64).tolist()
    return [int(x) for x in ids]


def build_d3rec_eval_payload(config, dataset):
    split_paths = ensure_benchmark_files(config)
    train_sequences = reconstruct_train_sequences(read_split_frame(split_paths["train"]))
    valid_grouped = collect_split_targets(read_split_frame(split_paths["valid"]))
    test_grouped = collect_split_targets(read_split_frame(split_paths["test"]))

    item_field = config["ITEM_ID_FIELD"]
    max_seq_len = config["MAX_ITEM_LIST_LENGTH"]
    payload = []

    for user_token, test_tokens in test_grouped.items():
        train_tokens = train_sequences.get(user_token, [])
        valid_tokens = valid_grouped.get(user_token, [])
        if not train_tokens or not test_tokens:
            continue

        history_ids = convert_tokens_to_ids(dataset, item_field, train_tokens)
        seen_ids = convert_tokens_to_ids(dataset, item_field, train_tokens + valid_tokens)
        target_ids = convert_tokens_to_ids(dataset, item_field, test_tokens)

        trimmed_history = history_ids[-max_seq_len:]
        item_seq = np.zeros(max_seq_len, dtype=np.int64)
        item_seq[: len(trimmed_history)] = trimmed_history

        payload.append(
            {
                "user_token": user_token,
                "item_seq": item_seq,
                "item_seq_len": len(trimmed_history),
                "seen_items": set(seen_ids),
                "target_items": set(target_ids),
            }
        )

    return payload


def extract_categories(cat_matrix, item_id):
    row = cat_matrix[item_id]
    if np.isscalar(row):
        values = [int(row)]
    else:
        values = [int(x) for x in np.asarray(row).reshape(-1).tolist()]
    return [value for value in values if value != 0]


def compute_d3rec_style_metrics(target_items, predict_items, cat_matrix, num_categories, topk):
    metrics = {
        f"Recall@{topk}": [],
        f"NDCG@{topk}": [],
        f"AlphaNDCG@{topk}": [],
        f"MRR@{topk}": [],
        f"Entropy@{topk}": [],
        f"Coverage@{topk}": [],
        f"ILD@{topk}": [],
        f"ICSI@{topk}": [],
    }

    if cat_matrix is None or num_categories <= 0:
        raise ValueError("AlphaNDCG requires item category metadata")
    item_categories = {
        item_id: set(extract_categories(cat_matrix, item_id))
        for item_id in range(len(cat_matrix))
    }

    for user_idx, recs in enumerate(predict_items):
        targets = target_items[user_idx]
        if not targets:
            continue

        recs = recs[:topk]
        num_hit = 0
        dcg = 0.0
        mrr = 0.0
        first_hit = True

        for rank_idx, item_id in enumerate(recs):
            if item_id in targets:
                num_hit += 1
                dcg += 1.0 / np.log2(rank_idx + 2)
                if first_hit:
                    mrr = 1.0 / (rank_idx + 1.0)
                    first_hit = False

        idcg = 0.0
        for rank_idx in range(min(len(targets), topk)):
            idcg += 1.0 / np.log2(rank_idx + 2)
        ndcg = dcg / idcg if idcg > 0 else 0.0

        metrics[f"Recall@{topk}"].append(num_hit / len(targets))
        metrics[f"NDCG@{topk}"].append(ndcg)
        metrics[f"AlphaNDCG@{topk}"].append(
            alpha_ndcg_at_k(recs, targets, item_categories, k=topk, alpha=DEFAULT_ALPHA)
        )
        metrics[f"MRR@{topk}"].append(mrr)

        if cat_matrix is None or num_categories <= 0:
            metrics[f"Entropy@{topk}"].append(0.0)
            metrics[f"Coverage@{topk}"].append(0.0)
            metrics[f"ILD@{topk}"].append(0.0)
            metrics[f"ICSI@{topk}"].append(0.0)
            continue

        cate_mass = np.zeros(num_categories, dtype=np.float64)
        cats_list = []
        category_counts = {}
        total_category_hits = 0

        for item_id in recs:
            categories = extract_categories(cat_matrix, item_id)
            cats_list.append(set(categories))
            if not categories:
                continue

            weight = 1.0 / len(categories)
            for category_id in categories:
                cate_mass[category_id - 1] += weight
                category_counts[category_id] = category_counts.get(category_id, 0) + 1
                total_category_hits += 1

        entropy = 0.0
        if num_categories > 1 and cate_mass.sum() > 0:
            entropy = calculate_entropy(cate_mass) / np.log2(num_categories)
        coverage = float(np.count_nonzero(cate_mass) / num_categories) if num_categories > 0 else 0.0

        dist_sum = 0.0
        pairs = 0
        for left_idx in range(len(cats_list)):
            for right_idx in range(left_idx + 1, len(cats_list)):
                union = len(cats_list[left_idx].union(cats_list[right_idx]))
                inter = len(cats_list[left_idx].intersection(cats_list[right_idx]))
                sim = inter / union if union > 0 else 0.0
                dist_sum += 1.0 - sim
                pairs += 1

        ild = dist_sum / pairs if pairs > 0 else 0.0

        icsi = 0.0
        if total_category_hits > 0:
            icsi = sum((count / total_category_hits) ** 2 for count in category_counts.values())

        metrics[f"Entropy@{topk}"].append(entropy)
        metrics[f"Coverage@{topk}"].append(coverage)
        metrics[f"ILD@{topk}"].append(ild)
        metrics[f"ICSI@{topk}"].append(icsi)

    return {
        metric_name: float(np.mean(values)) if values else 0.0
        for metric_name, values in metrics.items()
    }

def calculate_comprehensive_metrics(model, dataset, eval_payload, topk=20, batch_size=1024, name="Method"):
    cat_field = find_category_field(dataset)
    cat_matrix = dataset.get_item_feature()[cat_field].cpu().numpy() if cat_field else None
    num_categories = dataset.num(cat_field) - 1 if cat_field else 0

    predict_items = []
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

            _, topk_indices = torch.topk(scores, topk, dim=-1)
            predict_items.extend(topk_indices.detach().cpu().numpy().tolist())
            target_items.extend(sample["target_items"] for sample in batch)

    return compute_d3rec_style_metrics(target_items, predict_items, cat_matrix, num_categories, topk)
