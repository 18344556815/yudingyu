# -*- coding: utf-8 -*-
"""Export D3Rec's cached game clean_df_C20.pt to the SMLDR RecBole format."""

import argparse
import ast
import json
import math
import pickle
import re
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = PROJECT_ROOT / "datasets" / "raw" / "game" / "clean_df_C20.pt"
DEFAULT_OUTPUT = PROJECT_ROOT / "datasets" / "game_d3rec_c20_811"
DEFAULT_DATASET_NAME = "game_d3rec_c20_811"
DEFAULT_SPLIT = [8, 1, 1]
CATEGORY_CANDIDATES = ["cate", "category", "class", "genre", "genres", "tags"]


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Export D3Rec's game clean_df_C20.pt cache into RecBole sequential "
            "benchmark files for SMLDR/MMR/DPP comparison."
        )
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="Path to clean_df_C20.pt")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT, help="Directory for benchmark files")
    parser.add_argument("--dataset-name", type=str, default=DEFAULT_DATASET_NAME, help="RecBole dataset prefix")
    parser.add_argument("--split-ratio", type=int, nargs=3, default=DEFAULT_SPLIT, metavar=("TRAIN", "VALID", "TEST"))
    parser.add_argument("--max-seq-len", type=int, default=200, help="Maximum history length kept per row")
    parser.add_argument(
        "--drop-duplicate-user-item",
        action="store_true",
        help="Keep only the earliest interaction for duplicated user-item pairs.",
    )
    return parser.parse_args()


def patch_torch_load():
    import torch

    original_load = torch.load

    def patched_load(*args, **kwargs):
        if "weights_only" not in kwargs:
            kwargs["weights_only"] = False
        return original_load(*args, **kwargs)

    torch.load = patched_load
    return torch


def load_torch_or_pickle_cache(path):
    torch_error = None
    try:
        torch = patch_torch_load()
        return torch.load(path, map_location="cpu")
    except Exception as exc:  # pragma: no cover - fallback for broken local torch installs
        torch_error = exc

    try:
        with zipfile.ZipFile(path) as archive:
            data_members = [name for name in archive.namelist() if name.endswith("/data.pkl")]
            if not data_members:
                raise ValueError(f"No data.pkl member found inside {path}")
            return pickle.loads(archive.read(data_members[0]))
    except Exception as pickle_error:
        raise RuntimeError(
            "Failed to load the cache with torch.load and with the direct pickle fallback. "
            f"torch error: {torch_error}; pickle fallback error: {pickle_error}"
        ) from pickle_error


def find_category_column(df):
    for candidate in CATEGORY_CANDIDATES:
        if candidate in df.columns:
            return candidate
    raise ValueError(f"Could not find a category-like column in clean_df columns: {df.columns.tolist()}")


def normalize_timestamp_column(series):
    numeric = pd.to_numeric(series, errors="coerce")
    if numeric.notna().all():
        return numeric.astype(float)

    parsed = pd.to_datetime(series, errors="coerce")
    if parsed.notna().all():
        return (parsed.astype("int64") / 1_000_000_000).astype(float)

    bad_examples = series[pd.isna(numeric) & pd.isna(parsed)].head(5).tolist()
    raise ValueError(f"Could not parse timestamp values. Examples: {bad_examples}")


def load_clean_df(path):
    obj = load_torch_or_pickle_cache(path)
    if isinstance(obj, dict) and "clean_df" in obj:
        df = obj["clean_df"].copy()
        cache_obj = obj
    elif isinstance(obj, pd.DataFrame):
        df = obj.copy()
        cache_obj = {}
    else:
        keys = list(obj.keys()) if isinstance(obj, dict) else "N/A"
        raise ValueError(f"Expected a DataFrame or a dict with key clean_df, got {type(obj)} with keys {keys}")

    category_col = find_category_column(df)
    required = ["user", "item", "timestamp", category_col]
    missing = [column for column in required if column not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns in clean_df: {missing}")

    keep_cols = ["user", "item", "timestamp", category_col]
    if "rating" in df.columns:
        keep_cols.insert(2, "rating")

    df = df[keep_cols].rename(columns={category_col: "category"}).copy()
    if "rating" not in df.columns:
        df["rating"] = 1.0

    df = df.dropna(subset=["user", "item", "timestamp"]).copy()
    df["user"] = df["user"].astype(str)
    df["item"] = df["item"].astype(str)
    df["timestamp"] = normalize_timestamp_column(df["timestamp"])
    df = df.sort_values(["user", "timestamp"], kind="stable").reset_index(drop=True)
    return df, cache_obj


def split_group_by_user(df, ratio):
    train_parts = []
    valid_parts = []
    test_parts = []

    sum_ratio = sum(ratio)
    test_ratio = round(ratio[2] / sum_ratio, 3)
    sum_ratio -= ratio[2]
    valid_ratio = round(ratio[1] / sum_ratio, 3)

    for _, df_user in df.groupby("user", sort=True):
        num_items = len(df_user)
        num_test = int(np.ceil(num_items * test_ratio))
        num_valid = int(np.ceil((num_items - num_test) * valid_ratio))
        num_train = int(num_items - num_test - num_valid)

        train_parts.append(df_user.iloc[:num_train])
        valid_parts.append(df_user.iloc[num_train : num_train + num_valid])
        test_parts.append(df_user.iloc[num_train + num_valid : num_train + num_valid + num_test])

    return (
        pd.concat(train_parts, ignore_index=True),
        pd.concat(valid_parts, ignore_index=True),
        pd.concat(test_parts, ignore_index=True),
    )


def flatten_categories(value):
    if value is None:
        return []
    if isinstance(value, float) and math.isnan(value):
        return []
    if isinstance(value, (list, tuple, set, np.ndarray)):
        flattened = []
        for item in value:
            flattened.extend(flatten_categories(item))
        return flattened
    if isinstance(value, dict):
        flattened = []
        for key, item in value.items():
            if isinstance(item, bool) and item:
                flattened.append(key)
            else:
                flattened.extend(flatten_categories(item))
        return flattened

    text = str(value).strip()
    if not text or text.lower() in {"nan", "none", "null"}:
        return []

    if (text.startswith("[") and text.endswith("]")) or (text.startswith("{") and text.endswith("}")):
        try:
            return flatten_categories(ast.literal_eval(text))
        except (SyntaxError, ValueError):
            pass

    if "|" in text:
        return [part for part in text.split("|") if part.strip()]
    if "," in text:
        return [part for part in text.split(",") if part.strip()]
    return [text]


def category_token(value):
    token = str(value).strip().replace("&", "and")
    token = re.sub(r"\s+", "_", token)
    token = re.sub(r"[^0-9A-Za-z_+\-]+", "_", token)
    token = re.sub(r"_+", "_", token).strip("_")
    return token or "unknown_category"


def normalize_category_list(value):
    tokens = [category_token(item) for item in flatten_categories(value)]
    tokens = [token for token in tokens if token]
    return sorted(set(tokens)) if tokens else ["unknown_category"]


def build_item_table(df):
    item_categories = {}
    for item, group in df.groupby("item", sort=True):
        categories = set()
        for value in group["category"]:
            categories.update(normalize_category_list(value))
        item_categories[str(item)] = sorted(categories) if categories else ["unknown_category"]

    rows = [
        {"item_id:token": item, "class:token_seq": " ".join(categories)}
        for item, categories in sorted(item_categories.items())
    ]
    return pd.DataFrame(rows, columns=["item_id:token", "class:token_seq"]), item_categories


def trim_history(items, max_seq_len):
    if max_seq_len is None or max_seq_len <= 0:
        return [str(item).strip() for item in items]
    return [str(item).strip() for item in items[-max_seq_len:]]


def format_item_token_seq(items):
    return " ".join(str(item).strip() for item in items)


def group_split_by_user(df):
    if df.empty:
        return {}

    grouped = {}
    df = df.sort_values(["user", "timestamp"], kind="stable")
    for user, group in df.groupby("user", sort=False):
        grouped[user] = group.reset_index(drop=True)
    return grouped


def build_rows_for_targets(user, history_items, target_df, max_seq_len):
    rows = []
    running_history = [str(item) for item in history_items]

    for _, row in target_df.iterrows():
        target_item = str(row["item"])
        target_time = float(row["timestamp"])

        if not running_history:
            running_history.append(target_item)
            continue

        rows.append(
            {
                "user_id:token": str(user),
                "item_id_list:token_seq": format_item_token_seq(trim_history(running_history, max_seq_len)),
                "item_id:token": target_item,
                "timestamp:float": target_time,
            }
        )
        running_history.append(target_item)

    return rows, running_history


def build_sequential_benchmark_tables(train_df, valid_df, test_df, max_seq_len):
    grouped_train = group_split_by_user(train_df)
    grouped_valid = group_split_by_user(valid_df)
    grouped_test = group_split_by_user(test_df)

    users = sorted(set(grouped_train) | set(grouped_valid) | set(grouped_test))
    train_rows = []
    valid_rows = []
    test_rows = []

    for user in users:
        train_part = grouped_train.get(user, pd.DataFrame(columns=train_df.columns))
        valid_part = grouped_valid.get(user, pd.DataFrame(columns=valid_df.columns))
        test_part = grouped_test.get(user, pd.DataFrame(columns=test_df.columns))

        train_items = train_part["item"].astype(str).tolist()
        if len(train_items) >= 2:
            train_target_df = train_part.iloc[1:].reset_index(drop=True)
            built_rows, reconstructed_train = build_rows_for_targets(
                user, [train_items[0]], train_target_df, max_seq_len
            )
            train_rows.extend(built_rows)
        else:
            reconstructed_train = train_items

        built_rows, reconstructed_train_valid = build_rows_for_targets(
            user, reconstructed_train, valid_part, max_seq_len
        )
        valid_rows.extend(built_rows)

        built_rows, _ = build_rows_for_targets(user, reconstructed_train_valid, test_part, max_seq_len)
        test_rows.extend(built_rows)

    columns = ["user_id:token", "item_id_list:token_seq", "item_id:token", "timestamp:float"]
    return (
        pd.DataFrame(train_rows, columns=columns),
        pd.DataFrame(valid_rows, columns=columns),
        pd.DataFrame(test_rows, columns=columns),
    )


def write_benchmark(output_dir, dataset_name, train_inter_df, valid_inter_df, test_inter_df, item_df, stats):
    output_dir.mkdir(parents=True, exist_ok=True)

    item_path = output_dir / f"{dataset_name}.item"
    train_path = output_dir / f"{dataset_name}.train.inter"
    valid_path = output_dir / f"{dataset_name}.valid.inter"
    test_path = output_dir / f"{dataset_name}.test.inter"
    stats_path = output_dir / f"{dataset_name}.stats.json"

    item_df.to_csv(item_path, sep="\t", index=False)
    train_inter_df.to_csv(train_path, sep="\t", index=False)
    valid_inter_df.to_csv(valid_path, sep="\t", index=False)
    test_inter_df.to_csv(test_path, sep="\t", index=False)

    with stats_path.open("w", encoding="utf-8") as handle:
        json.dump(stats, handle, indent=2, ensure_ascii=True)

    print(f"Wrote item file: {item_path}")
    print(f"Wrote train file: {train_path}")
    print(f"Wrote valid file: {valid_path}")
    print(f"Wrote test file: {test_path}")
    print(f"Wrote stats file: {stats_path}")


def main():
    args = parse_args()

    df, cache_obj = load_clean_df(args.input)
    if args.drop_duplicate_user_item:
        before = len(df)
        df = df.drop_duplicates(subset=["user", "item"], keep="first").reset_index(drop=True)
        print(f"Dropped duplicated user-item rows: {before - len(df)}")

    train_df, valid_df, test_df = split_group_by_user(df, args.split_ratio)
    item_df, item_categories = build_item_table(df)
    train_inter_df, valid_inter_df, test_inter_df = build_sequential_benchmark_tables(
        train_df, valid_df, test_df, args.max_seq_len
    )

    all_categories = {category for categories in item_categories.values() for category in categories}
    stats = {
        "input": str(args.input),
        "dataset_name": args.dataset_name,
        "split_ratio": args.split_ratio,
        "max_seq_len": args.max_seq_len,
        "drop_duplicate_user_item": bool(args.drop_duplicate_user_item),
        "cache_keys": sorted(cache_obj.keys()) if isinstance(cache_obj, dict) else [],
        "num_users": int(df["user"].nunique()),
        "num_items": int(df["item"].nunique()),
        "num_categories": int(len(all_categories)),
        "num_interactions": int(len(df)),
        "min_user_interactions": int(df.groupby("user").size().min()),
        "min_item_interactions": int(df.groupby("item").size().min()),
        "train_interactions": int(len(train_df)),
        "valid_interactions": int(len(valid_df)),
        "test_interactions": int(len(test_df)),
        "train_rows": int(len(train_inter_df)),
        "valid_rows": int(len(valid_inter_df)),
        "test_rows": int(len(test_inter_df)),
    }

    write_benchmark(
        args.output_dir,
        args.dataset_name,
        train_inter_df,
        valid_inter_df,
        test_inter_df,
        item_df,
        stats,
    )

    print("")
    print("Recommended SMLDR config:")
    print(f"  dataset = '{args.dataset_name}'")
    print(f"  data_path = '{args.output_dir.parent.resolve()}'")
    print("  benchmark_filename = ['train', 'valid', 'test']")
    print("  load_col = {'inter': ['user_id', 'item_id_list', 'item_id', 'timestamp'], 'item': ['item_id', 'class']}")
    print("  alias_of_item_id = ['item_id_list']")
    print("  LIST_SUFFIX = '_list'")
    print("  ITEM_LIST_LENGTH_FIELD = 'item_length'")
    print("  topk = [20]")


if __name__ == "__main__":
    main()
