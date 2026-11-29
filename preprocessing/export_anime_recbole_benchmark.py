import argparse
import ast
import json
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = PROJECT_ROOT / "datasets" / "raw" / "anime" / "data.csv"
DEFAULT_OUTPUT = PROJECT_ROOT / "datasets" / "anime_d3rec_811"
DEFAULT_COLUMNS = ["user", "item", "rating", "timestamp", "category", "user_pref"]


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Export a RecBole benchmark dataset from D3Rec's anime csv using "
            "the same core filtering and a user-level split, with either D3Rec-style "
            "ordering or true chronological ordering for sequence models."
        )
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="Path to D3Rec anime data.csv")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="Directory that will receive the RecBole benchmark files",
    )
    parser.add_argument("--dataset-name", type=str, default="anime_d3rec_811", help="RecBole dataset prefix")
    parser.add_argument("--seed", type=int, default=1, help="Random seed used when order-mode=d3rec")
    parser.add_argument("--drop-num", type=int, default=20, help="Core threshold used by D3Rec")
    parser.add_argument("--drop-rating", type=float, default=4.0, help="Minimum rating kept during preprocessing")
    parser.add_argument(
        "--split-ratio",
        type=int,
        nargs=3,
        default=[8, 1, 1],
        metavar=("TRAIN", "VALID", "TEST"),
        help="User-level split ratio used for the export",
    )
    parser.add_argument(
        "--max-seq-len",
        type=int,
        default=50,
        help="Maximum history length kept in each RecBole sequential benchmark row",
    )
    parser.add_argument(
        "--order-mode",
        type=str,
        choices=["d3rec", "chronological"],
        default="chronological",
        help=(
            "Sequence ordering mode. 'd3rec' reproduces D3Rec anime preprocessing "
            "(shuffle then sort by user). 'chronological' preserves true user timestamp order."
        ),
    )
    return parser.parse_args()


def parse_category(value):
    if isinstance(value, list):
        return value
    if pd.isna(value) or value == "":
        return ["default_category"]

    parsed = ast.literal_eval(value)
    if isinstance(parsed, list):
        return parsed
    if pd.isna(parsed):
        return ["default_category"]
    return [str(parsed)]


def read_d3rec_csv(path):
    df = pd.read_csv(path, names=DEFAULT_COLUMNS)
    df = df[["user", "item", "rating", "timestamp", "category"]].copy()
    df["category"] = df["category"].apply(parse_category)
    return df


def drop_unactive(df, column, drop_num):
    counts = df.groupby(column).size()
    active_ids = counts[counts >= drop_num].index
    return df[df[column].isin(active_ids)]


def is_unactive(df, column, drop_num):
    counts = df.groupby(column).size()
    return (counts < drop_num).any()


def is_unactive_category(df, drop_num):
    categories = []
    for cate_list in df["category"]:
        categories.extend(cate_list)

    counts = pd.Series(categories).value_counts()
    selected = set(counts[counts >= drop_num].index.tolist())
    unique = set(categories)
    return len(unique - selected) > 0, selected


def drop_unactive_category(df, drop_num):
    while True:
        item_categories = df.drop_duplicates(subset="item")[["item", "category"]]
        has_unactive, selected = is_unactive_category(item_categories, drop_num)
        if not has_unactive:
            return df
        df = df[df["category"].apply(lambda x: all(c in selected for c in x))]


def core_filter(df, drop_num):
    while True:
        break_flag = False

        if not is_unactive(df, "user", drop_num):
            df = drop_unactive_category(df, drop_num)
            if not is_unactive(df, "user", drop_num) and not is_unactive(df, "item", drop_num):
                break_flag = True
        else:
            df = drop_unactive(df, "user", drop_num)

        if break_flag:
            break

        if not is_unactive(df, "item", drop_num):
            df = drop_unactive_category(df, drop_num)
            if not is_unactive(df, "user", drop_num) and not is_unactive(df, "item", drop_num):
                break_flag = True
        else:
            df = drop_unactive(df, "item", drop_num)

        if break_flag:
            break

    return df


def preprocess_like_d3rec(df, seed, drop_num, drop_rating, order_mode):
    df = df.drop_duplicates(subset=["user", "item"]).reset_index(drop=True)
    df = df[df["rating"] >= drop_rating].copy()
    df = core_filter(df, drop_num).copy()
    df["rating"] = 1.0

    if order_mode == "d3rec":
        np.random.seed(seed)
        df = df.sample(frac=1).reset_index(drop=True)
        df = df.sort_values(["user"], kind="stable").reset_index(drop=True)
        df["timestamp"] = np.arange(len(df), dtype=np.int64)
        return df

    df["timestamp"] = pd.to_numeric(df["timestamp"], errors="coerce")
    if df["timestamp"].isna().any():
        raise ValueError(
            "chronological order-mode requires numeric timestamps. "
            "Found non-numeric timestamps after reading the anime csv."
        )

    df = df.sort_values(["user", "timestamp"], kind="stable").reset_index(drop=True)
    return df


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
        valid_parts.append(df_user.iloc[num_train: num_train + num_valid])
        test_parts.append(df_user.iloc[num_train + num_valid: num_train + num_valid + num_test])

    train_df = pd.concat(train_parts, ignore_index=True)
    valid_df = pd.concat(valid_parts, ignore_index=True)
    test_df = pd.concat(test_parts, ignore_index=True)
    return train_df, valid_df, test_df


def format_category_token_seq(categories):
    tokens = [str(category).strip().replace(" ", "_") for category in categories]
    return " ".join(tokens) if tokens else "default_category"


def build_item_table(df):
    item_df = df.drop_duplicates(subset="item")[["item", "category"]].copy()
    item_df["class:token_seq"] = item_df["category"].apply(format_category_token_seq)
    item_df = item_df.rename(columns={"item": "item_id:token"})
    return item_df[["item_id:token", "class:token_seq"]]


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
    df = df.copy()
    df["timestamp"] = pd.to_numeric(df["timestamp"], errors="raise")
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

        built_rows, _ = build_rows_for_targets(
            user, reconstructed_train_valid, test_part, max_seq_len
        )
        test_rows.extend(built_rows)

    columns = ["user_id:token", "item_id_list:token_seq", "item_id:token", "timestamp:float"]
    train_inter_df = pd.DataFrame(train_rows, columns=columns)
    valid_inter_df = pd.DataFrame(valid_rows, columns=columns)
    test_inter_df = pd.DataFrame(test_rows, columns=columns)
    return train_inter_df, valid_inter_df, test_inter_df


def write_benchmark(output_dir, dataset_name, train_inter_df, valid_inter_df, test_inter_df, item_df, stats):
    output_dir.mkdir(parents=True, exist_ok=True)

    item_path = output_dir / f"{dataset_name}.item"
    train_path = output_dir / f"{dataset_name}.train.inter"
    valid_path = output_dir / f"{dataset_name}.valid.inter"
    test_path = output_dir / f"{dataset_name}.test.inter"
    meta_path = output_dir / f"{dataset_name}.stats.json"

    item_df.to_csv(item_path, sep="\t", index=False)
    train_inter_df.to_csv(train_path, sep="\t", index=False)
    valid_inter_df.to_csv(valid_path, sep="\t", index=False)
    test_inter_df.to_csv(test_path, sep="\t", index=False)

    with meta_path.open("w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2, ensure_ascii=True)

    print(f"Wrote item file: {item_path}")
    print(f"Wrote train file: {train_path}")
    print(f"Wrote valid file: {valid_path}")
    print(f"Wrote test file: {test_path}")
    print(f"Wrote stats file: {meta_path}")


def main():
    args = parse_args()

    df = read_d3rec_csv(args.input)
    processed = preprocess_like_d3rec(df, args.seed, args.drop_num, args.drop_rating, args.order_mode)
    train_df, valid_df, test_df = split_group_by_user(processed, args.split_ratio)
    item_df = build_item_table(processed)
    train_inter_df, valid_inter_df, test_inter_df = build_sequential_benchmark_tables(
        train_df, valid_df, test_df, args.max_seq_len
    )

    stats = {
        "input": str(args.input),
        "dataset_name": args.dataset_name,
        "seed": args.seed,
        "drop_num": args.drop_num,
        "drop_rating": args.drop_rating,
        "split_ratio": args.split_ratio,
        "max_seq_len": args.max_seq_len,
        "order_mode": args.order_mode,
        "num_users": int(processed["user"].nunique()),
        "num_items": int(processed["item"].nunique()),
        "num_categories": int(len({c for cats in processed["category"] for c in cats})),
        "num_interactions": int(len(processed)),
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
    print("Recommended SMLDR config changes:")
    print(f"  dataset = '{args.dataset_name}'")
    print(f"  data_path = '{args.output_dir.parent.resolve()}'")
    print("  benchmark_filename = ['train', 'valid', 'test']")
    print("  load_col = {'inter': ['user_id', 'item_id_list', 'item_id', 'timestamp'], 'item': ['item_id', 'class']}")
    print("  alias_of_item_id = ['item_id_list']")
    print("  LIST_SUFFIX = '_list'")
    print("  ITEM_LIST_LENGTH_FIELD = 'item_length'")
    print("  topk = [20]")
    print("  valid_metric = 'Recall@20'")
    print("  seed = 1")
    print(f"  order_mode = '{args.order_mode}'")


if __name__ == "__main__":
    main()
