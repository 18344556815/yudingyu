import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
REAL_WORLD_ROOT = PROJECT_ROOT / 'Real-world'
RECSTEST_MOVIE_ROOT = PROJECT_ROOT.parent / 'recstest' / 'dataset' / 'movie'

if str(REAL_WORLD_ROOT) not in sys.path:
    sys.path.insert(0, str(REAL_WORLD_ROOT))

from preprocessing import PreProcess, set_random_seed  # noqa: E402


DEFAULT_RATINGS = RECSTEST_MOVIE_ROOT / 'ratings.dat'
DEFAULT_MOVIES = RECSTEST_MOVIE_ROOT / 'movies.dat'
DEFAULT_DATASET_NAME = 'movie_shared_811'
DEFAULT_D3REC_DATASET_DIR = REAL_WORLD_ROOT / 'dataset' / DEFAULT_DATASET_NAME
DEFAULT_BENCHMARK_OUTPUT = PROJECT_ROOT / 'comparison_data' / DEFAULT_DATASET_NAME
DEFAULT_SPLIT = [8, 1, 1]
LONG_CAT_DIST_TYPED_COLUMN = 'long_cat_dist:float_seq'


_original_torch_load = torch.load


def patched_torch_load(*args, **kwargs):
    if 'weights_only' not in kwargs:
        kwargs['weights_only'] = False
    return _original_torch_load(*args, **kwargs)


torch.load = patched_torch_load


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            'Build a shared MovieLens-1M experiment source from recstest/dataset/movie, '
            'then export both a D3Rec-ready dataset cache and a RecBole sequential benchmark '
            'from the same chronological clean/split result.'
        )
    )
    parser.add_argument('--ratings-input', type=Path, default=DEFAULT_RATINGS, help='Path to ratings.dat')
    parser.add_argument('--movies-input', type=Path, default=DEFAULT_MOVIES, help='Path to movies.dat')
    parser.add_argument(
        '--dataset-name',
        type=str,
        default=DEFAULT_DATASET_NAME,
        help='Shared dataset name for the D3Rec dataset folder and RecBole benchmark prefix',
    )
    parser.add_argument(
        '--d3rec-dataset-dir',
        type=Path,
        default=DEFAULT_D3REC_DATASET_DIR,
        help='Output directory for the D3Rec dataset files and caches',
    )
    parser.add_argument(
        '--benchmark-output-dir',
        type=Path,
        default=DEFAULT_BENCHMARK_OUTPUT,
        help='Output directory for the RecBole benchmark files',
    )
    parser.add_argument(
        '--split-ratio',
        type=int,
        nargs=3,
        default=DEFAULT_SPLIT,
        metavar=('TRAIN', 'VALID', 'TEST'),
        help='Chronological train/valid/test split ratio by user',
    )
    parser.add_argument('--drop-num', type=int, default=20, help='Minimum user/item/category frequency for D3Rec')
    parser.add_argument('--drop-rating', type=int, default=4, help='Minimum rating kept as a positive interaction')
    parser.add_argument('--max-seq-len', type=int, default=200, help='Maximum history length kept per benchmark row')
    parser.add_argument('--seed', type=int, default=1, help='Random seed used by the D3Rec preprocessing pipeline')
    parser.add_argument(
        '--force-rebuild',
        action='store_true',
        help='Delete existing clean/split cache files before rebuilding the shared dataset',
    )
    return parser.parse_args()


def parse_genres(raw_value):
    if pd.isna(raw_value):
        return ['unknown_category']

    genres = [token.strip() for token in str(raw_value).split('|') if token.strip()]
    return genres if genres else ['unknown_category']


def read_raw_movie_source(ratings_path, movies_path):
    ratings_df = pd.read_csv(
        ratings_path,
        sep='::',
        engine='python',
        names=['user', 'item', 'rating', 'timestamp'],
        encoding='latin-1',
    )
    movies_df = pd.read_csv(
        movies_path,
        sep='::',
        engine='python',
        names=['item', 'title', 'genres'],
        encoding='latin-1',
    )

    movies_df['cate'] = movies_df['genres'].apply(parse_genres)
    merged = ratings_df.merge(movies_df[['item', 'cate']], on='item', how='inner')
    merged['timestamp'] = pd.to_numeric(merged['timestamp'], errors='raise')
    merged['rating'] = pd.to_numeric(merged['rating'], errors='raise')
    merged = merged[['user', 'item', 'rating', 'timestamp', 'cate']].copy()
    return merged


def write_d3rec_raw_csv(data_df, dataset_dir):
    dataset_dir.mkdir(parents=True, exist_ok=True)
    data_csv_path = dataset_dir / 'data.csv'
    data_df.to_csv(data_csv_path, index=False, header=False)
    print(f'Wrote D3Rec raw data file: {data_csv_path}')
    return data_csv_path


def clean_cache_paths(dataset_dir, drop_num, split_ratio):
    clean_df_path = dataset_dir / f'clean_df_C{drop_num}.pt'
    split_cache_path = dataset_dir / f'Clean_C{drop_num}_{split_ratio}.pt'.replace(' ', '')
    return clean_df_path, split_cache_path


def maybe_remove_cache_files(dataset_dir, drop_num, split_ratio, force_rebuild):
    clean_df_path, split_cache_path = clean_cache_paths(dataset_dir, drop_num, split_ratio)
    if not force_rebuild:
        return clean_df_path, split_cache_path

    for cache_path in [clean_df_path, split_cache_path]:
        if cache_path.exists():
            cache_path.unlink()
            print(f'Removed stale cache: {cache_path}')

    return clean_df_path, split_cache_path


def build_preprocess_args(args):
    return argparse.Namespace(
        seed=args.seed,
        dataset_name=args.dataset_name,
        str_cols=['user', 'item', 'rating', 'timestamp', 'cate', 'user_pref'],
        file_name='data.csv',
        drop_num=args.drop_num,
        drop_rating=args.drop_rating,
        split_ratio=list(args.split_ratio),
        sep=',',
    )


def run_d3rec_preprocess(args, dataset_dir):
    preprocess_args = build_preprocess_args(args)
    set_random_seed(args.seed)
    dataset = PreProcess(preprocess_args, str(dataset_dir), use_cache=False)
    return dataset


def load_clean_df(path):
    obj = torch.load(path, map_location='cpu')
    if not isinstance(obj, dict) or 'clean_df' not in obj:
        raise ValueError(
            f'Expected a dict with key clean_df in {path}, but got {type(obj)} with keys '
            f'{list(obj.keys()) if isinstance(obj, dict) else "N/A"}'
        )

    df = obj['clean_df'].copy()
    category_col = None
    for candidate in ['cate', 'category', 'class', 'genre']:
        if candidate in df.columns:
            category_col = candidate
            break
    if category_col is None:
        raise ValueError(f'Could not find a category-like column in clean_df columns: {df.columns.tolist()}')

    rename_map = {
        'user': 'user',
        'item': 'item',
        'rating': 'rating',
        'timestamp': 'timestamp',
        category_col: 'category',
    }
    required_cols = list(rename_map.keys())
    missing = [col for col in required_cols if col not in df.columns]
    if missing:
        raise ValueError(f'Missing required columns in clean_df: {missing}')

    df = df[required_cols].rename(columns=rename_map)
    df['timestamp'] = pd.to_numeric(df['timestamp'], errors='raise')
    df = df.sort_values(['user', 'timestamp'], kind='stable').reset_index(drop=True)
    return df, obj


def split_group_by_user(df, ratio):
    train_parts = []
    valid_parts = []
    test_parts = []

    sum_ratio = sum(ratio)
    test_ratio = round(ratio[2] / sum_ratio, 3)
    sum_ratio -= ratio[2]
    valid_ratio = round(ratio[1] / sum_ratio, 3)

    for _, df_user in df.groupby('user', sort=True):
        num_items = len(df_user)
        num_test = int(np.ceil(num_items * test_ratio))
        num_valid = int(np.ceil((num_items - num_test) * valid_ratio))
        num_train = int(num_items - num_test - num_valid)

        train_parts.append(df_user.iloc[:num_train])
        valid_parts.append(df_user.iloc[num_train:num_train + num_valid])
        test_parts.append(df_user.iloc[num_train + num_valid:num_train + num_valid + num_test])

    train_df = pd.concat(train_parts, ignore_index=True)
    valid_df = pd.concat(valid_parts, ignore_index=True)
    test_df = pd.concat(test_parts, ignore_index=True)
    return train_df, valid_df, test_df


def normalize_category_list(value):
    if isinstance(value, (list, tuple, np.ndarray)):
        return [str(x).strip() for x in value]
    if pd.isna(value):
        return []
    return [str(value).strip()]


def format_category_token_seq(categories):
    tokens = [token.replace(' ', '_') for token in normalize_category_list(categories) if token != '']
    return ' '.join(tokens) if tokens else 'unknown_category'


def build_item_table(df):
    item_df = df.drop_duplicates(subset='item')[['item', 'category']].copy()
    item_df['class:token_seq'] = item_df['category'].apply(format_category_token_seq)
    item_df = item_df.rename(columns={'item': 'item_id:token'})
    item_df['item_id:token'] = item_df['item_id:token'].astype(str)
    return item_df[['item_id:token', 'class:token_seq']]


def trim_history(items, max_seq_len):
    if max_seq_len is None or max_seq_len <= 0:
        return [str(item).strip() for item in items]
    return [str(item).strip() for item in items[-max_seq_len:]]


def format_item_token_seq(items):
    return ' '.join(str(item).strip() for item in items)


def parse_token_seq(raw_value):
    if pd.isna(raw_value):
        return []
    raw_value = str(raw_value).strip()
    return raw_value.split() if raw_value else []


def build_category_vocab_from_item_table(item_df):
    category_vocab = []
    seen = set()

    for raw_value in item_df['class:token_seq'].fillna(''):
        for token in parse_token_seq(raw_value):
            if token not in seen:
                seen.add(token)
                category_vocab.append(token)

    return category_vocab


def build_item_category_lookup(item_df):
    item_categories = {}
    for _, row in item_df.iterrows():
        item_categories[str(row['item_id:token'])] = parse_token_seq(row['class:token_seq'])
    return item_categories


def update_category_mass(category_mass, item_id, item_category_lookup, category_token_to_index):
    categories = item_category_lookup.get(str(item_id), [])
    if not categories:
        return

    weight = 1.0 / len(categories)
    for category_token in categories:
        idx = category_token_to_index.get(category_token)
        if idx is not None:
            category_mass[idx] += weight


def format_long_category_distribution(category_mass):
    total_mass = float(category_mass.sum())
    if total_mass <= 0:
        return ''

    normalized = category_mass / total_mass
    return ' '.join(f'{value:.8f}' for value in normalized.tolist())


def group_split_by_user(df):
    if df.empty:
        return {}

    grouped = {}
    df = df.copy()
    df['timestamp'] = pd.to_numeric(df['timestamp'], errors='raise')
    df = df.sort_values(['user', 'timestamp'], kind='stable')

    for user, group in df.groupby('user', sort=False):
        grouped[user] = group.reset_index(drop=True)
    return grouped


def build_rows_for_targets(
    user,
    history_items,
    target_df,
    max_seq_len,
    item_category_lookup,
    category_token_to_index,
):
    rows = []
    running_history = [str(item) for item in history_items]
    category_mass = np.zeros(len(category_token_to_index), dtype=np.float64)

    for item_id in running_history:
        update_category_mass(category_mass, item_id, item_category_lookup, category_token_to_index)

    for _, row in target_df.iterrows():
        target_item = str(row['item'])
        target_time = float(row['timestamp'])

        if not running_history:
            running_history.append(target_item)
            update_category_mass(category_mass, target_item, item_category_lookup, category_token_to_index)
            continue

        rows.append({
            'user_id:token': str(user),
            'item_id_list:token_seq': format_item_token_seq(trim_history(running_history, max_seq_len)),
            'item_id:token': target_item,
            'timestamp:float': target_time,
            LONG_CAT_DIST_TYPED_COLUMN: format_long_category_distribution(category_mass),
        })
        running_history.append(target_item)
        update_category_mass(category_mass, target_item, item_category_lookup, category_token_to_index)

    return rows, running_history


def build_sequential_benchmark_tables(train_df, valid_df, test_df, item_df, max_seq_len):
    grouped_train = group_split_by_user(train_df)
    grouped_valid = group_split_by_user(valid_df)
    grouped_test = group_split_by_user(test_df)
    category_vocab = build_category_vocab_from_item_table(item_df)
    category_token_to_index = {token: idx for idx, token in enumerate(category_vocab)}
    item_category_lookup = build_item_category_lookup(item_df)

    users = sorted(set(grouped_train) | set(grouped_valid) | set(grouped_test))
    train_rows, valid_rows, test_rows = [], [], []

    for user in users:
        train_part = grouped_train.get(user, pd.DataFrame(columns=train_df.columns))
        valid_part = grouped_valid.get(user, pd.DataFrame(columns=valid_df.columns))
        test_part = grouped_test.get(user, pd.DataFrame(columns=test_df.columns))

        train_items = train_part['item'].astype(str).tolist()
        if len(train_items) >= 2:
            train_target_df = train_part.iloc[1:].reset_index(drop=True)
            built_rows, reconstructed_train = build_rows_for_targets(
                user,
                [train_items[0]],
                train_target_df,
                max_seq_len,
                item_category_lookup,
                category_token_to_index,
            )
            train_rows.extend(built_rows)
        else:
            reconstructed_train = train_items

        built_rows, reconstructed_train_valid = build_rows_for_targets(
            user,
            reconstructed_train,
            valid_part,
            max_seq_len,
            item_category_lookup,
            category_token_to_index,
        )
        valid_rows.extend(built_rows)

        built_rows, _ = build_rows_for_targets(
            user,
            reconstructed_train_valid,
            test_part,
            max_seq_len,
            item_category_lookup,
            category_token_to_index,
        )
        test_rows.extend(built_rows)

    columns = [
        'user_id:token',
        'item_id_list:token_seq',
        'item_id:token',
        'timestamp:float',
        LONG_CAT_DIST_TYPED_COLUMN,
    ]
    return (
        pd.DataFrame(train_rows, columns=columns),
        pd.DataFrame(valid_rows, columns=columns),
        pd.DataFrame(test_rows, columns=columns),
        category_vocab,
    )


def write_benchmark(output_dir, dataset_name, train_inter_df, valid_inter_df, test_inter_df, item_df, stats):
    output_dir.mkdir(parents=True, exist_ok=True)

    item_path = output_dir / f'{dataset_name}.item'
    train_path = output_dir / f'{dataset_name}.train.inter'
    valid_path = output_dir / f'{dataset_name}.valid.inter'
    test_path = output_dir / f'{dataset_name}.test.inter'
    meta_path = output_dir / f'{dataset_name}.stats.json'

    item_df.to_csv(item_path, sep='\t', index=False)
    train_inter_df.to_csv(train_path, sep='\t', index=False)
    valid_inter_df.to_csv(valid_path, sep='\t', index=False)
    test_inter_df.to_csv(test_path, sep='\t', index=False)

    with meta_path.open('w', encoding='utf-8') as f:
        json.dump(stats, f, indent=2, ensure_ascii=True)

    print(f'Wrote item file: {item_path}')
    print(f'Wrote train file: {train_path}')
    print(f'Wrote valid file: {valid_path}')
    print(f'Wrote test file: {test_path}')
    print(f'Wrote stats file: {meta_path}')


def main():
    args = parse_args()

    raw_df = read_raw_movie_source(args.ratings_input, args.movies_input)
    raw_data_path = write_d3rec_raw_csv(raw_df, args.d3rec_dataset_dir)

    clean_df_path, split_cache_path = maybe_remove_cache_files(
        args.d3rec_dataset_dir,
        args.drop_num,
        list(args.split_ratio),
        args.force_rebuild,
    )
    processed_dataset = run_d3rec_preprocess(args, args.d3rec_dataset_dir)

    df, clean_obj = load_clean_df(clean_df_path)
    train_df, valid_df, test_df = split_group_by_user(df, args.split_ratio)
    item_df = build_item_table(df)
    train_inter_df, valid_inter_df, test_inter_df, category_vocab = build_sequential_benchmark_tables(
        train_df,
        valid_df,
        test_df,
        item_df,
        args.max_seq_len,
    )

    stats = {
        'source_ratings': str(args.ratings_input),
        'source_movies': str(args.movies_input),
        'd3rec_data_csv': str(raw_data_path),
        'd3rec_clean_df_cache': str(clean_df_path),
        'd3rec_split_cache': str(split_cache_path),
        'dataset_name': args.dataset_name,
        'split_ratio': list(args.split_ratio),
        'drop_num': int(args.drop_num),
        'drop_rating': int(args.drop_rating),
        'max_seq_len': int(args.max_seq_len),
        'num_users': int(df['user'].nunique()),
        'num_items': int(df['item'].nunique()),
        'num_categories': int(clean_obj.get('num_cate', -1)) if isinstance(clean_obj, dict) else -1,
        'num_interactions': int(len(df)),
        'train_interactions': int(len(train_df)),
        'valid_interactions': int(len(valid_df)),
        'test_interactions': int(len(test_df)),
        'train_rows': int(len(train_inter_df)),
        'valid_rows': int(len(valid_inter_df)),
        'test_rows': int(len(test_inter_df)),
        'long_cat_dist_exported': True,
        'long_cat_dist_category_vocab': category_vocab,
        'density': float(getattr(processed_dataset, 'density', 0.0)),
    }

    write_benchmark(
        args.benchmark_output_dir,
        args.dataset_name,
        train_inter_df,
        valid_inter_df,
        test_inter_df,
        item_df,
        stats,
    )

    print('')
    print('Shared experiment assets are ready.')
    print(f"  D3Rec dataset dir  : {args.d3rec_dataset_dir.resolve()}")
    print(f"  RecBole benchmark  : {args.benchmark_output_dir.resolve()}")
    print('')
    print('Recommended next steps:')
    print(f"  1. cd {REAL_WORLD_ROOT.resolve()}")
    print(
        f"  2. python train.py --dataset_name {args.dataset_name} --split_ratio "
        f"{args.split_ratio[0]} {args.split_ratio[1]} {args.split_ratio[2]}"
    )
    print(f"  3. python {PROJECT_ROOT.parent / 'recstest' / 'SMLDR' / 'SMLDR_VS_D3Rec_ml1m_aligned.py'}")
    print('')
    print('Recommended SMLDR config changes:')
    print(f"  dataset = '{args.dataset_name}'")
    print(f"  data_path = '{args.benchmark_output_dir.parent.resolve()}'")
    print("  benchmark_filename = ['train', 'valid', 'test']")
    print(
        "  load_col = {'inter': ['user_id', 'item_id_list', 'item_id', 'timestamp', 'long_cat_dist'], "
        "'item': ['item_id', 'class']}"
    )
    print("  alias_of_item_id = ['item_id_list']")
    print("  LIST_SUFFIX = '_list'")
    print("  ITEM_LIST_LENGTH_FIELD = 'item_length'")
    print("  topk = [20]")
    print("  valid_metric = 'Recall@20'")


if __name__ == '__main__':
    main()

