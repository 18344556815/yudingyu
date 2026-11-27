"""Category-aware alpha-NDCG for the grouped per-user test protocol.

Clarke et al. (SIGIR 2008), Eq. (7). Each distinct item category is a
binary subtopic. Only held-out test items are relevant; earlier hits in a
category reduce the gain of later hits in that category.
"""

from math import log2


DEFAULT_ALPHA = 0.5


def alpha_ndcg_at_k(recommendations, targets, item_categories, k=20, alpha=DEFAULT_ALPHA):
    """Return alpha-NDCG@k for one user.

    ``item_categories`` maps item IDs to an iterable of category IDs. The
    ideal list is greedily constructed from the user's held-out test items,
    using the same binary multi-label gains as the actual list.
    """
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha must be between 0 and 1")
    if k <= 0:
        raise ValueError("k must be positive")

    relevant = set(targets)
    if not relevant:
        return 0.0
    missing = relevant.difference(item_categories)
    if missing:
        raise ValueError(f"Missing category metadata for {len(missing)} test target items")
    uncategorized = {item for item in relevant if not item_categories[item]}
    if uncategorized:
        raise ValueError(f"Missing categories for {len(uncategorized)} test target items")

    decay = 1.0 - alpha

    def gain(categories, counts):
        return sum(decay ** counts.get(category, 0) for category in categories)

    def add_categories(categories, counts):
        for category in categories:
            counts[category] = counts.get(category, 0) + 1

    dcg = 0.0
    seen_categories = {}
    for rank, item in enumerate(recommendations[:k], start=1):
        if item in relevant:
            categories = set(item_categories[item])
            dcg += gain(categories, seen_categories) / log2(rank + 1)
            add_categories(categories, seen_categories)

    if dcg == 0.0:
        return 0.0

    remaining = {item: set(item_categories[item]) for item in relevant}
    ideal_counts = {}
    ideal_dcg = 0.0
    for rank in range(1, min(k, len(remaining)) + 1):
        # Item ID is only a deterministic tie-breaker, not a relevance score.
        best = max(remaining, key=lambda item: (gain(remaining[item], ideal_counts), str(item)))
        categories = remaining.pop(best)
        ideal_dcg += gain(categories, ideal_counts) / log2(rank + 1)
        add_categories(categories, ideal_counts)

    # As noted in the paper, greedy ideal ordering is approximate for
    # multi-subtopic items and a run can very rarely exceed its DCG.
    return min(1.0, dcg / ideal_dcg) if ideal_dcg > 0.0 else 0.0
