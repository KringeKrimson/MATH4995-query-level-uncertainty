"""Tie-exact score summaries and weighted, paired bootstrap calculations."""
from time import perf_counter

import numpy as np

DRAWS = 10_000
SEED = 4995
BATCH = 128
TOL = 1e-12


def require(condition, message):
    if not condition:
        raise ValueError(message)


def weights(size):
    mass = np.exp(-(np.arange(size, dtype=float) - (size - 1)) ** 2)
    return mass / mass.sum()


def factorial_scores(grid, layer=None, token=None):
    """One fixed score grid in question, entry, token order."""
    grid = np.asarray(grid, dtype=float)
    layer = weights(grid.shape[1]) if layer is None else layer
    token = weights(grid.shape[2]) if token is None else token
    return {
        'P': grid[:, -1, -1],
        'F': np.sum(grid[:, -1, :] * token, axis=1),
        'L': np.sum(grid[:, :, -1] * layer, axis=1),
        'I': np.sum(grid * layer[:, None] * token, axis=(1, 2)),
    }


def ordered_groups(score):
    order = np.argsort(score, kind='stable')
    sorted_score = score[order]
    starts = np.r_[0, np.flatnonzero(sorted_score[1:] != sorted_score[:-1]) + 1]
    return order, starts


def doubled_midranks(score):
    order, starts = ordered_groups(score)
    stops = np.r_[starts[1:], len(order)]
    rank = np.empty(len(order), dtype=np.int64)
    rank[order] = np.repeat(starts + stops + 1, stops - starts)
    return rank


def rank_auc(labels, score):
    positives = int(labels.sum())
    denominator = 2 * positives * (len(labels) - positives)
    if not denominator:
        return np.nan
    return (int(doubled_midranks(score)[labels].sum()) - positives * (positives + 1)) / denominator


def pair_states(labels, score):
    positive = score[labels][:, None]
    negative = score[~labels][None, :]
    return 2 * (positive > negative).astype(np.int8) + (positive == negative)


def weighted_auc(labels, groups, counts):
    order, starts = groups
    sizes = np.diff(np.r_[starts, len(order)])
    sorted_counts = counts[:, order]
    positive = sorted_counts * labels[order]
    negative = sorted_counts - positive
    if np.any(sizes != 1):
        positive = np.add.reduceat(positive, starts, axis=1, dtype=np.int64)
        negative = np.add.reduceat(negative, starts, axis=1, dtype=np.int64)
    lower = np.cumsum(negative, axis=1, dtype=np.int64) - negative
    denominator = positive.sum(axis=1) * negative.sum(axis=1)
    gain = (positive * (2 * lower + negative)).sum(axis=1)
    tied = (positive * negative).sum(axis=1)
    with np.errstate(divide='ignore', invalid='ignore'):
        return gain / (2 * denominator), tied / denominator


def cluster_codes(keys):
    indices = {}
    return np.array([indices.setdefault(key, len(indices)) for key in keys], dtype=np.int32)


def draw_method(clusters):
    if int(clusters.max()) + 1 == len(clusters):
        return 'paired class-stratified question bootstrap'
    return 'paired question-cluster bootstrap'


def bootstrap_counts(labels, clusters, draws=DRAWS, batch=BATCH):
    generator = np.random.Generator(np.random.PCG64(SEED))
    positives = np.flatnonzero(labels)
    negatives = np.flatnonzero(~labels)
    num_clusters = int(clusters.max()) + 1
    clustered = num_clusters < len(labels)
    for first in range(0, draws, batch):
        counts = np.empty((min(batch, draws - first), len(labels)), dtype=np.int32)
        for row in counts:
            if clustered:
                sample = generator.choice(num_clusters, num_clusters, replace=True)
                row[:] = np.bincount(sample, minlength=num_clusters)[clusters]
            else:
                sample = generator.choice(len(positives), len(positives), replace=True)
                row[positives] = np.bincount(sample, minlength=len(positives))
                sample = generator.choice(len(negatives), len(negatives), replace=True)
                row[negatives] = np.bincount(sample, minlength=len(negatives))
        yield counts


def auc_draws(labels, clusters, scores, draws=DRAWS):
    groups = {name: ordered_groups(score) for name, score in scores.items()}
    totals = {name: [] for name in scores}
    for counts in bootstrap_counts(labels, clusters, draws):
        for name, score_groups in groups.items():
            totals[name].append(weighted_auc(labels, score_groups, counts)[0])
    return {name: np.concatenate(parts) for name, parts in totals.items()}


def interval(draws):
    valid = np.isfinite(draws)
    invalid_fraction = float((~valid).mean())
    bounds = (None, None)
    if invalid_fraction <= 0.01 and valid.any():
        bounds = tuple(float(x) for x in np.quantile(draws[valid], [.025, .975], method='linear'))
    return dict(ci_low=bounds[0], ci_high=bounds[1], valid_draws=int(valid.sum()),
                invalid_fraction=invalid_fraction)


def pair_masks(old, new):
    shift = new - old
    return (np.maximum(shift, 0).astype(float), np.maximum(-shift, 0).astype(float),
            (shift != 0).astype(float))


def pair_draw_batch(labels, counts, masks):
    positive = np.ascontiguousarray(counts[:, labels], dtype=float)
    negative = np.ascontiguousarray(counts[:, ~labels], dtype=float)
    denominator = positive.sum(axis=1) * negative.sum(axis=1)
    numerators = [(positive @ mask * negative).sum(axis=1) for mask in masks]
    with np.errstate(divide='ignore', invalid='ignore'):
        return tuple(v / (scale * denominator) for v, scale in zip(numerators, (2, 2, 1)))


def literal_transitions(labels, old, new):
    """Scalar reference for fixtures only."""
    table = np.zeros((3, 3), dtype=np.int64)
    for i in np.flatnonzero(labels):
        for j in np.flatnonzero(~labels):
            a = 0 if old[i] < old[j] else (2 if old[i] > old[j] else 1)
            b = 0 if new[i] < new[j] else (2 if new[i] > new[j] else 1)
            table[a, b] += 1
    return table


def transition_table(old, new):
    return np.bincount((3 * old + new).ravel(), minlength=9).reshape(3, 3)


def credit_totals(table):
    denominator = int(table.sum())
    gains = int(2 * table[0, 2] + table[0, 1] + table[1, 2])
    losses = int(2 * table[2, 0] + table[1, 0] + table[2, 1])
    changed = int(denominator - table.trace())
    return gains, losses, changed


def synthetic_checks():
    grid = np.array([[[.10, .30], [.20, .90]]])
    scores = factorial_scores(grid, np.array([.25, .75]), np.array([.4, .6]))
    require(np.allclose([scores[k][0] for k in ('P', 'F', 'L', 'I')], [.90, .62, .75, .52]),
            'Synthetic factorial orientation failed')
    labels = np.array([1, 1, 0, 0], dtype=bool)
    constant = factorial_scores(np.full((4, 33, 3), .25))
    for score in constant.values():
        require(np.allclose(score, .25) and rank_auc(labels, score) == .5, 'Constant grid failed')
    old = np.array([2., 1., 1., 2.])
    new = np.array([2., 3., 2., 1.])
    old_states, new_states = pair_states(labels, old), pair_states(labels, new)
    table = transition_table(old_states, new_states)
    require(np.array_equal(table, literal_transitions(labels, old, new)), 'Literal pair table mismatch')
    require(rank_auc(labels, old) == .5 and rank_auc(labels, new) == .875 and
            credit_totals(table) == (4, 1, 4), 'Specified tie fixture failed')
    for a in range(3):
        for b in range(3):
            ya = np.array([True, False])
            sa, sb = np.array([a, 1]), np.array([b, 1])
            counts = transition_table(pair_states(ya, sa), pair_states(ya, sb))
            require(counts[a, b] == counts.sum() == 1, 'Transition mapping failed')
            require(credit_totals(counts) == (max(0, b - a), max(0, a - b), int(a != b)),
                    'Directed pair credit failed')
    for clusters in (np.arange(4), cluster_codes(['A', 'B', 'C', 'A'])):
        counts = next(bootstrap_counts(labels, clusters, draws=25))
        masks = pair_masks(old_states, new_states)
        gain, loss, changed = pair_draw_batch(labels, counts, masks)
        group_old = weighted_auc(labels, ordered_groups(old), counts)[0]
        group_new = weighted_auc(labels, ordered_groups(new), counts)[0]
        for i, weights_row in enumerate(counts):
            use = np.repeat(np.arange(len(labels)), weights_row)
            explicit = literal_transitions(labels[use], old[use], new[use])
            size = int(explicit.sum())
            if not size:
                require(np.isnan(gain[i]) and np.isnan(group_old[i]), 'Degenerate draw was not dropped')
                continue
            g, h, c = credit_totals(explicit)
            require((gain[i], loss[i], changed[i]) == (g / (2 * size), h / (2 * size), c / size),
                    'Materialized pair resample disagrees with matrix counts')
            require(abs((group_new[i] - group_old[i]) - (gain[i] - loss[i])) < TOL,
                    'Materialized pair resample disagrees with grouped AUROC')
    return {'factorial': True, 'constant_grid': True, 'all_nine_transitions': True,
            'tie_fixture': True, 'materialized_draws_each_stratum_and_cluster': 25}


def benchmark():
    rng = np.random.default_rng(20261212)
    labels = np.arange(9000) < 4000
    scores = {str(i): rng.integers(0, 10_000, len(labels)).astype(float) for i in range(4)}
    time = perf_counter()
    auc_draws(labels, np.arange(len(labels)), scores, draws=384)
    group_seconds = perf_counter() - time
    labels = np.arange(2000) < 940
    old, new = (rng.integers(0, 1000, len(labels)).astype(float) for _ in range(2))
    masks = pair_masks(pair_states(labels, old), pair_states(labels, new))
    time = perf_counter()
    for counts in bootstrap_counts(labels, np.arange(len(labels)), draws=384):
        pair_draw_batch(labels, counts, masks)
    pair_seconds = perf_counter() - time
    return dict(synthetic_draws=384, grouped_n=9000, grouped_scores=4, grouped_seconds=group_seconds,
                grouped_seconds_per_10k_extrapolated=group_seconds * DRAWS / 384, pair_n=2000,
                pair_masks=3, pair_seconds=pair_seconds, pair_seconds_per_10k_extrapolated=pair_seconds * DRAWS / 384,
                batch=BATCH)
