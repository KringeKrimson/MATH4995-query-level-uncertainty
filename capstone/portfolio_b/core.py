"""Frozen Portfolio B essential analyses. All outcome inputs come from passing source gates."""
from collections import defaultdict
from decimal import Decimal, localcontext
from math import fsum
from time import perf_counter

import numpy as np

from .inputs import (CAPTURE_TIER, PHASE5, RELEASE_TIER, load_json, read_csv, sha, validated_data,
                     write_csv, write_json)
from .statistics import (DRAWS, TOL, auc_draws, bootstrap_counts, credit_totals, factorial_scores, interval,
                         ordered_groups, pair_draw_batch, pair_masks, pair_states, rank_auc, require,
                         transition_table, weighted_auc, weights)

CONTRASTS = ('I-F', 'L-P', 'F-P', 'I-L', 'Interaction', 'I-P')
READOUT_LABELS = ('R0', 'R2')


def keys(meta):
    return {key: meta[key] for key in ('tier', 'cohort', 'label', 'anomalous', 'model', 'task')}


def contrasts(s):
    p, f, l, i = (s[k] for k in ('P', 'F', 'L', 'I'))
    return dict(zip(CONTRASTS, (i - f, l - p, f - p, i - l, i - f - l + p, i - p)))


def check_contrasts(c):
    errors = [c['Interaction'] - (c['I-F'] - c['L-P']), c['Interaction'] - (c['I-L'] - c['F-P']),
              c['I-P'] - (c['I-F'] + c['F-P']), c['I-P'] - (c['I-L'] + c['L-P'])]
    maximum = max(float(np.max(np.abs(x)[np.isfinite(x)], initial=0)) for x in errors)
    require(maximum <= TOL, 'Factorial contrast conservation failed')
    return maximum


def primary_interpretation(ci):
    lo, hi = ci['ci_low'], ci['ci_high']
    if lo is None or hi is None:
        return 'unresolved (invalid resample rate)'
    if lo > .01:
        return 'practically positive at the exploratory yardstick'
    if hi < -.01:
        return 'practically negative at the exploratory yardstick'
    if lo > -.01 and hi < .01:
        return 'small at the exploratory yardstick'
    if lo > 0:
        return 'positive direction, unresolved magnitude'
    if hi < 0:
        return 'negative direction, unresolved magnitude'
    return 'unresolved direction and magnitude'


def factorial(repo, out):
    started = perf_counter()
    score_rows, effect_rows, checks, draws_digest = [], [], [], {}
    endpoint = {r['model']: float(r['R0_auroc']) for r in read_csv(repo / PHASE5 / 'lambda.csv')
                if float(r['final_mass']) == 1}
    for meta, data in validated_data(out):
        y = data['labels']
        capture = meta['tier'] == CAPTURE_TIER
        readouts = READOUT_LABELS if capture else ('Raw',)
        measurements, points = {}, {}
        key = keys(meta) | dict(n=len(y), n_positive=int(y.sum()), n_negative=int((~y).sum()))
        aggregate_max = 0.
        for v in readouts:
            grid = data[f'grid_{v}']
            layer, token = weights(grid.shape[1]), weights(grid.shape[2])
            measure = factorial_scores(grid, layer, token)
            measure['I'] = data[f'I_{v}']
            require(all(np.all(np.isfinite(s) & (s >= 0) & (s <= 1)) for s in measure.values()),
                    'Factorial cell score range failed')
            for name in ('F', 'L'):
                matrix, axis = (grid[:, -1, :], token) if name == 'F' else (grid[:, :, -1], layer)
                axis = axis.tolist()
                verify = np.array([fsum(p * w for p, w in zip(row, axis)) for row in matrix.tolist()])
                aggregate_max = max(aggregate_max, float(np.max(np.abs(verify - measure[name]))))
            require(aggregate_max <= TOL, 'Factorial independent scalar aggregation failed')
            points[v] = {}
            for cell, score in measure.items():
                group, ties = weighted_auc(y, ordered_groups(score), np.ones((1, len(y)), dtype=np.int32))
                auc = rank_auc(y, score)
                require(abs(auc - group[0]) <= TOL, 'Grouped and midrank AUROC mismatch')
                if capture:
                    require(abs(auc - pair_states(y, score).mean() / 2) <= TOL,
                            'Midrank and direct pair AUROC mismatch')
                points[v][cell] = float(auc)
                score_rows.append(key | dict(readout=v, cell=cell, auc=float(auc), n_unique=len(np.unique(score)),
                                             pn_tie_fraction=float(ties[0])))
            measurements[v] = measure
        if capture:
            require(all(np.array_equal(measurements['R0'][c], measurements['R2'][c]) for c in ('P', 'F')),
                    'Final row factorial cells are not shared')
            model = 'Phi' if meta['cohort'] == 'capture_phi' else 'Qwen'
            require(abs(points['R0']['F'] - endpoint[model]) <= TOL, 'Archived Phase 5 final-row AUROC mismatch')
        score_vectors = {f'{v}_{cell}': s for v, m in measurements.items() for cell, s in m.items()
                         if v != 'R2' or cell not in ('P', 'F')}
        draw_vectors = auc_draws(y, data['cluster'], score_vectors)
        draw_contrasts = {}
        point_contrasts = {}
        maximum = 0.
        for v in readouts:
            drawn_scores = {c: draw_vectors[f'{"R0" if v == "R2" and c in ("P", "F") else v}_{c}']
                            for c in measurements[v]}
            draw_contrasts[v] = contrasts(drawn_scores)
            point_contrasts[v] = contrasts(points[v])
            maximum = max(maximum, check_contrasts(draw_contrasts[v]), check_contrasts(point_contrasts[v]))
            for c, delta in point_contrasts[v].items():
                ci = interval(draw_contrasts[v][c])
                effect_rows.append(key | dict(readout=v, contrast=c, point=float(delta), **ci,
                                               method=meta['resampling'], interpretation=(primary_interpretation(ci)
                                               if c == 'I-F' else 'Exploratory supplementary contrast')))
        historical_diff = None
        if capture:
            for c in ('I-F', 'L-P', 'Interaction'):
                draws = draw_contrasts['R2'][c] - draw_contrasts['R0'][c]
                delta = point_contrasts['R2'][c] - point_contrasts['R0'][c]
                ci = interval(draws)
                if c == 'I-F' and meta['resampling'] == 'paired class-stratified question bootstrap':
                    historical = meta['historical_primary']
                    historical_diff = float(np.max(np.abs(np.array([ci['ci_low'], ci['ci_high']]) - historical['interval95'])))
                    require(historical_diff <= TOL and abs(delta - historical['point']) <= TOL,
                            'Paired factorial bootstrap differs from historical IC replay')
                effect_rows.append(key | dict(readout='R2-R0', contrast=c, point=float(delta), **ci,
                                               method=meta['resampling'], interpretation='Across-readout bridge'))
        path = out / 'private' / f"{meta['cohort']}_factorial.npz"
        np.savez(path, **score_vectors, **{f'auc_{name}': values for name, values in draw_vectors.items()})
        draws_digest[meta['cohort']] = sha(path)
        checks.append(keys(meta) | dict(status='pass', point_and_draw_conservation_max_error=maximum,
                                        independent_scalar_aggregation_max_error=aggregate_max,
                                        historical_ic_interval_max_error=historical_diff,
                                        finite_draws=int(np.isfinite(next(iter(draw_vectors.values()))).sum())))
        print(f"Factorial: {meta['cohort']} ({meta['resampling']})", flush=True)
    write_csv(out / 'factorial_scores.csv', score_rows)
    write_csv(out / 'factorial_contrasts.csv', effect_rows)
    regular = [r for r in effect_rows if r['readout'] == 'Raw' and r['contrast'] == 'I-F' and not r['anomalous']]
    synthesis = dict(tier=RELEASE_TIER, n=len(regular), min=min(r['point'] for r in regular),
                     max=max(r['point'] for r in regular), signs={name: sum(np.sign(r['point']) == d for r in regular)
                                                                  for name, d in [('positive', 1), ('negative', -1), ('zero', 0)]})
    synthesis['signs'] = {name: int(n) for name, n in synthesis['signs'].items()}
    write_json(out / 'factorial_validation.json', dict(status='pass' if len(checks) == 11 else 'partial', cohorts=checks,
                                                      bootstraps=DRAWS, cache_sha256=draws_digest,
                                                      regular_release_summary=synthesis, seconds=perf_counter() - started))


def factorial_cache(out, cohort, receipt):
    path = out / 'private' / f'{cohort}_factorial.npz'
    require(sha(path) == receipt['cache_sha256'][cohort], 'Factorial cache changed')
    with np.load(path, allow_pickle=False) as data:
        return dict(data)


def capture_data(out):
    return ((meta, data) for meta, data in validated_data(out) if meta['tier'] == CAPTURE_TIER)


def derived_movement(gains, losses, changed):
    return dict(gain=gains, loss=losses, net=gains - losses, gross=gains + losses,
                changed=changed, offset_mass=2 * np.minimum(gains, losses))


def all_strict_reversals(a, b):
    # A strict reversal satisfies one orientation only, so there is no double count.
    return int(np.count_nonzero((a[:, None] > a[None, :]) & (b[:, None] < b[None, :])))


def pair_decomposition(repo, out):
    started = perf_counter()
    prior = load_json(out / 'factorial_validation.json')
    lambda_rows = read_csv(repo / PHASE5 / 'lambda.csv')
    point_rows, tables, checks = [], [], []
    for meta, data in capture_data(out):
        cohort = meta['cohort']
        factor = factorial_cache(out, cohort, prior)
        y = data['labels']
        model = 'Phi' if cohort == 'capture_phi' else 'Qwen'
        score_pairs = {'I': (data['I_R0'], data['I_R2']), 'J': (data['J_R0'], data['J_R2']),
                       'F': (factor['R0_F'], factor['R0_F'])}
        by_method, matrices, draw_parts = {}, {}, {name: [] for name in score_pairs}
        for name, (old, new) in score_pairs.items():
            a, b = pair_states(y, old), pair_states(y, new)
            table = transition_table(a, b)
            amount = int(table.sum())
            counts = credit_totals(table)
            require(amount == int(y.sum()) * int((~y).sum()), 'P/N pair conservation failed')
            require(sum(int(table[i].sum()) * i for i in range(3)) == int(a.sum()) and
                    sum(int(table[:, i].sum()) * i for i in range(3)) == int(b.sum()), 'Pair table margins failed')
            require(abs(a.mean() / 2 - rank_auc(y, old)) <= TOL and
                    abs(b.mean() / 2 - rank_auc(y, new)) <= TOL, 'Pair table credit AUROC mismatch')
            if name == 'F':
                require(counts == (0, 0, 0), 'Final-row negative control had off-diagonal mass')
            if name == 'I':
                expected = 1737 if model == 'Phi' else 1760
                require(counts[0] - counts[1] == 2 * expected, 'Original full IC net pair credit mismatch')
            comparison = keys(meta) | dict(comparison=name, pair_total=amount)
            for i, from_state in enumerate(('loss', 'tie', 'win')):
                for j, to_state in enumerate(('loss', 'tie', 'win')):
                    tables.append(comparison | dict(from_state=from_state, to_state=to_state,
                                                    count=int(table[i, j]), fraction=float(table[i, j] / amount)))
            gains, losses, changed = counts[0] / (2 * amount), counts[1] / (2 * amount), counts[2] / amount
            point = derived_movement(gains, losses, changed)
            strict_reversals = int(table[0, 2] + table[2, 0])
            strictly_corrected, strictly_spoiled = int(table[0, 2]), int(table[2, 0])
            all_reversals = all_strict_reversals(old, new) if name != 'F' else 0
            row, = [r for r in lambda_rows if r['model'] == model and
                    (r['original_mass'] == 'True' if name == 'I' else float(r['final_mass']) == (0 if name == 'J' else 1))]
            require(all_reversals == int(row['strict_pair_reversals']), 'Archived label-free strict reversals mismatch')
            by_method[name] = dict(comparison=comparison, point=point, pair_counts=counts, table=table,
                                   strict_reversals=strict_reversals, strictly_corrected=strictly_corrected,
                                   strictly_spoiled=strictly_spoiled, all_strict_reversals=all_reversals)
            if name != 'F':
                matrices[name] = pair_masks(a, b)
        grouped_net_parts = []
        j_groups = [ordered_groups(s) for s in score_pairs['J']]
        for count_matrix in bootstrap_counts(y, data['cluster']):
            for name, masks in matrices.items():
                draw_parts[name].append(pair_draw_batch(y, count_matrix, masks))
            p = count_matrix[:, y].sum(axis=1)
            n = count_matrix[:, ~y].sum(axis=1)
            zero = np.where(p * n > 0, 0., np.nan)
            draw_parts['F'].append((zero, zero, zero))
            ja, jb = (weighted_auc(y, g, count_matrix)[0] for g in j_groups)
            grouped_net_parts.append(jb - ja)
        compare = {'I': factor['auc_R2_I'] - factor['auc_R0_I'], 'J': np.concatenate(grouped_net_parts),
                   'F': factor['auc_R0_F'] - factor['auc_R0_F']}
        for name, method in by_method.items():
            arrays = tuple(np.concatenate(v) for v in zip(*draw_parts[name]))
            draws = derived_movement(*arrays)
            require(np.allclose(draws['net'], compare[name], rtol=0, atol=TOL, equal_nan=True),
                    'Pair net failed draw-by-draw grouped AUROC check')
            effect = {k: interval(v) for k, v in draws.items()}
            primary = method['point']
            table = method['table']
            mc = method['comparison']
            known = effect['net']
            if name == 'I' and meta['resampling'] == 'paired class-stratified question bootstrap':
                require(np.allclose([known['ci_low'], known['ci_high']], meta['historical_primary']['interval95'],
                                    rtol=0, atol=TOL), 'Pair method did not reproduce the original bootstrap interval')
            takeaway = 'report magnitudes without categorical assignment'
            if effect['gross']['ci_high'] is not None and effect['gross']['ci_high'] < .01:
                takeaway = 'small gross movement before offsetting'
            elif (known['ci_low'] is not None and known['ci_low'] > -.01 and known['ci_high'] < .01 and
                  effect['offset_mass']['ci_low'] > .01):
                takeaway = 'substantial offsetting with a small net change'
            n_all = len(y) * (len(y) - 1) // 2
            scalars = dict(**{k: float(v) for k, v in primary.items()},
                           auc_r0=float((table[1].sum() + 2 * table[2].sum()) / (2 * mc['pair_total'])),
                           auc_r2=float((table[:, 1].sum() + 2 * table[:, 2].sum()) / (2 * mc['pair_total'])),
                           doubled_gain_credit=method['pair_counts'][0], doubled_loss_credit=method['pair_counts'][1],
                           changed_count=method['pair_counts'][2], strict_corrected=method['strictly_corrected'],
                           strict_spoiled=method['strictly_spoiled'], strict_reversal_fraction=method['strict_reversals'] / mc['pair_total'],
                           tie_created=int(table[0, 1] + table[2, 1]), tie_resolved=int(table[1, 0] + table[1, 2]),
                           tie_preserved=int(table[1, 1]), offset_share=float(primary['offset_mass'] / primary['gross']) if primary['gross'] else None,
                           all_question_pairs=n_all, all_strict_reversals=method['all_strict_reversals'],
                           same_label_strict_reversals=method['all_strict_reversals'] - method['strict_reversals'],
                           same_label_pair_total=n_all - mc['pair_total'])
            point_rows.append(mc | scalars | {f'{k}_{limit}': v for k, x in effect.items() for limit, v in x.items()} |
                              dict(method=meta['resampling'], interpretation=takeaway))
            checks.append(mc | dict(status='pass', exact_pair_conservation=True, grouped_bootstrap_draws=DRAWS,
                                    max_grouped_net_error=float(np.max(np.abs(draws['net'] - compare[name])[np.isfinite(compare[name])], initial=0.0)),
                                    archived_label_free_counts_reconstructed=True))
        print(f'Pair decomposition: {cohort}', flush=True)
    write_csv(out / 'pair_transitions.csv', tables)
    write_csv(out / 'pair_movement.csv', point_rows)
    write_json(out / 'pair_validation.json', dict(status='pass' if len(checks) == 6 else 'partial', checks=checks,
                                                  seconds=perf_counter() - started))


def cell_partition(layer, token):
    mass = layer[:, None] * token
    retained = np.zeros(mass.shape, dtype=bool)
    retained[-3:-1, -3:] = True
    omitted = ~retained
    omitted[-1] = False
    return mass, retained, omitted


def cell_components(old, new, layer, token):
    require(np.array_equal(old[:, -1], new[:, -1]), 'Localization requires an invariant final row')
    mass, retained, omitted = cell_partition(layer, token)
    contributions = (new.astype(float) - old.astype(float)) * mass
    epsilon = float(mass[omitted].sum())
    return contributions, retained, omitted, epsilon


def localization_fixture():
    layer, token = np.array([.125, .125, .25, .5]), np.full(4, .25)
    mass, retained, omitted = cell_partition(layer, token)
    old = np.zeros((1, 4, 4))
    new = np.zeros_like(old)
    new[0, retained] = 1
    new[0, 2, 3] = 0
    parts, _, _, epsilon = cell_components(old, new, layer, token)
    d_c = float(parts[0, retained].sum())
    require(d_c == epsilon > 0, 'Exact-zero localization boundary fixture failed')
    for value in (0., 1.):
        new_copy, old_copy = new.copy(), old.copy()
        new_copy[0, omitted] = value
        old_copy[0, omitted] = 1 - value
        part, *_ = cell_components(old_copy, new_copy, layer, token)
        require(part.sum() == d_c + (2 * value - 1) * epsilon, 'Sharp endpoint fixture failed')
    reverse, *_ = cell_components(new, old, layer, token)
    require(reverse[0, retained].sum() == -epsilon, 'Negative retained localization fixture failed')
    new[0, -1, -1] = 1
    try:
        cell_components(old, new, layer, token)
    except ValueError:
        return dict(sharp_endpoints=True, equality=True, negative=True, rejected_nonshared_final=True)
    raise ValueError('Nonshared final row was accepted')


def omitted_weight_decimal(entries, tokens):
    with localcontext() as ctx:
        ctx.prec = 65
        a = [Decimal(-i * i).exp() for i in range(entries)]
        b = [Decimal(-i * i).exp() for i in range(tokens)]
        return float(sum(a[3:]) / sum(a) + sum(a[1:3]) / sum(a) * sum(b[3:]) / sum(b))


def localization(repo, out):
    started = perf_counter()
    require(load_json(out / 'pair_validation.json')['status'] in ('pass', 'partial'), 'Pair stage is required')
    fixtures = localization_fixture()
    prior = load_json(repo / PHASE5 / 'summary.json')['observed_pointwise_score_shifts']
    localized, cells, checks = [], [], []
    for meta, data in capture_data(out):
        old, new = data['grid_R0'], data['grid_R2']
        n, entries, tokens = old.shape
        layer, token = weights(entries), weights(tokens)
        contributions, keep, omit, eps = cell_components(old, new, layer, token)
        model = 'Phi' if meta['cohort'] == 'capture_phi' else 'Qwen'
        expected = 0.0000891009851087 if model == 'Phi' else 0.0001139223804341
        require(abs(eps - expected) <= 1e-15 and abs(eps - omitted_weight_decimal(entries, tokens)) <= 1e-15,
                'Omitted mass does not match the two independent numerical anchors')
        delta = data['I_R2'] - data['I_R0']
        dc, remainder = contributions[:, keep].sum(axis=1), contributions[:, omit].sum(axis=1)
        raw = new.astype(float) - old.astype(float)
        indices = [list(zip(*np.nonzero(mask))) for mask in (keep, omit)]
        direct = np.array([[fsum(float(row[i, j]) * float(layer[i]) * float(token[j]) for i, j in subset)
                            for subset in indices] for row in raw])
        conservative = delta - 2 * eps
        sharp = dc - eps
        exact = contributions.sum(axis=(1, 2))
        max_error = max(np.max(np.abs(exact - delta)), np.max(np.abs(dc + remainder - delta)),
                        np.max(np.abs(dc - direct[:, 0])), np.max(np.abs(remainder - direct[:, 1])))
        require(max_error <= TOL and np.max(np.abs(remainder)) <= eps + TOL and
                np.all(sharp + TOL >= conservative) and np.all(delta <= dc + eps + TOL),
                'Localization split, bound or independent reduction failed')
        require(abs(float(delta.min()) - prior[model]['minimum']) <= TOL, 'Original minimum shift mismatch')
        # Equivalent to sum(abs(c)) - abs(sum(c)), without subtracting nearly
        # equal values or injecting the rounding error of two separately saved scores.
        positive = np.maximum(contributions[:, :-1], 0).sum(axis=(1, 2))
        negative = np.maximum(-contributions[:, :-1], 0).sum(axis=(1, 2))
        cancellation = 2 * np.minimum(positive, negative)
        require(np.allclose(cancellation, np.abs(contributions[:, :-1]).sum(axis=(1, 2)) - np.abs(delta),
                            rtol=0, atol=TOL), 'Cell cancellations disagree with triangle-inequality calculation')
        key = keys(meta)
        six = [(i, j, contributions[:, i, j]) for i, j in zip(*np.nonzero(keep))]
        summary = []
        for i, j, values in six + [(None, None, remainder)]:
            summary.append(key | dict(cell='Omitted remainder' if i is None else f'Entry {i} · token {j}',
                                      entry=i, token=j, entry_offset=None if i is None else i - (entries - 1),
                                      token_offset=None if j is None else j - (tokens - 1),
                                      mean_signed=float(values.mean()), mean_absolute=float(np.abs(values).mean())))
        signed_error = abs(sum(r['mean_signed'] for r in summary) - delta.mean())
        require(signed_error <= TOL, 'Weighted cell means do not conserve mean shift')
        cells.extend(summary)
        certified_sharp = int((sharp > TOL).sum())
        localized.append(key | dict(entries=entries, tokens=tokens, omitted_weight=eps,
                                    six_cell_weight=float((layer[:, None] * token)[keep].sum()), min_delta=float(delta.min()),
                                    mean_delta=float(delta.mean()), min_conservative_slack=float(conservative.min()),
                                    min_sharp_slack=float(sharp.min()), n=n, certified_conservative=int((conservative > TOL).sum()),
                                    certified_sharp=certified_sharp, max_identity_error=float(max_error),
                                    mean_full_cell_cancellation=float(cancellation.mean())))
        checks.append(key | dict(status='pass', all_queries_certified=certified_sharp == n,
                                  max_identity_error=float(max_error), mean_signed_conservation_error=float(signed_error),
                                  scalar_omitted_weight=omitted_weight_decimal(entries, tokens),
                                  exact_final_row_preserved=True))
        print(f"Localization: {meta['cohort']}, {certified_sharp}/{n} sharp certificates", flush=True)
    write_csv(out / 'localization.csv', localized)
    write_csv(out / 'cell_contributions.csv', cells)
    write_json(out / 'localization_validation.json', dict(status='pass' if len(checks) == 2 else 'partial',
                                                          fixtures=fixtures, checks=checks, seconds=perf_counter() - started))
