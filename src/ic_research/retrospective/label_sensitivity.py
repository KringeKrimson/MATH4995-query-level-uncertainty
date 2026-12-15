"""Exact finite-sample envelopes under a binary label-flip budget."""
from dataclasses import dataclass
from fractions import Fraction
from itertools import combinations
from time import perf_counter

import numpy as np

from .core import capture_data, factorial_cache, keys
from .inputs import load_json, write_csv, write_json
from .statistics import doubled_midranks, pair_states, require


@dataclass(frozen=True)
class Endpoint:
    value: Fraction
    removed: int
    added: int

    @property
    def budget(self):
        return self.removed + self.added


def tails(labels, displaced, eligible):
    p = np.flatnonzero(labels & eligible)
    n = np.flatnonzero(~labels & eligible)
    return {
        'min': (p[np.lexsort((p, -displaced[p]))], n[np.lexsort((n, displaced[n]))]),
        'max': (p[np.lexsort((p, displaced[p]))], n[np.lexsort((n, -displaced[n]))]),
    }


def prefix_envelope(labels, displaced, eligible, bmax, fixed):
    """Use the greedy extremal selections conditional on class gains and losses."""
    orders = tails(labels, displaced, eligible)
    initial = int(displaced[labels].sum())
    n, m = len(labels), int(labels.sum())
    result = {}
    for side, (remove, add) in orders.items():
        removals = [int(x) for x in np.r_[0, np.cumsum(displaced[remove], dtype=np.int64)]]
        additions = [int(x) for x in np.r_[0, np.cumsum(displaced[add], dtype=np.int64)]]
        best = [None] * (bmax + 1)
        for r in range(min(bmax, len(remove)) + 1):
            options = (r,) if fixed and 2*r <= bmax and r <= len(add) else () if fixed else range(min(bmax-r, len(add)) + 1)
            for a in options:
                mp = m - r + a
                if not 0 < mp < n:
                    continue
                at = r + a
                val = Fraction(initial - removals[r] + additions[a], 2 * mp * (n - mp))
                incumbent = best[at]
                # Within a budget, ascending r then a preserves lexicographic first attainment.
                if incumbent is None or (val < incumbent.value if side == 'min' else val > incumbent.value):
                    best[at] = Endpoint(val, r, a)
        solution = []
        current = best[0]
        for candidate in best:
            if candidate is not None and (candidate.value < current.value if side == 'min' else candidate.value > current.value):
                current = candidate
            solution.append(current)
        result[side] = solution
    return result, orders


def direct_difference(labels, old, new):
    before = pair_states(labels, old)
    after = pair_states(labels, new)
    return Fraction(int(after.sum()) - int(before.sum()), 2 * before.size)


def brute_endpoints(labels, old, new, eligible, bmax, fixed):
    selected = np.flatnonzero(eligible)
    by_budget = []
    values = []
    for b in range(bmax+1):
        for indices in combinations(selected, b):
            changed = labels.copy()
            changed[list(indices)] ^= True
            if 0 < changed.sum() < len(labels) and (not fixed or changed.sum() == labels.sum()):
                values.append(direct_difference(changed, old, new))
        by_budget.append((min(values), max(values)))
    return by_budget


def synthetic_label_checks():
    fixtures = [([1, 1, 0, 0], [0, 0, 1, 2], [0, 1, 2, 2], [1, 1, 1, 1]),
                ([1, 0, 0, 0, 0, 0], [4, 3, 0, 1, 0, 2], [0, 3, 4, 1, 4, 2], [1, 1, 0, 1, 1, 0]),
                ([1, 1, 1, 1, 1, 0], [4, 3, 0, 1, 0, 2], [0, 3, 4, 1, 4, 2], [0, 0, 0, 0, 0, 0]),
                ([1, 1, 1, 1, 0, 0, 0, 0], [4, 3, 2, 4, 0, 2, 4, 3], [0, 3, 0, 1, 0, 2, 1, 1], [1]*8)]
    for idx, (y, old, new, selected) in enumerate(fixtures):
        y = np.array(y, dtype=bool)
        old, new = np.array(old), np.array(new)
        eligible = np.array(selected, dtype=bool)
        displaced = doubled_midranks(new) - doubled_midranks(old)
        for fixed in (False, True):
            actual, _ = prefix_envelope(y, displaced, eligible, len(y), fixed)
            expected = brute_endpoints(y, old, new, eligible, len(y), fixed)
            require([(lo.value, hi.value) for lo, hi in zip(actual['min'], actual['max'])] == expected,
                    'Brute-force label envelope does not match exact optimization')
            if idx == 0:
                require(expected[1] == ((0, 0) if fixed else (Fraction(-1, 6), Fraction(1, 6))) and
                        expected[2] == (Fraction(-1, 4), Fraction(1, 4)), 'Specified label fixture does not match')
    return dict(brute_force_fixtures=len(fixtures), both_prevalence_modes=True, exact_rational_agreement=True)


def witness(labels, orders, endpoint):
    removal, addition = orders
    flip = np.r_[removal[:endpoint.removed], addition[:endpoint.added]]
    relabeled = labels.copy()
    relabeled[flip] ^= True
    return relabeled, flip


def first_budget(rows, condition):
    return next((row['budget'] for row in rows if condition(row)), None)


def label_sensitivity(repo, out):
    started = perf_counter()
    for stage in ('factorial', 'pair', 'localization'):
        require(load_json(out / f'{stage}_validation.json')['status'] == 'pass', 'Complete core required for label extension')
    prior = load_json(out / 'factorial_validation.json')
    synthetic = synthetic_label_checks()
    all_rows, alternatives, milestones = [], [], []
    private_witnesses = {}
    checks = 0
    for meta, data in capture_data(out):
        y = data['labels']
        base = keys(meta)
        alternate = {'strict_alias_em': data['strict_alias_correct'].astype(bool),
                     'max_alias_rouge': data['max_alias_rouge_correct'].astype(bool)}
        distances = {name: int(np.count_nonzero(vec != y)) for name, vec in alternate.items()}
        eligible = np.logical_or.reduce([target != y for target in alternate.values()])
        comparison_budgets = sorted({0, 1, 5, 10, 20, len(y) // 20, *distances.values()})
        bmax = max(comparison_budgets)
        f = factorial_cache(out, meta['cohort'], prior)['R0_F']
        for name, (old, new) in {'I2-I0': (data['I_R0'], data['I_R2']), 'I0-F': (f, data['I_R0']),
                                 'I2-F': (f, data['I_R2'])}.items():
            displaced = doubled_midranks(new) - doubled_midranks(old)
            original = direct_difference(y, old, new)
            solved = {}
            for eligibility, mask in {'unrestricted': np.ones(len(y), dtype=bool), 'evaluator_disagreement': eligible}.items():
                for fixed in (False, True):
                    prevalence = 'fixed' if fixed else 'variable'
                    endpoints, orders = prefix_envelope(y, displaced, mask, bmax, fixed)
                    solved[eligibility, fixed] = endpoints
                    rows = []
                    for b, (lo, hi) in enumerate(zip(endpoints['min'], endpoints['max'])):
                        require(lo.value <= original <= hi.value and lo.budget <= b and hi.budget <= b,
                                'Label envelope inclusion or budget failed')
                        if b:
                            require(lo.value <= endpoints['min'][b-1].value and hi.value >= endpoints['max'][b-1].value,
                                    'Label envelope is not nested')
                        if fixed:
                            require(lo.removed == lo.added and hi.removed == hi.added, 'Fixed prevalence violated')
                        if b in comparison_budgets:
                            for side, edge in (('min', lo), ('max', hi)):
                                changed, flips = witness(y, orders[side], edge)
                                require(np.all(mask[flips]) and direct_difference(changed, old, new) == edge.value,
                                        'Witness does not attain the exact label extremum')
                                private_witnesses[f'{meta["cohort"]}/{name}/{eligibility}/{prevalence}/{b}/{side}'] = flips.tolist()
                                checks += 1
                        rows.append(base | dict(comparison=name, eligibility=eligibility, prevalence_mode=prevalence,
                                                budget=b, baseline=float(original), eligible_positive=int((mask & y).sum()),
                                                eligible_negative=int((mask & ~y).sum()), min=float(lo.value), max=float(hi.value),
                                                min_exact=str(lo.value), max_exact=str(hi.value), min_removed=lo.removed,
                                                min_added=lo.added, max_removed=hi.removed, max_added=hi.added))
                    all_rows.extend(rows)
                    milestones.append(base | dict(comparison=name, eligibility=eligibility, prevalence_mode=prevalence,
                                                  first_zero_budget=first_budget(rows, lambda r: r['min'] <= 0 <= r['max']),
                                                  first_strict_sign_reversal=first_budget(rows, lambda r:
                                                      (original > 0 and r['min'] < 0) or (original < 0 and r['max'] > 0)),
                                                  first_reach_margin=first_budget(rows, lambda r: r['min'] <= -.01 or r['max'] >= .01),
                                                  maximum_tested_budget=bmax))
            for b in range(bmax + 1):
                for dimension_a, dimension_b in ((('unrestricted', False), ('evaluator_disagreement', False)),
                                                  (('unrestricted', True), ('evaluator_disagreement', True)),
                                                  (('unrestricted', False), ('unrestricted', True)),
                                                  (('evaluator_disagreement', False), ('evaluator_disagreement', True))):
                    wide, narrow = solved[dimension_a], solved[dimension_b]
                    require(wide['min'][b].value <= narrow['min'][b].value <= narrow['max'][b].value <= wide['max'][b].value,
                            'Restricted envelope inclusion failed')
            for evaluator, actual in alternate.items():
                b = distances[evaluator]
                delta = direct_difference(actual, old, new)
                for (eligibility, fixed), envelope in solved.items():
                    if not fixed or actual.sum() == y.sum():
                        require(envelope['min'][b].value <= delta <= envelope['max'][b].value,
                                'Observed alternate label outside exact bounds')
                alternatives.append(base | dict(comparison=name, evaluator=evaluator, budget=b, n=len(y),
                                                positives=int(actual.sum()), added=int((actual & ~y).sum()),
                                                removed=int((~actual & y).sum()),
                                                auc_old=float(pair_states(actual, old).mean() / 2),
                                                auc_new=float(pair_states(actual, new).mean() / 2),
                                                delta=float(delta), delta_exact=str(delta)))
        print(f"Exact label bounds: {meta['cohort']}", flush=True)
    write_csv(out / 'label_sensitivity.csv', all_rows)
    write_csv(out / 'label_sensitivity_selected.csv', [r for r in all_rows if (r['budget'] in (0, 1, 5, 10, 20, 100) or
              any(a['cohort'] == r['cohort'] and a['budget'] == r['budget'] for a in alternatives))])
    write_csv(out / 'label_sensitivity_milestones.csv', milestones)
    write_csv(out / 'label_alternatives.csv', alternatives)
    write_json(out / 'private/label_endpoint_witnesses.json', private_witnesses)
    write_json(out / 'label_validation.json', dict(status='pass', synthetic=synthetic, verified_pair_count_witnesses=checks,
                                                   exact_nesting=True, alternative_label_inclusion=True,
                                                   seconds=perf_counter() - started))
