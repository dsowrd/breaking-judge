"""Final M1 evaluation (experiments/PLAN_final_1127.md), written before the results.

For each ablation: 3-seed ensemble (mean of predictions), round accuracy on the rounds shared with the base, and the
paired battle-bootstrap difference base - ablation (5000 resamples of whole battles, seed 0): 95% CI, one-sided
p = P(diff <= 0), two-sided p = 2 * min(P(diff <= 0), P(diff >= 0)). Also the blue rule on the same rounds and the
per-seed accuracies.

    $MLAVL_PY tools/battle/ablation_eval.py --base vq2_ft_Technique --abl m1_swap_Technique m1_shuffle_Technique ...
Writes logs/final/m1_eval.json and prints a markdown table.
"""
import argparse
import json
import os

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
KEY = ['competition', 'battle_id', 'round']


SEEDS = (0, 1, 2)


def runs(prefix):
    return [os.path.join(ROOT, 'logs/wdsf', f'{prefix}_s{s}', 'predictions.csv') for s in SEEDS]


def ens(prefix):
    dfs = [pd.read_csv(p).set_index(KEY) for p in runs(prefix)]
    out = dfs[0][['margin']].copy()
    out['pred'] = np.mean([d.loc[out.index, 'pred'].values for d in dfs], 0)
    seeds = [float((np.sign(d.pred) == np.sign(d.margin)).mean()) for d in dfs]
    return out, seeds


def main(a):
    global SEEDS
    SEEDS = tuple(a.seeds)
    base, base_seeds = ens(a.base)
    res = {}
    for ab in a.abl:
        x, seeds = ens(ab)
        idx = base.index.intersection(x.index)
        m = np.sign(base.loc[idx, 'margin'].values)
        cb = (np.sign(base.loc[idx, 'pred'].values) == m).astype(float)
        ca = (np.sign(x.loc[idx, 'pred'].values) == m).astype(float)
        rule = float((m > 0).mean())
        battles = pd.Series(range(len(idx)), index=idx).groupby(level=[0, 1]).apply(lambda g: g.values).tolist()
        rng = np.random.default_rng(0)
        diffs = []
        for _ in range(5000):
            pick = np.concatenate([battles[i] for i in rng.integers(len(battles), size=len(battles))])
            diffs.append(cb[pick].mean() - ca[pick].mean())
        diffs = np.array(diffs)
        le, ge = float((diffs <= 0).mean()), float((diffs >= 0).mean())
        res[ab] = dict(n=len(idx), base_acc=float(cb.mean()), abl_acc=float(ca.mean()), rule=rule,
                       diff=float(cb.mean() - ca.mean()), ci=[float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))],
                       p_one_sided=le, p_two_sided=min(1.0, 2 * min(le, ge)), abl_seeds=seeds, base_seeds=base_seeds)
    os.makedirs(os.path.join(ROOT, 'logs/final'), exist_ok=True)
    json.dump(res, open(os.path.join(ROOT, 'logs/final', a.out), 'w'), indent=1)
    print('| ablation | n | ablation acc (seeds) | base acc | base - ablation [95% CI] | p one-sided | p two-sided | rule |')
    print('|---|---|---|---|---|---|---|---|')
    for ab, r in res.items():
        print(f"| {ab} | {r['n']} | {r['abl_acc']:.3f} ({' '.join(f'{s:.3f}' for s in r['abl_seeds'])}) | {r['base_acc']:.3f} | "
              f"{r['diff']:+.3f} [{r['ci'][0]:+.3f}, {r['ci'][1]:+.3f}] | {r['p_one_sided']:.3f} | {r['p_two_sided']:.3f} | {r['rule']:.3f} |")


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--base', required=True)
    p.add_argument('--abl', nargs='+', required=True)
    p.add_argument('--out', default='m1_eval.json')
    p.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2], help='follow-up 1201: 10-seed ensembles')
    main(p.parse_args())
