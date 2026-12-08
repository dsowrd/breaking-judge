"""Evaluate the zero-shot VLM judge like every other model here (ours, experiments/PLAN_ext_1208.md).

Round accuracy with a battle bootstrap (5000, seed 0), one-sided p against 50% and against the blue rule on the same
rounds (`ours/wdsf_holdout.show`). `--ref` keeps only the rounds of another run (the primary test uses the 637 Technique
rounds of the pose models) and adds the paired difference to that run's seed ensemble.

    $MLAVL_PY tools/battle/vlm_eval.py logs/vlm/q3vl8b_wdsf_Technique --ref logs/wdsf/vq2_ft_Technique_s{0..9}
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from ours.eval_pair import boot, load  # noqa: E402
from ours.wdsf_holdout import KEY, show  # noqa: E402

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('run')
    p.add_argument('--ref', nargs='*')
    a = p.parse_args()
    d = pd.read_csv(os.path.join(a.run, 'predictions.csv'))
    name = os.path.basename(a.run.rstrip('/'))
    show(name + ', all rounds', d)
    if a.ref:
        r = load(a.ref).set_index(KEY)
        d = d.set_index(KEY)
        idx = r.index.intersection(d.index)
        print(f'reference rounds {len(r)}, shared {len(idx)}')
        d, r = d.loc[idx].reset_index(), r.loc[idx].reset_index()
        show(name + ', reference rounds', d)
        show(f'reference ({len(a.ref)} seeds)', r)
        c = d[KEY].assign(a=(np.sign(d.pred) == np.sign(d.margin)).astype(float).values,
                          b=(np.sign(r.pred) == np.sign(r.margin)).astype(float).values)
        v = boot(c, lambda x: x.a.mean() - x.b.mean())
        print(f'VLM - reference {c.a.mean() - c.b.mean():+.3f} [{np.percentile(v, 2.5):+.3f}, {np.percentile(v, 97.5):+.3f}] '
              f'two-sided p {2 * min((v <= 0).mean(), (v >= 0).mean()):.3f}')
    for src, g in d.groupby('source'):
        show(f'  turns: {src}', g)
