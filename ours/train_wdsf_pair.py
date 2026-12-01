"""Pairwise MLAVL for comparative judging (ours, Phase 5c improvement 1).

WDSF judges score a round with comparative sliders: the label is the margin between the two athletes of that round,
not a score of either performance alone. The paper's formulation (ours/train_wdsf.py: one turn -> its signed score)
lands at 51-53% round accuracy, below the 54.4% of "the second dancer wins". Here the same MLAVL (same modules,
prompts and auxiliary losses) scores both turns of a round with shared weights, and the loss is on the margin:
    d = s(blue turn) - s(red turn) in [-1, 1],  target t = clip(margin / S, -1, 1),  S = 3 std of the margins
    loss = 10 * MSE(d, t) + MLAVL triplet / CE terms on both turns (their MSE term switched off).
Scoring each turn separately keeps the paper's model (a per-performance score) and makes the prediction
antisymmetric by construction (swapping the athletes negates d).
Evaluation as in train_wdsf.py: 5 event-grouped folds, round accuracy (sign of d vs the judges' margin), and the
Spearman rho of d against the margin.

    CUDA_VISIBLE_DEVICES=0 $MLAVL_PY ours/train_wdsf_pair.py --name pair_total_s0 --target total --seed 0
"""
import argparse
import json
import os
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
from torch.utils.data import DataLoader, Dataset

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from models import loss as mlavl_loss  # noqa: E402
from ours.battle_dataset import crop_or_pad, windows  # noqa: E402
from ours.train_battle import aux_loss, build_model  # noqa: E402
from ours.train_wdsf import CRIT, D, build_rows, folds  # noqa: E402


def build_model_dim(cfg, device, in_dim):
    """MLAVL as in ours/train_battle.build_model but with the visual input dimension of a non-Swin feature (pose)."""
    import options
    from models.model import MLAVL
    c = options.parser.parse_args([])
    c.dataset, c.text_feature, c.n_text, c.n_query = 'rg', cfg.text_feature, cfg.n_text, 6
    c.extra = getattr(cfg, 'extra', '')
    if c.extra:
        in_dim -= 129    # the 128-d codes + has_pose on the --extra pose path; Swin keeps its own input
    c.clip_num, c.in_dim, c.dropout, c.learn_text = cfg.clip_num, in_dim, cfg.dropout, False
    c.ablate = getattr(cfg, 'ablate', 'none')    # final M1: no_text_graph drops the text->clip edges, as on RG
    names = pd.read_csv(cfg.action_list)['name'].tolist()
    return MLAVL(in_dim, 256, 8, 1, 3, 6, cfg.dropout, c, names).to(device)


def pairs(rows):
    by = {}
    for r in rows:
        by.setdefault((r['competition'], r['battle_id'], r['round']), {})[r['athlete']] = r
    out = []
    for k, d in by.items():
        if 'blue' in d and 'red' in d:
            out.append(dict(key=k, event=d['blue']['event'], margin=d['blue']['score'], b=d['blue'], r=d['red'],
                            source='hand' if d['blue']['source'] == 'hand' else 'auto'))
    return out


def feat_ablate(rows, mode, dim=128):
    """Final M1 (experiments/PLAN_final_1127.md): the RG pose-memory ablations on the breaking code input.
    Codes are the turn's visual input (vq2_ft: 64 upper | 64 lower, z-scored, so 0 = the mean code).
      swap:    each turn gets the codes of a turn from another battle (fixed permutation, resampled to its length)
      shuffle: the turn's clips in a fixed random order (audio keeps its order)
      upper / lower: keep one body half, set the other to 0
    Fixed with rng 0, independent of the training seed, as on RG."""
    if mode == 'none':
        return rows
    rng = np.random.default_rng(0)
    h = dim // 2
    if mode == 'swap':
        battle = [(r['competition'], r['battle_id']) for r in rows]
        perm = rng.permutation(len(rows))
        for _ in range(100):      # move any turn that drew its own battle to another position
            bad = [i for i in range(len(rows)) if battle[perm[i]] == battle[i]]
            if not bad:
                break
            for i in bad:
                j = int(rng.integers(len(rows)))
                perm[i], perm[j] = perm[j], perm[i]
        src = [r['v'] for r in rows]
        for r, j in zip(rows, perm):
            o = src[j]
            r['v'] = o[np.linspace(0, len(o) - 1, len(r['v'])).round().astype(int)].copy()
        return rows
    for r in rows:
        v = r['v'].copy()
        if mode == 'shuffle':
            v = v[rng.permutation(len(v))]
        elif mode == 'upper':
            v[:, h:dim] = 0
        elif mode == 'lower':
            v[:, :h] = 0
        r['v'] = v
    return rows


class PairDataset(Dataset):
    def __init__(self, P, n, S, seed):
        self.P, self.n, self.S, self.rng = P, n, S, np.random.default_rng(seed)

    def __len__(self):
        return len(self.P)

    def __getitem__(self, i):
        p = self.P[i]
        vb, ab = crop_or_pad(p['b']['v'], p['b']['a'], self.n, self.rng)
        vr, ar = crop_or_pad(p['r']['v'], p['r']['a'], self.n, self.rng)
        t = np.clip(p['margin'] / self.S, -1, 1)
        f = lambda x: torch.from_numpy(np.ascontiguousarray(x))
        return f(vb), f(ab), f(vr), f(ar), torch.tensor(t, dtype=torch.float32)


class WithinDataset(Dataset):
    """Two rounds of one battle (--within; PLAN_weekend_1106.md, seventh addendum). Same dancers, same blue rule: only the performance
    can differ between the two, so a model that only recognises dancers gains nothing from this target."""

    def __init__(self, P, n, S, Sw, seed):
        by = {}
        for p in P:
            by.setdefault(p['key'][:2], []).append(p)
        self.groups = [g for g in by.values() if len(g) >= 2]
        self.items = [(k, i) for k, g in enumerate(self.groups) for i in range(len(g))]
        self.n, self.S, self.Sw, self.rng = n, S, Sw, np.random.default_rng(seed)

    def __len__(self):
        return len(self.items) // 2    # same turns per epoch as the usual dataset at the same number of turns per batch

    def __getitem__(self, _):
        k, i = self.items[self.rng.integers(len(self.items))]
        g = self.groups[k]
        p, q = g[i], g[(i + self.rng.integers(1, len(g))) % len(g)]
        f = lambda x: torch.from_numpy(np.ascontiguousarray(x))
        turns = [crop_or_pad(x['v'], x['a'], self.n, self.rng) for x in (p['b'], q['b'], p['r'], q['r'])]
        t = lambda x: torch.tensor(x, dtype=torch.float32)
        return ([f(v) for v, _ in turns], [f(a) for _, a in turns], t(np.clip((p['margin'] - q['margin']) / self.Sw, -1, 1)),
                t(np.clip(p['margin'] / self.S, -1, 1)), t(np.clip(q['margin'] / self.S, -1, 1)))


def within_scale(P):
    """3 std of the margin differences between rounds of one battle"""
    by = {}
    for p in P:
        by.setdefault(p['key'][:2], []).append(p['margin'])
    d = [x - y for g in by.values() for i, x in enumerate(g) for y in g[i + 1:]]
    return 3 * float(np.std(d + [-x for x in d]))


def within_step(model, batch, mode, device):
    """output dict of the MLAVL forward, and the margin loss for --within only / mix"""
    V, A, dt, tp, tq = batch
    B = V[0].shape[0]
    o = model(torch.cat(V).to(device), torch.cat(A).to(device))
    s = o['output']
    dp, dq = s[:B] - s[2 * B:3 * B], s[B:2 * B] - s[3 * B:]
    loss = torch.mean((dp - dq - dt.to(device)) ** 2)
    if mode == 'mix':
        loss = loss + torch.mean((dp - tp.to(device)) ** 2) + torch.mean((dq - tq.to(device)) ** 2)
    return o, loss


def within_acc(P, pred):
    """share of pairs of rounds of one battle ordered as the judges' margins are"""
    by = {}
    for p, x in zip(P, pred):
        by.setdefault(p['key'][:2], []).append((p['margin'], x))
    ok = [np.sign(a[0] - b[0]) == np.sign(a[1] - b[1]) for g in by.values() for i, a in enumerate(g) for b in g[i + 1:]
          if a[0] != b[0] and a[1] != b[1]]
    return float(np.mean(ok)) if ok else 0.5


@torch.no_grad()
def turn_score(model, r, n, device):
    ws = windows(r['v'], r['a'], n)
    x = torch.from_numpy(np.stack([w[0] for w in ws])).to(device)
    y = torch.from_numpy(np.stack([w[1] for w in ws])).to(device)
    return model(x, y)['output'].mean().item()


def main(a):
    os.chdir(ROOT)
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    device = torch.device('cuda')
    rows = build_rows(a.target, feat=a.feat)
    if a.feat_ablate != 'none':
        assert a.feat in ('vq2_ft', 'vq2', 'vq'), '--feat_ablate is for the code input'
        rows = feat_ablate(rows, a.feat_ablate)
    if a.no_audio:
        for r in rows:
            r['a'] = np.zeros_like(r['a'])
    P = [p for p in pairs(rows) if p['margin'] != 0]
    S = 3 * float(np.std([p['margin'] for p in P]))
    Sw = within_scale(P)
    assign = folds(rows, a.folds)
    js = pd.read_csv(f'{D}/wdsf_judge_scores.csv').drop_duplicates(['competition', 'battle_id', 'round'])
    ids = {(c, b, r): {x, y} for c, b, r, x, y in zip(js.competition, js.battle_id, js['round'], js.blue_id, js.red_id)}
    cfg = SimpleNamespace(text_feature=a.text_feature, n_text=a.n_text, clip_num=a.clip_num, dropout=a.dropout,
                          learn_text=False, action_list=a.action_list, init=a.init, pose=False,
                          extra='pose' if a.feat.startswith('swin_') else '', ablate=a.ablate)
    print(f'{len(P)} rounds, target {a.target}, S = {S:.2f}', flush=True)
    pred = np.full(len(P), np.nan)
    E = sorted({int(e) for e in a.eval_epochs.split(',')} | {a.epochs})
    pred_e = {e: np.full(len(P), np.nan) for e in E}
    chosen = {}
    for f in range(a.folds):
        tr = [p for p in P if assign[p['event']] != f]
        te = [i for i, p in enumerate(P) if assign[p['event']] == f]
        if a.athletes != 'all':    # ninth addendum: remove the test fold's athletes from training, or as many random rounds
            seen = set().union(*[ids[P[i]['key']] for i in te])
            keep = [p for p in tr if not ids[p['key']] & seen]
            if a.athletes == 'size':
                r = np.random.default_rng(1000 + f)
                keep = [tr[i] for i in sorted(r.choice(len(tr), len(keep), replace=False))]
            print(f'fold {f}: athletes={a.athletes}, training rounds {len(tr)} -> {len(keep)}', flush=True)
            tr = keep
        # inner validation (selects the epoch without looking at the test fold): the largest training event
        tr_events = pd.Series([p['event'] for p in tr]).value_counts()
        val_ev = tr_events.index[0] if a.inner_val else None
        fit = [p for p in tr if p['event'] != val_ev]
        val = [p for p in tr if p['event'] == val_ev]
        model = build_model(cfg, device) if a.feat == 'pamfn' else build_model_dim(cfg, device, P[0]['b']['v'].shape[1])
        opt = torch.optim.Adam(model.parameters(), lr=a.lr, weight_decay=a.wd)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs, eta_min=a.lr * 0.01)
        lf = mlavl_loss.LossFun(a.alpha, 1.0, alpha_ce=a.alpha_ce)
        if a.within == 'none':
            dl = DataLoader(PairDataset(fit, a.clip_num, S, a.seed + f), batch_size=a.batch, shuffle=True, num_workers=0,
                            drop_last=True)
        else:
            dl = DataLoader(WithinDataset(fit, a.clip_num, S, Sw, a.seed + f), batch_size=a.batch // 2, num_workers=0, drop_last=True)
        val_acc = {}
        for ep in range(1, a.epochs + 1):
            model.train()
            for batch in dl:
                if a.within == 'none':
                    vb, ab, vr, ar, t = batch
                    B = vb.shape[0]
                    o = model(torch.cat([vb, vr]).to(device), torch.cat([ab, ar]).to(device))
                    d = o['output'][:B] - o['output'][B:]
                    margin_loss = torch.mean((d - t.to(device)) ** 2)
                else:
                    o, margin_loss = within_step(model, batch, a.within, device)
                loss = 10 * margin_loss + a.w_aux * aux_loss(lf, o)
                opt.zero_grad()
                loss.backward()
                opt.step()
            sched.step()
            if ep in E:
                model.eval()
                for i in te:
                    pred_e[ep][i] = (turn_score(model, P[i]['b'], a.clip_num, device)
                                     - turn_score(model, P[i]['r'], a.clip_num, device)) * S
                if val:
                    pv = np.array([turn_score(model, p['b'], a.clip_num, device) - turn_score(model, p['r'], a.clip_num, device)
                                   for p in val])
                    val_acc[ep] = (float((np.sign(pv) == np.sign([p['margin'] for p in val])).mean()) if a.within == 'none'
                                   else within_acc(val, pv))
        best = max(val_acc, key=lambda e: (val_acc[e], -e)) if val_acc else a.epochs
        chosen[f] = dict(val_event=val_ev, val_acc=val_acc, epoch=best)
        pred[te] = pred_e[best][te]
        m = np.array([P[i]['margin'] for i in te])
        print(f'fold {f}: n_test={len(te)}  val {val_ev} {val_acc}  -> epoch {best}  '
              f'rho {spearmanr(m, pred[te])[0]:.3f}  round acc {(np.sign(pred[te]) == np.sign(m)).mean():.3f}', flush=True)
    df = pd.DataFrame([dict(competition=p['key'][0], battle_id=p['key'][1], round=p['key'][2], event=p['event'],
                            source=p['source'], margin=p['margin']) for p in P]).assign(
        pred=pred, **{f'pred_e{e}': pred_e[e] for e in E})
    acc = float((np.sign(df.pred) == np.sign(df.margin)).mean())
    hand = df[df.source == 'hand']
    summary = dict(rho=float(spearmanr(df.margin, df.pred)[0]), round_acc=acc, n_rounds=len(df),
                   second_dancer_rule=float((df.margin > 0).mean()),
                   round_acc_hand=float((np.sign(hand.pred) == np.sign(hand.margin)).mean()) if len(hand) else float('nan'),
                   n_rounds_hand=len(hand), S=S, chosen=chosen,
                   acc_at_epoch={e: float((np.sign(pred_e[e]) == np.sign(df.margin)).mean()) for e in E}, args=vars(a))
    out = os.path.join('logs/wdsf', a.name)
    os.makedirs(out, exist_ok=True)
    df.to_csv(os.path.join(out, 'predictions.csv'), index=False)
    json.dump(summary, open(os.path.join(out, 'summary.json'), 'w'), indent=1, default=float)
    print('ALL:', {k: round(v, 3) if isinstance(v, float) else v for k, v in summary.items() if k not in ('args', 'chosen')})


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--name', required=True)
    p.add_argument('--target', default='total', choices=['total'] + CRIT)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--folds', type=int, default=5)
    p.add_argument('--init', default=None)
    p.add_argument('--action_list', default='ours/vocab/action-label_BREAKING_draft0.csv')
    p.add_argument('--text_feature', default='ours/vocab/BREAKING_draft0_text_feature.npy')
    p.add_argument('--n_text', type=int, default=36)
    p.add_argument('--clip_num', type=int, default=32)
    p.add_argument('--epochs', type=int, default=60)
    p.add_argument('--batch', type=int, default=16)
    p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument('--dropout', type=float, default=0.3)
    p.add_argument('--alpha', type=float, default=1.0)
    p.add_argument('--alpha_ce', type=float, default=0.1)
    p.add_argument('--w_aux', type=float, default=1.0)
    p.add_argument('--wd', type=float, default=1e-4)
    p.add_argument('--feat', default='pamfn', choices=['pamfn', 'pose', 'vq', 'vqpose', 'vq2', 'vq2_ft', 'swin_vq2_ft', 'pc2_ft'])
    p.add_argument('--eval_epochs', default='5,10,20,30,40')
    p.add_argument('--no_audio', action='store_true', help='zero audio input')
    p.add_argument('--within', default='none', choices=['none', 'only', 'mix'], help='train on differences between rounds of one battle')
    p.add_argument('--inner_val', type=int, default=1, help='select the epoch on a held-out training event')
    p.add_argument('--feat_ablate', default='none', choices=['none', 'swap', 'shuffle', 'upper', 'lower'],
                   help='final M1: RG pose-memory ablations on the code input')
    p.add_argument('--ablate', default='none', choices=['none', 'no_text_graph'], help='final M1: MLAVL text-graph ablation')
    p.add_argument('--athletes', default='all', choices=['all', 'purge', 'size'],
                   help='purge: drop training rounds with a test-fold athlete; size: drop as many random training rounds')
    main(p.parse_args())
