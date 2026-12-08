"""Zero-shot video-language-model judge for WDSF breaking rounds (ours, experiments/PLAN_ext_1208.md).

A round = the red athlete's turn, then the blue athlete's turn (red always starts, `ours/wdsf/wdsf_turns.csv`). The model
sees the two turns as two short clips, "Dancer A" and "Dancer B", and is asked which was better on one WDSF criterion.
No training, no examples, no names: the prompt is fixed in the plan and was not tuned on any scored round.

Answer = the logit of the token "A" minus the logit of "B" at the first answer position (no sampling). Every question is
asked twice, with blue as A and with blue as B, and the two blue-minus-red logit differences are averaged, so a
preference for a letter or for the clip shown first cancels. `pred` > 0 = blue better, the sign convention of
`margin` (judges' mean slider towards blue) in every predictions.csv of this repository.

Clips: each turn without its first and last TRIM seconds (the cut is where the broadcast shows the scoreboard), re-encoded
once to 448x256 at N frames over the turn (`/data/mlavl/cache/vlm_clips/<set>/`), decoded with PyAV and given to the model
as a frame list with the clip's true frame rate (the helper library's own video reader does not work with this torchvision).

    CUDA_VISIBLE_DEVICES=0 $VLM_PY -I tools/battle/vlm_judge.py run --set wdsf --name q3vl8b --shard 0 --nshards 3
    $VLM_PY -I tools/battle/vlm_judge.py collect --set wdsf --name q3vl8b      # logs/vlm/<name>_<set>_<criterion>/predictions.csv
"""
import argparse
import glob
import os
import re
import subprocess

import numpy as np
import pandas as pd

FFMPEG = os.environ.get('FFMPEG', '/home/irl/anaconda3/bin/ffmpeg')
# set -> (score/turn folder, video folder, slider system)
SETS = {'wdsf': ('/data/mlavl/datasets/wdsf', '/data/mlavl/videos/wdsf', '5crit'),
        'wdsf22': ('/data/mlavl/datasets/wdsf', '/data/mlavl/videos/wdsf', '6crit'),      # 2022 events, total only
        'y26': ('/data/mlavl/datasets/wdsf_y26', '/data/mlavl/videos/wdsf_y26', '5crit'),
        'h3': ('/data/mlavl/datasets/wdsf_h3', '/data/mlavl/videos/wdsf_h3', '5crit')}
CLIPS = '/data/mlavl/cache/vlm_clips'
OUT = 'logs/vlm'
KEY = ['competition', 'battle_id', 'round']
TRIM = 2.0
SYSTEM = 'You are an experienced judge of 1 vs 1 breaking (breakdance) battles who scores with the WDSF judging system.'
CRITERIA = {
    'Technique': 'Technique: athleticism, body control, dynamics, form and spatial control. How difficult the movement is '
                 'and how well the body is controlled while doing it.',
    'Vocabulary': 'Vocabulary: variety and range of movement. How many different kinds of moves the dancer shows '
                  '(toprock, footwork, freezes, power moves, transitions) without repeating.',
    'Originality': 'Originality: creativity and personal style. New or unexpected movement, own character, not copied '
                   'standard sets.',
    'Execution': 'Execution: cleanness and consistency. Moves are completed without slips, crashes or stumbles, with '
                 'clear shapes and endings.',
    'Musicality': 'Musicality: how well the movement fits the rhythm, accents and texture of the music. The clips have no '
                  'sound, so judge it from the rhythm and phrasing of the movement.',
    'total': 'Overall: all five WDSF criteria together (technique, vocabulary, originality, execution, musicality).'}
QUESTION = ('Two dancers each dance one turn in the same round of a 1 vs 1 breaking battle, to the same music.\n'
            'Turn of dancer A:', '\nTurn of dancer B:',
            '\nJudge only what the dancers do in these clips. Criterion to judge: {crit}\n'
            'Which dancer was better on this criterion in this round? Answer with one letter, A or B.')


def rounds(name, target):
    """One row per round with both turns: clip times, judges' mean margin towards blue."""
    D, V, system = SETS[name]
    js = pd.read_csv(f'{D}/wdsf_judge_scores.csv')
    js = js[js.system == system]
    if target != 'total':
        js = js[js.has_criteria]
    if target not in js.columns:
        return pd.DataFrame()
    rnd = js.groupby(KEY)[target].mean().rename('margin').reset_index()
    t = pd.read_csv(f'{D}/wdsf_turns.csv')
    b, r = (t[t.athlete == a].drop_duplicates(KEY).set_index(KEY) for a in ('blue', 'red'))
    idx = b.index.intersection(r.index)
    d = pd.DataFrame({'video_id': b.loc[idx].video_id, 'b0': b.loc[idx].start_s, 'b1': b.loc[idx].end_s,
                      'r0': r.loc[idx].start_s, 'r1': r.loc[idx].end_s,
                      'source': np.where((b.loc[idx].source == 'hand') & (r.loc[idx].source == 'hand'), 'hand', 'auto')},
                     index=idx).reset_index().merge(rnd, on=KEY)
    d = d[(d.margin != 0) & d.margin.notna()]
    d['event'] = d.competition.map(lambda c: re.sub(r'-(Adult|Youth)-Breaking.*', '', c))
    return d.sort_values(KEY).reset_index(drop=True)


def clip(name, video_id, start, end, n):
    """Turn [start + TRIM, end - TRIM] as an n-frame 448x256 mp4 (cached). Returns the path, or None if too short."""
    s, e = start + TRIM, end - TRIM
    if e - s < 4:
        return None
    out = f'{CLIPS}/{name}/{video_id}_{start:.1f}_{end:.1f}_n{n}.mp4'
    if not (os.path.exists(out) and os.path.getsize(out) > 0):
        os.makedirs(os.path.dirname(out), exist_ok=True)
        src = f'{SETS[name][1]}/{video_id}.mp4'
        cmd = [FFMPEG, '-v', 'error', '-y', '-ss', f'{s:.3f}', '-t', f'{e - s:.3f}', '-i', src, '-an',
               '-vf', f'fps={n / (e - s):.6f},scale=448:256', '-frames:v', str(n), '-c:v', 'libx264', '-crf', '18',
               '-pix_fmt', 'yuv420p', out + '.tmp.mp4']
        if subprocess.run(cmd).returncode != 0 or not os.path.exists(out + '.tmp.mp4'):
            return None
        os.replace(out + '.tmp.mp4', out)
    return out


def frames(path):
    """All frames of a cached clip as PIL images, and its frame rate (frames per second of the turn)."""
    import av
    with av.open(path) as c:
        st = c.streams.video[0]
        return [f.to_image() for f in c.decode(st)], float(st.average_rate)


class Judge:
    def __init__(self, model_id, n):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor
        self.torch, self.n = torch, n
        self.proc = AutoProcessor.from_pretrained(model_id)
        self.model = AutoModelForImageTextToText.from_pretrained(model_id, torch_dtype=torch.bfloat16, device_map='auto').eval()
        tok = self.proc.tokenizer
        ids = [tok.encode(x, add_special_tokens=False) for x in ('A', 'B')]
        assert all(len(i) == 1 for i in ids), ids
        self.ia, self.ib = ids[0][0], ids[1][0]

    def ask(self, clip_a, clip_b, crit):
        """Logit('A') - logit('B') for the first answer token."""
        from qwen_vl_utils import process_vision_info
        vid = lambda p: dict(zip(('video', 'sample_fps'), frames(p)), type='video', resized_height=256, resized_width=448)
        msg = [{'role': 'system', 'content': [{'type': 'text', 'text': SYSTEM}]},
               {'role': 'user', 'content': [{'type': 'text', 'text': QUESTION[0]}, vid(clip_a),
                                            {'type': 'text', 'text': QUESTION[1]}, vid(clip_b),
                                            {'type': 'text', 'text': QUESTION[2].format(crit=CRITERIA[crit])}]}]
        text = self.proc.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)
        images, videos, kw = process_vision_info(msg, image_patch_size=self.patch(), return_video_kwargs=True,
                                                 return_video_metadata=True)
        if videos is not None and isinstance(videos[0], tuple):      # (frames, metadata)
            videos, meta = [v[0] for v in videos], [v[1] for v in videos]
            kw = dict(kw, video_metadata=meta)
        inp = self.proc(text=[text], images=images, videos=videos, do_resize=False, return_tensors='pt', **kw).to(self.model.device)
        with self.torch.no_grad():
            o = self.model(**inp, output_hidden_states=True)
            # the bf16 logits come in steps of 0.25 (ties); redo the last projection for the two letters in float32
            h = o.hidden_states[-1][0, -1].float()
            w = self.model.get_output_embeddings().weight
            d = float(h @ (w[self.ia].float() - w[self.ib].float()).to(h.device))
            d16 = float(o.logits[0, -1, self.ia].float() - o.logits[0, -1, self.ib].float())
        assert abs(d - d16) < 0.5, (d, d16)       # same quantity, finer precision
        return d, int(inp['input_ids'].shape[1])

    def patch(self):
        return getattr(getattr(self.proc, 'image_processor', None), 'patch_size', 14)


def run(a):
    targets = a.targets or list(CRITERIA)
    tabs = {t: rounds(a.set, t) for t in targets}
    tabs = {t: d for t, d in tabs.items() if len(d)}
    allr = pd.concat(tabs.values()).drop_duplicates(KEY).sort_values(KEY).reset_index(drop=True)
    if a.limit:
        allr = allr.sample(min(a.limit, len(allr)), random_state=0).sort_values(KEY).reset_index(drop=True)
    allr = allr.iloc[a.shard::a.nshards]
    out = f'{OUT}/{a.name}_{a.set}/raw_{a.shard}of{a.nshards}.csv'
    os.makedirs(os.path.dirname(out), exist_ok=True)
    done, new = set(), not (os.path.exists(out) and os.path.getsize(out) > 0)
    if not new:
        done = set(map(tuple, pd.read_csv(out)[KEY + ['criterion']].astype(str).values))
    print(f'{a.set}: {len(allr)} rounds in shard {a.shard}/{a.nshards}, criteria {list(tabs)}, {len(done)} answers done', flush=True)
    J = Judge(a.model, a.frames)
    has = {t: set(map(tuple, d[KEY].astype(str).values)) for t, d in tabs.items()}
    f = open(out, 'a')
    if new:
        f.write(','.join(KEY + ['criterion', 'blueA', 'blueB', 'n_tokens']) + '\n')
    for i, r in enumerate(allr.itertuples()):
        k = (r.competition, r.battle_id, str(r.round))
        todo = [t for t in tabs if k in has[t] and k + (t,) not in done]
        if not todo:
            continue
        cb, cr = clip(a.set, r.video_id, r.b0, r.b1, a.frames), clip(a.set, r.video_id, r.r0, r.r1, a.frames)
        if cb is None or cr is None:
            print('skip (short turn or decode error)', r.video_id, r.round, flush=True)
            continue
        for t in todo:
            la, n1 = J.ask(cb, cr, t)        # blue shown as A: A - B = blue - red
            lb, _ = J.ask(cr, cb, t)         # blue shown as B: A - B = red - blue
            f.write(f'{r.competition},{r.battle_id},{r.round},{t},{la:.5f},{lb:.5f},{n1}\n')
        f.flush()
        if i % 20 == 0:
            print(f'{i}/{len(allr)} {r.video_id} round {r.round} tokens {n1}', flush=True)
    print('done', flush=True)


def collect(a):
    raw = pd.concat([pd.read_csv(p) for p in glob.glob(f'{OUT}/{a.name}_{a.set}/raw_*.csv')]).drop_duplicates(KEY + ['criterion'])
    raw['pred'] = (raw.blueA - raw.blueB) / 2          # blue minus red, letter / position preference cancelled
    raw['letter'] = (raw.blueA + raw.blueB) / 2        # > 0: prefers the letter A (the clip shown first)
    for t, g in raw.groupby('criterion'):
        d = rounds(a.set, t).merge(g[KEY + ['pred', 'blueA', 'blueB']], on=KEY)
        os.makedirs(f'{OUT}/{a.name}_{a.set}_{t}', exist_ok=True)
        d[KEY + ['event', 'source', 'margin', 'pred', 'blueA', 'blueB']].to_csv(f'{OUT}/{a.name}_{a.set}_{t}/predictions.csv', index=False)
        print(f'{t:12s} rounds {len(d):4d}  answers "A" in {(g.blueA > 0).mean():.3f} / {(g.blueB > 0).mean():.3f} of the two orders, '
              f'both orders agree on a dancer in {((g.blueA > 0) != (g.blueB > 0)).mean():.3f}')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('mode', choices=['run', 'collect'])
    p.add_argument('--set', default='wdsf', choices=list(SETS))
    p.add_argument('--name', default='q3vl8b')
    p.add_argument('--model', default='Qwen/Qwen3-VL-8B-Instruct')
    p.add_argument('--frames', type=int, default=32, help='frames per turn')
    p.add_argument('--targets', nargs='*')
    p.add_argument('--shard', type=int, default=0)
    p.add_argument('--nshards', type=int, default=1)
    p.add_argument('--limit', type=int, default=0, help='mechanics pilot: this many rounds only')
    a = p.parse_args()
    os.chdir(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    run(a) if a.mode == 'run' else collect(a)
