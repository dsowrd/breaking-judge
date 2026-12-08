"""Third holdout (H3): WDSF Asian Championship Hong Kong 2026 and World Championships Paris 2026, Adult (ours, 2026-12-08).

Both events took place (21-22 Nov, 4-6 Dec 2026) after every model, feature, codebook, turn detector and test in this
repository was fixed, so they are the cleanest test set we have. Scores: a separate scrape
(`wdsf_scrape.py --out /data/mlavl/datasets/wdsf_1208 --from 2026-10 --to 2026-12`, then `wdsf_parse.py`). Videos: the
channel list refreshed the same day (`yt_1208/breakingforgold_videos.tsv`). Nothing in the main WDSF folders is written.
A video matches when its title names the event and the two names around "vs" equal the two athletes exactly (either
order); the same pair met at both events (Monkey Z vs Quake), so the event keyword is required.

    $MLAVL_PY -I tools/battle/wdsf_h3_prep.py     # writes {OUT}/wdsf_battle_videos.csv, video_ids.txt, links the score table
"""
import os
import re
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from wdsf_match_videos import name_tokens, norm  # noqa: E402

SRC = '/data/mlavl/datasets/wdsf_1208'
YT = '/data/mlavl/datasets/wdsf/yt_1208/breakingforgold_videos.tsv'
OUT = '/data/mlavl/datasets/wdsf_h3'
EVENTS = {'Asian-Championship-Hong-Kong-China-Adult': 'asianchampionshipadult2026',
          'World-Championships-Paris-Adult': 'worldchampionship1vs1adult2026'}


def main():
    os.makedirs(OUT, exist_ok=True)
    js = pd.read_csv(f'{SRC}/wdsf_judge_scores.csv')
    months = pd.read_csv(f'{SRC}/competitions.tsv', sep='\t').drop_duplicates('competition')
    js = js.merge(months[['competition', 'month']], on='competition', how='left')
    b = js.groupby(['competition', 'battle_id']).agg(
        stage=('stage', 'first'), blue=('blue', 'first'), red=('red', 'first'), month=('month', 'first'),
        system=('system', 'first'), has_criteria=('has_criteria', 'max'), n_rounds=('round', 'nunique')).reset_index()
    y = pd.read_csv(YT, sep='\t', header=None, names=['id', 'dur', 'title'], quoting=3)
    y = y[y.title.fillna('').str.contains(r'\bvs\.?\b', case=False, regex=True)]
    rows = []
    for prefix, key in EVENTS.items():
        pairs = {}
        for r in y[y.title.map(norm).str.contains(key, regex=False)].itertuples():
            head = [p for p in re.split(r'[|►]', r.title) if re.search(r'\bvs\.?\b', p, flags=re.I)][0]
            parts = re.split(r'\bvs\.?\b', head, flags=re.I)
            if len(parts) == 2:
                pairs.setdefault(frozenset((norm(parts[0]), norm(parts[1]))), []).append(r)
        for x in b[b.competition.str.startswith(prefix)].itertuples():
            c = pairs.get(frozenset((name_tokens(x.blue), name_tokens(x.red))), [])
            if len(c) == 1:
                rows.append(dict(competition=x.competition, battle_id=x.battle_id, stage=x.stage, blue=x.blue, red=x.red,
                                 month=x.month, system=x.system, has_criteria=x.has_criteria, n_rounds=x.n_rounds,
                                 n_candidates=1, video_id=c[0].id, video_title=c[0].title, duration=c[0].dur))
    out = pd.DataFrame(rows)
    assert out.video_id.is_unique
    out.to_csv(f'{OUT}/wdsf_battle_videos.csv', index=False)
    open(f'{OUT}/video_ids.txt', 'w').write('\n'.join(out.video_id) + '\n')
    for f in ['wdsf_judge_scores.csv', 'competitions.tsv']:
        if not os.path.exists(f'{OUT}/{f}'):
            os.symlink(f'{SRC}/{f}', f'{OUT}/{f}')
    nb = b[b.competition.str.startswith(tuple(EVENTS))]
    print(f'{len(out)} of {len(nb)} battles matched, {out.n_rounds.sum()} rounds, {out.video_id.nunique()} videos, '
          f'duration {out.duration.min()}-{out.duration.max()} s')
    print(out.groupby(['competition', 'stage']).size().to_string())
    print(out[['stage', 'blue', 'red', 'n_rounds', 'duration', 'video_title']].to_string())


if __name__ == '__main__':
    main()
