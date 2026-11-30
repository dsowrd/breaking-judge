"""Final deck (MLAVL reproduction + Bailando pose codes on breaking battles), same look as the midterm deck.

    python slides/final/build.py [out.pptx]
    default out: presentations/2025198001_정현도_기말발표.pptx   (needs python-pptx)

Wording follows _workspace/final/05_deck_outline.md v3 (approved 2026-11-28); every number comes from
_workspace/final/04_deck_results.md v3. Short slide titles + the outline's title sentence as the message line
(midterm layout). Grey = MLAVL paper / original authors, green = ours. Speaker notes stay empty (script is a
separate document). 2026-11-30 (정현도): WDSF clips / frames with our pose overlay added on pp. 1, 3, 4, 7 for the
in-class talk (research use; rendered by tools/battle/deck_media.py, files in assets/clips/wdsf_*).
"""
import os
import sys

_ARGS = [os.path.abspath(a) for a in sys.argv[1:]]   # before lib chdirs
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'midterm'))

from lib import prs, S, find, title, clear, textbox, panel, bullets, bar, place, drop_unused_rels  # noqa: E402 (chdir to slides/midterm)
from lib import NAVY, BLUE, RED, GRAY, LIGHT, GREEN, NS, E_FOOT, A  # noqa: E402
from lxml import etree  # noqa: E402
from pptx.dml.color import RGBColor  # noqa: E402
from pptx.enum.shapes import MSO_SHAPE  # noqa: E402
from pptx.util import Inches, Pt, Emu  # noqa: E402
from pptx.chart.data import CategoryChartData  # noqa: E402
from pptx.enum.chart import XL_CHART_TYPE, XL_LEGEND_POSITION, XL_LABEL_POSITION  # noqa: E402
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR  # noqa: E402

OUT = _ARGS[0] if _ARGS else os.path.abspath(os.path.join(HERE, '..', '..', 'presentations',
                                                          '2025198001_정현도_기말발표.pptx'))
PAPER_TXT, PAPER_FILL = '7F7F7F', 'A6B0BB'          # original paper / authors
OURS_FILL, OURS_LINE, OURS_TXT = GREEN, '2E7D32', '1B5E20'   # ours
BAIL_FILL, BAIL_LINE, BAIL_TXT = 'FFF2CC', 'BF9000', '7F6000'   # Bailando design (implemented by us)
DARK = '1A1A1A'
EXPL = '[exploratory]'


# ---- box / arr / chart / videos: copied from slides/midterm/build2.py (chart title optional)
def box(s, x, y, w, h, lines, fill=LIGHT, line=None, size=14, color=NAVY, dash=False, align='ctr', radius=0.08):
    shp = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    shp.adjustments[0] = radius
    if fill:
        shp.fill.solid(); shp.fill.fore_color.rgb = RGBColor.from_string(fill)
    else:
        shp.fill.background()
    if line:
        shp.line.color.rgb = RGBColor.from_string(line); shp.line.width = Pt(1.75)
        if dash:
            shp.line.dash_style = 4  # dash
    else:
        shp.line.fill.background()
    shp.shadow.inherit = False
    tf = shp.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    for m in ('margin_left', 'margin_right'):
        setattr(tf, m, Inches(0.08))
    tf.margin_top = tf.margin_bottom = Inches(0.04)
    for k, ln in enumerate(lines):
        if isinstance(ln, str):
            ln = (ln, {})
        text, o = ln
        p = tf.paragraphs[0] if k == 0 else tf.add_paragraph()
        p.alignment = {'ctr': PP_ALIGN.CENTER, 'l': PP_ALIGN.LEFT}[align]
        r = p.add_run(); r.text = text
        r.font.size = Pt(o.get('size', size + 2 if k == 0 else size))
        r.font.bold = o.get('b', k == 0)
        r.font.name = 'Calibri'
        r.font.color.rgb = RGBColor.from_string(o.get('c', color))
    return shp


def arr(s, x, y, w=0.4, h=0.32, d='r', color='9AA5B1'):
    shape = {'r': MSO_SHAPE.RIGHT_ARROW, 'd': MSO_SHAPE.DOWN_ARROW}[d]
    a = s.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    a.fill.solid(); a.fill.fore_color.rgb = RGBColor.from_string(color)
    a.line.fill.background(); a.shadow.inherit = False
    return a


def chart(s, x, y, w, h, cats, series, ymin, ymax, ttl, unit=0.05, fmt='0.000', legend=True, lsz=11):
    cd = CategoryChartData(); cd.categories = cats
    for name, vals, _ in series:
        cd.add_series(name, vals)
    gf = s.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(x), Inches(y), Inches(w), Inches(h), cd)
    ch = gf.chart
    ch.has_title = bool(ttl)
    if ttl:
        ch.chart_title.text_frame.text = ttl
        r = ch.chart_title.text_frame.paragraphs[0].runs[0]; r.font.size = Pt(14); r.font.bold = True
    ch.has_legend = legend
    if legend:
        ch.legend.position = XL_LEGEND_POSITION.BOTTOM; ch.legend.include_in_layout = False; ch.legend.font.size = Pt(13)
    va = ch.value_axis
    va.minimum_scale, va.maximum_scale, va.major_unit = ymin, ymax, unit
    va.has_major_gridlines = True
    va.major_gridlines.format.line.color.rgb = RGBColor.from_string('E3E7EB')
    va.tick_labels.font.size = Pt(11); va.format.line.fill.background()
    va.tick_labels.number_format = '0.00'; va.tick_labels.number_format_is_linked = False
    ch.category_axis.tick_labels.font.size = Pt(13)
    plot = ch.plots[0]
    plot.gap_width, plot.overlap = 55, -8
    plot.has_data_labels = True
    dl = plot.data_labels
    dl.number_format = fmt; dl.number_format_is_linked = False
    dl.font.size = Pt(lsz); dl.position = XL_LABEL_POSITION.OUTSIDE_END
    for ser, (_, _, col) in zip(plot.series, series):
        ser.format.fill.solid(); ser.format.fill.fore_color.rgb = RGBColor.from_string(col)
    return ch


def videos(s, specs):
    """specs: [(clip name, x, y, w, h)] -> movies that start on slide entry and loop (no click needed)"""
    from lxml import etree
    sp = []
    for name, x, y, w, h in specs:
        mv = s.shapes.add_movie(f'assets/clips/{name}.mp4', Inches(x), Inches(y), Inches(w), Inches(h),
                                poster_frame_image=f'assets/clips/{name}.jpg', mime_type='video/mp4')
        sp.append(mv.shape_id)
    t = s._element.find('{%s}timing' % NS['p'])
    if t is not None:
        s._element.remove(t)
    ids = iter(range(1, 1000))
    nid = lambda: next(ids)
    root, main, par3, par4 = nid(), nid(), nid(), nid()
    calls = ''
    for k, spid in enumerate(sp):
        a, b = nid(), nid()
        calls += (f'<p:par><p:cTn id="{a}" presetID="1" presetClass="mediacall" presetSubtype="0" fill="hold" '
                  f'nodeType="{"afterEffect" if k == 0 else "withEffect"}"><p:stCondLst><p:cond delay="0"/></p:stCondLst>'
                  f'<p:childTnLst><p:cmd type="call" cmd="playFrom(0.0)"><p:cBhvr><p:cTn id="{b}" dur="8000" fill="hold"/>'
                  f'<p:tgtEl><p:spTgt spid="{spid}"/></p:tgtEl></p:cBhvr></p:cmd></p:childTnLst></p:cTn></p:par>')
    media = ''
    for spid in sp:
        media += (f'<p:video><p:cMediaNode vol="0" mute="1"><p:cTn id="{nid()}" repeatCount="indefinite" fill="hold" display="0">'
                  f'<p:stCondLst><p:cond delay="indefinite"/></p:stCondLst></p:cTn><p:tgtEl><p:spTgt spid="{spid}"/></p:tgtEl>'
                  f'</p:cMediaNode></p:video>')
    xml = (f'<p:timing xmlns:p="{NS["p"]}"><p:tnLst><p:par><p:cTn id="{root}" dur="indefinite" restart="never" nodeType="tmRoot"><p:childTnLst>'
           f'<p:seq concurrent="1" nextAc="seek"><p:cTn id="{main}" dur="indefinite" nodeType="mainSeq"><p:childTnLst>'
           f'<p:par><p:cTn id="{par3}" fill="hold"><p:stCondLst><p:cond delay="indefinite"/><p:cond evt="onBegin" delay="0"><p:tn val="{main}"/></p:cond></p:stCondLst><p:childTnLst>'
           f'<p:par><p:cTn id="{par4}" fill="hold"><p:stCondLst><p:cond delay="0"/></p:stCondLst><p:childTnLst>{calls}</p:childTnLst></p:cTn></p:par>'
           f'</p:childTnLst></p:cTn></p:par></p:childTnLst></p:cTn>'
           f'<p:prevCondLst><p:cond evt="onPrev" delay="0"><p:tgtEl><p:sldTgt/></p:tgtEl></p:cond></p:prevCondLst>'
           f'<p:nextCondLst><p:cond evt="onNext" delay="0"><p:tgtEl><p:sldTgt/></p:tgtEl></p:cond></p:nextCondLst></p:seq>'
           f'{media}</p:childTnLst></p:cTn></p:par></p:tnLst></p:timing>')
    el = etree.fromstring(xml)
    ext = s._element.find('{%s}extLst' % NS['p'])
    if ext is not None:
        ext.addprevious(el)
    else:
        s._element.append(el)


def lead(s, text, size=18):
    """message line in the template's own style: a ❑ heading (as on the paper-review slides), not a separate banner"""
    bullets(s, 0.44, 0.92, 12.6, 0.5, [('h', text)], hsz=min(size, 17), ssz=14)


def foot(s, text, size=10, y=6.45, h=0.5):
    el = place(s, E_FOOT, 0.85, y, 10.85, h)
    r = el.find('.//a:r', NS)
    r.find('a:rPr', NS).set('sz', str(int(size * 100)))
    r.find('a:t', NS).text = text


def bar2(s, y, label, text, h=0.6, size=15, x=0.44, w=12.45):
    bar(s, y, label, text, h=h, size=size, x=x, w=w)


def _border(cell, color, w=2.25):
    tcPr = cell._tc.get_or_add_tcPr()
    for tag in ('lnL', 'lnR', 'lnT', 'lnB'):
        ln = etree.SubElement(tcPr, A + tag)
        ln.set('w', str(int(Pt(w))))
        sf = etree.SubElement(ln, A + 'solidFill')
        etree.SubElement(sf, A + 'srgbClr').set('val', color)
    # schema order: borders before the cell fill
    for f in tcPr.findall(A + 'solidFill'):
        tcPr.remove(f); tcPr.append(f)


def table(s, x, y, w, rows, widths, row_h=0.3, size=12, aligns=None, row_style=None, cell_style=None):
    """row_style: {i: dict(fill, color, bold, italic)} ; cell_style: {(i, j): dict(color, bold, border)}.
    Cell text may be a list of (text, opts) runs."""
    row_style, cell_style = row_style or {}, cell_style or {}
    nr, nc = len(rows), len(rows[0])
    gf = s.shapes.add_table(nr, nc, Inches(x), Inches(y), Inches(w), Inches(row_h * nr))
    tbl = gf.table
    tot = sum(widths)
    for j, wd in enumerate(widths):
        tbl.columns[j].width = Emu(int(Inches(w) * wd / tot))
    for i in range(nr):
        tbl.rows[i].height = Inches(row_h)
        rs = row_style.get(i, {})
        for j in range(nc):
            cs = cell_style.get((i, j), {})
            cell = tbl.cell(i, j)
            cell.margin_top = cell.margin_bottom = Emu(18288)
            cell.margin_left = cell.margin_right = Emu(54864)
            cell.vertical_anchor = 3
            tf = cell.text_frame
            tf.word_wrap = True
            tf.text = ''
            p = tf.paragraphs[0]
            p.alignment = 2 if (aligns is None or aligns[j] == 'c') else 1
            segs = rows[i][j]
            if isinstance(segs, str):
                segs = [(segs, {})]
            for text, o in segs:
                r = p.add_run(); r.text = text
                r.font.size = Pt(o.get('size', size)); r.font.name = 'Calibri'
                if i == 0:
                    r.font.bold = True; r.font.color.rgb = RGBColor.from_string('FFFFFF')
                else:
                    r.font.bold = o.get('b', cs.get('bold', rs.get('bold', False)))
                    r.font.italic = o.get('i', rs.get('italic', False))
                    r.font.color.rgb = RGBColor.from_string(o.get('c', cs.get('color', rs.get('color', DARK))))
            fill = NAVY if i == 0 else cs.get('fill', rs.get('fill', 'FFFFFF'))
            cell.fill.solid(); cell.fill.fore_color.rgb = RGBColor.from_string(fill)
            if cs.get('border'):
                _border(cell, cs['border'])
    gf._element.find('.//a:tblPr', NS).set('bandRow', '0')
    return gf


def legend_chip(s, x, y, fill, text, line=None, w=0.28, dash=False):
    c = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y + 0.04), Inches(w), Inches(0.22))
    c.fill.solid(); c.fill.fore_color.rgb = RGBColor.from_string(fill)
    if line:
        c.line.color.rgb = RGBColor.from_string(line); c.line.width = Pt(1.25)
        if dash:
            c.line.dash_style = 4
    else:
        c.line.fill.background()
    c.shadow.inherit = False
    textbox(s, x + w + 0.02, y - 0.02, 3.6, 0.32, text, size=12, color=NAVY)


# ================================================================ 1. cover
s = S[0]
find(s, 'TextBox 1').text_frame.paragraphs[0].runs[0].text = 'Final Presentation'
for r in find(s, 'TextBox 1').text_frame.paragraphs[0].runs[1:]:
    r.text = ''
sub = find(s, 'TextBox 16', 0).text_frame
sub.paragraphs[0].runs[0].text = 'Reproducing and extending MLAVL: judging breaking battles with Bailando pose codes'
for r in sub.paragraphs[0].runs[1:]:
    r.text = ''
for p in sub.paragraphs[1:]:
    p._p.getparent().remove(p._p)
dp = find(s, 'TextBox 2').text_frame.paragraphs[0]
dp.runs[0].text = '2026.  12.  01.'
for r in dp.runs[1:]:
    r.text = ''
find(s, 'TextBox 20').text_frame.paragraphs[0].runs[0].text = 'CVPR 2025'
for k, txt in ((1, 'Builds on MLAVL (Xu et al., CVPR 2025) + Bailando (Siyao et al., CVPR 2022)'),
               (2, 'MLAVL: “Language-Guided Audio-Visual Learning for Long-Term Sports Assessment” · code: '
                   'github.com/XuHuangbiao/MLAVL · Bailando: “Dance Generation with Choreographic Memory” · '
                   'clip: WDSF @breakingforgold, pose overlay ours (research use)')):
    tf = find(s, 'TextBox 16', k).text_frame
    tf.paragraphs[0].runs[0].text = txt
    for r in tf.paragraphs[0].runs[1:]:
        r.text = ''
    for p in tf.paragraphs[1:]:
        p._p.getparent().remove(p._p)
pic = find(s, 'Picture 24'); pic._element.getparent().remove(pic._element)
t = s._element.find('p:timing', NS)
if t is not None:
    s._element.remove(t)
drop_unused_rels(s)
videos(s, [('wdsf_p1_cover', 7.0, 5.32, 2.9, 1.63)])

# ================================================================ 2. reproduction
s = S[1]; clear(s); title(s, 'Reproduction')
lead(s, 'Skating PCS nearly matches the paper (−0.011), gymnastics stays 0.07 below')
chart(s, 0.44, 1.5, 7.55, 2.55, ['RG avg', 'Fis-V avg', 'Fis-V TES', 'Fis-V PCS'],
      [('MLAVL (paper)', (0.849, 0.823, 0.766, 0.863), PAPER_FILL),
       ('MLAVL (our reproduction)', (0.775, 0.788, 0.723, 0.852), BLUE)],
      0.60, 0.90, 'Spearman ρ (higher is better)', fmt='0.000', unit=0.1)
textbox(s, 0.44, 4.07, 7.55, 0.3, '3 seeds, best test ρ / best test MSE over epochs', size=12, color=GRAY)
rows = [['', 'RG avg ρ', 'RG MSE', 'Fis-V avg ρ', 'TES ρ', 'PCS ρ', 'Fis-V MSE'],
        ['MLAVL (paper)', '0.849', '4.47', '0.823', '0.766', '0.863', '13.31'],
        ['MLAVL (our reproduction)', '0.775', '5.10', '0.788', '0.723', '0.852', '14.35']]
table(s, 0.44, 4.4, 7.55, rows, [2.45, 0.95, 0.85, 1.0, 0.8, 0.8, 0.95], row_h=0.38, size=13,
      aligns=['l'] + ['c'] * 6, row_style={1: dict(color=PAPER_TXT), 2: dict(bold=True, color=NAVY)})
panel(s, 8.25, 1.5, 4.64, 4.0, LIGHT)
causes = [('Same inputs', 'same public features (PAMFN) as the authors'),
          ('Not regularisation', '96 runs (dropout, weight decay, input dropout, clip masking): none better'),
          ('Param count ≠ paper', 'released code 6.99M vs 3.82M in the paper (counting rule unknown)'),
          ('Reporting', '#runs and selection rule not stated; our best run Ribbon 0.842 (paper 0.866)')]
bullets(s, 8.3, 1.52, 4.55, 3.95, [('h', 'What we know about the gap')] +
        [('s', [(h_ + ': ', {'b': True}), (a_, {})]) for h_, a_ in causes], hsz=17, ssz=14, space=700)
bar2(s, 5.72, 'Comparison', 'Baseline from here on: our reproduction (RG 0.775 · Fis-V 0.788)')
foot(s, 'Fisher-z means: RG 0.776, Fis-V 0.797 · RG: 4 apparatus, 200/50 videos each · Fis-V: 400/100 · '
        'paper: Xu et al., CVPR 2025')

# ================================================================ 3. task on breaking
s = S[2]; clear(s); title(s, 'Task on Breaking')
lead(s, 'Breaking has no absolute score: judges compare two dancers, so we define a round-comparison task', size=17)
# left: one round -> judges' sliders -> margin
textbox(s, 0.44, 1.5, 1.9, 0.26, [('RED turn', {'c': 'C0504D', 'b': True}), (' · dances first', {})], size=11, color=NAVY)
textbox(s, 2.45, 1.5, 1.9, 0.26, [('BLUE turn', {'c': '2F6EBA', 'b': True}), (' · dances second', {})], size=11, color=NAVY)
textbox(s, 0.44, 2.86, 3.91, 0.3, [('This round: ', {'b': True}), ('7/7 judges → BLUE · Technique +4.2 · ours: BLUE ✓', {})],
        size=10, color=NAVY)
panel(s, 0.44, 3.18, 3.91, 2.38, LIGHT)
bullets(s, 0.47, 3.17, 3.85, 0.35, [('h', 'A panel of 5–9 judges, per criterion')], hsz=12.5)
crit = ['Technique', 'Vocabulary', 'Originality', 'Execution', 'Musicality']
knobs = [0.66, 0.42, 0.55, 0.62, 0.35]
for k, (c_, kn) in enumerate(zip(crit, knobs)):
    yy = 3.54 + k * 0.36
    textbox(s, 0.5, yy - 0.04, 1.3, 0.3, c_, size=11.5, color=NAVY)
    textbox(s, 1.45, yy - 0.04, 0.78, 0.3, [('RED', {'c': 'C0504D', 'b': True})], size=9.5, align='r')
    ln = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(2.2), Inches(yy + 0.1), Inches(1.5), Inches(0.04))
    ln.fill.solid(); ln.fill.fore_color.rgb = RGBColor.from_string('9AA5B1'); ln.line.fill.background(); ln.shadow.inherit = False
    kb = s.shapes.add_shape(MSO_SHAPE.OVAL, Inches(2.2 + 1.5 * kn - 0.07), Inches(yy + 0.05), Inches(0.14), Inches(0.14))
    kb.fill.solid(); kb.fill.fore_color.rgb = RGBColor.from_string(NAVY); kb.line.fill.background(); kb.shadow.inherit = False
    textbox(s, 3.72, yy - 0.04, 0.6, 0.3, [('BLUE', {'c': '2F6EBA', 'b': True})], size=9.5)
textbox(s, 0.5, 5.25, 3.8, 0.3, [('margin', {'b': True}), (" = judges' mean, + = BLUE", {})], size=12.5, color=NAVY, align='ctr')
videos(s, [('wdsf_p3_red', 0.44, 1.78, 1.9, 1.07), ('wdsf_p3_blue', 2.45, 1.78, 1.9, 1.07)])
# right: paper vs ours
rows = [['', 'MLAVL (paper)', 'Breaking (ours)'],
        ['Unit', 'one performance', 'one round = RED turn + BLUE turn'],
        ['Label', 'absolute judge score', 'relative margin per criterion'],
        ['Output', 'score s', 'd = s(BLUE) − s(RED), shared weights'],
        ['Metric', 'Spearman ρ, MSE', 'round accuracy: sign(d) = sign(margin)'],
        ['Reference', '—', 'rule “BLUE (second dancer) wins”: 0.523 (Technique)']]
cs = {}
for i in range(1, 6):
    cs[(i, 1)] = dict(color=PAPER_TXT)
    cs[(i, 2)] = dict(color=NAVY)
    cs[(i, 0)] = dict(bold=True, color=NAVY)
table(s, 4.65, 1.62, 8.24, rows, [1.15, 2.3, 4.1], row_h=0.57, size=13.5, aligns=['l', 'l', 'l'], cell_style=cs)
bar2(s, 5.72, 'Why switch', 'Paper formulation (one turn → its score): 0.510–0.535 round accuracy, below the rule (0.544, total, 751 rounds)',
     size=14)
foot(s, 'WDSF official results (5-criteria system, 2023–) + @breakingforgold videos: 270 battles, 652 rounds · '
        'RED dances first in 48/48 hand-labelled rounds · 5 event-grouped folds, 95% CI by battle bootstrap · '
        'clips: Brisbane 2026 quarter-final, M17 vs Hiro10, round 2 (research use)')

# ================================================================ 4. method
s = S[3]; clear(s); title(s, 'Method')
lead(s, 'MLAVL architecture unchanged, its appearance input replaced by Bailando-style pose codes')
steps = [('WDSF battle video', '', 'w'),
         ('Turn detector (ours)', 'IoU 0.83 on unseen battles', 'o'),
         ('YOLO11x-pose fine-tuned on BRACE (ours)', 'power moves, BRACE test PCK@0.1: 0.23 → 0.46', 'o'),
         ('Upper / lower body VQ-VAE (Bailando)', '512 codes each, 1 code = 0.4 s; replaces Video Swin', 'b'),
         ('MLAVL', 'S²CE · MAG² (36 breaking move prompts (ours)) · AVCF (+ AST audio) · DPG', 'p'),
         ('d = s(BLUE) − s(RED)', 'pairwise output (ours)', 'o')]
ws = [1.2, 1.7, 2.3, 2.05, 2.35, 1.6]
gap = 0.25
x = 0.44
for k, ((h_, l_, kind), w_) in enumerate(zip(steps, ws)):
    if kind == 'p':
        lines = [h_, ('original authors (Xu et al.)', {'size': 12, 'b': False, 'c': 'F2F2F2'}),
                 (l_, {'size': 12, 'b': False, 'c': 'FFFFFF'}), ('RED and BLUE turns, shared weights', {'size': 12, 'b': True, 'c': 'FFFFFF'})]
        box(s, x, 1.65, w_, 2.0, lines, fill=NAVY, color='FFFFFF', size=15)
    elif kind == 'b':
        lines = [(h_, {'size': 13}), ('', {'size': 4})] + [(l_, {'size': 13, 'b': False, 'c': BLUE})]
        box(s, x, 1.65, w_, 2.0, lines, fill=LIGHT, color=NAVY, size=13)
    elif kind == 'o':
        lines = [(h_, {'size': 13}), ('', {'size': 4})] + ([(l_, {'size': 13, 'b': False, 'c': BLUE})] if l_ else [])
        box(s, x, 1.65, w_, 2.0, lines, fill=LIGHT, color=NAVY, size=13)
    else:
        box(s, x, 1.65, w_, 2.0, [h_.split(' ', 1)[0], (h_.split(' ', 1)[1], {'size': 13, 'b': True})],
            fill='FFFFFF', line='9AA5B1', size=11)
    if k < len(steps) - 1:
        arr(s, x + w_ + 0.02, 2.5, w=gap - 0.04, h=0.3)
    x += w_ + gap
# pose comparison clip (replaces the pairwise mini diagram; the pipeline already shows the shared-weight pair)
textbox(s, 0.44, 3.8, 6.1, 0.3, [('Same power move: ', {'b': True}),
        ('off-the-shelf (left) vs BRACE fine-tuned (right) · WDSF example, not measured', {})], size=10, color=NAVY)
videos(s, [('wdsf_p4_compare', 0.44, 4.12, 5.87, 1.65)])
# who did what (replaces the colour legend)
panel(s, 6.6, 3.8, 6.29, 1.97, LIGHT)
bullets(s, 6.65, 3.82, 6.2, 1.93, [
    ('h', 'Who did what'),
    ('s', [('MLAVL', {'b': True}), (' (S²CE · MAG² · AVCF · DPG): Xu et al., CVPR 2025, unchanged', {})]),
    ('s', [('Upper / lower codebook', {'b': True}), (': Bailando design (Siyao et al., CVPR 2022)', {})]),
    ('s', [('Ours', {'b': True}), (': turn detector, YOLO fine-tune, 36 move prompts, pairwise output', {})]),
], hsz=16, ssz=14, space=450)
bar2(s, 5.86, 'Why pose',
     'With Video Swin input, MLAVL (~7M params, ~480–570 training rounds per fold) likely over-fits (last-epoch runs) '
     '[exploratory]; inner-validation runs: 37–41% on rounds of unseen dancers (n 51) → likely relied on who the dancer is '
     '[exploratory]', h=0.6, size=11.5)
foot(s, 'Loss: 10·MSE on the margin + MLAVL triplet / CE terms · BRACE: Moltisanti et al., ECCV 2022 (S-Lab License 1.0) · '
        'PCK: closest detection to the ground truth; not measured on WDSF', y=6.5)

# ================================================================ 5. main results + benchmark
s = S[4]; clear(s); title(s, 'Main Results & Benchmark')
lead(s, 'With pose codes, MLAVL is level with linear baselines and above the rule; dancer strength is higher still', size=16.5)
bullets(s, 0.4, 1.45, 5.7, 0.35, [('h', 'MLAVL + pose codes, Technique, 3-seed ensemble, pre-registered')], hsz=12.5)
chart(s, 0.44, 1.75, 5.6, 1.95, ['Cross-validation', '2022 holdout', 'Chengdu 2026 youth'],
      [('MLAVL + pose codes (ours)', (0.586, 0.667, 0.679), BLUE),
       ('Rule: BLUE wins', (0.523, 0.523, 0.462), PAPER_FILL)],
      0.40, 0.75, '', unit=0.1, fmt='0.000', lsz=11)
rows = [['Pre-registered test', 'Acc. [95% CI]', 'Rule', 'p', 'Rounds'],
        ['Cross-validation', '0.586 [0.543, 0.627]', '0.523', '.025', '637'],
        ['2022 holdout', '0.667 [0.579, 0.750]', '0.523', '.029', '111'],
        ['Chengdu 2026 youth holdout', '0.679 [0.605, 0.756]', '0.462', '.002', '78']]
table(s, 0.44, 3.75, 5.6, rows, [2.1, 1.65, 0.6, 0.55, 0.7], row_h=0.3, size=11, aligns=['l', 'c', 'c', 'c', 'c'],
      cell_style={(i, 1): dict(color=NAVY, bold=True) for i in (1, 2, 3)})
textbox(s, 0.44, 5.0, 5.6, 0.5, 'Execution: 0.565 vs rule 0.493, p = .007 · Vocabulary, Originality, Musicality: not above the rule',
        size=10.5, color=GRAY)
rows = [['Technique', 'Round acc.', 'Within battle'],
        ['Rule: BLUE wins', '0.523', '0.500'],
        ['Linear, audio (AST)', '0.569', '0.583'],
        ['Linear, pose codes', '0.573', '0.558'],
        ['Linear, Video Swin', '0.591', '0.549'],
        ['Linear, Swin + AST', '0.595', '0.595'],
        ['MLAVL, Swin + audio (paper input)', '0.542', '0.516'],
        ['MLAVL + pose codes + audio (ours)', '0.586', '0.562'],
        ['Dancer strength (other events, outside video)', '0.661 (n = 416)', '–'],
        ['Judges, half vs half (agreement, not a ceiling)', '0.796', '0.562']]
rst = {6: dict(color=PAPER_TXT), 7: dict(fill=OURS_FILL, color=OURS_TXT, bold=True),
       8: dict(fill='E9E9E9', color='404040', italic=True), 9: dict(fill='E9E9E9', color='404040', italic=True)}
table(s, 6.3, 1.5, 6.59, rows, [4.1, 1.45, 1.1], row_h=0.405, size=12.5, aligns=['l', 'c', 'c'], row_style=rst)
bar2(s, 5.72, 'Finding', 'Simple linear baselines are strong → any model for this task should be reported next to them, '
                         'audio-only and dancer strength', size=14)
foot(s, 'p: one-sided vs rule, battle bootstrap · CIs: 5000 (main rows) / 2000 (benchmark rows) battle bootstrap · '
        'the test was fixed after seeing seed 0; seeds 1–2 only: 0.571, p = .069 · holdout rounds mostly have dancers seen in '
        'training (2022: 109/111; Chengdu: 4 rounds with no seen dancer) · pose-code minus Swin MLAVL: +0.044 [−0.011, +0.098], '
        'p = .12, not pre-registered, n 640 vs 637 · linear rows: single fit · within battle = two rounds of the same two '
        'dancers (identity cannot help)', size=9, y=6.36, h=0.62)

# ================================================================ 6. ablation
s = S[5]; clear(s); title(s, 'Ablation')
lead(s, "MLAVL's music and text graph show no measurable effect on these metrics; on breaking the gain cannot be decomposed", size=16.5)
B = dict(b=True)
rows = [['Question', 'Setting', 'RG ρ', 'Fis-V ρ', 'Breaking Technique acc.'],
        ['Baseline: pose codes (ours)', '—', '0.798 (added to Swin)', '(no gain: 0.787, added to Swin)', '0.586 (replaces Swin)'],
        ['Own motion needed?', 'codes of another video / battle', [('0.772 (−0.026, ', {}), ('p .005', B), (')', {})], '–',
         [('0.559 (−0.027, p .168) ', {}), ('pre-registered, fails', B)]],
        ['Timing?', 'shuffle clip order', '0.787 (−0.012, p .026)', '–', '0.581 (−0.005, p .79)'],
        ['Upper body only', 'lower half → mean code (RG: zeroed)', '0.788 (−0.010, p .026)', '–', '0.548 (−0.038, p .041) [exploratory]'],
        ['Lower body only', 'upper half → mean code (RG: zeroed)', '0.796 (−0.003, p .52)', '–', '0.578 (−0.008, p .67)'],
        ['Codebook needed?', 'continuous pose stats', '0.801 (+0.003, p .71)', '–', 'not run'],
        ['Baseline: reproduction', '—', '0.775', '0.788', '(pose model above)'],
        ['MLAVL music?', 'remove audio', '0.777 (+0.002, p .65)', '0.759 (−0.029, p .068)', '0.575 (−0.011, p .59)'],
        ['MLAVL text graph?', 'remove text→clip edges', '0.779 (+0.004, p .48)', '0.779 (−0.009, p .26)', '0.560 (−0.025, p .070)']]
rst = {1: dict(fill=OURS_FILL, color=OURS_TXT, bold=True), 7: dict(fill='E9E9E9', color='404040', bold=True),
       8: dict(color='404040'), 9: dict(color='404040')}
cst = {(2, 4): dict(border=RED, color=RED), (1, 3): dict(bold=False, color=OURS_TXT)}
for i in (8, 9):
    cst[(i, 0)] = dict(color=PAPER_TXT, bold=True)
table(s, 0.44, 1.5, 9.0, rows, [1.75, 1.85, 1.65, 1.5, 2.45], row_h=0.41, size=11.5, aligns=['l', 'l', 'c', 'c', 'c'],
      row_style=rst, cell_style=cst)
textbox(s, 0.44, 5.65, 9.0, 0.42, [(EXPL + ' ', {'b': True}),
                                    ('Fis-V without music: TES drops in all 3 seeds (0.723 → 0.669), PCS unchanged · '
                                     'breaking Execution within-battle order drops without audio (−0.066)', {})],
        size=10.5, color=GRAY)
panel(s, 9.6, 1.5, 3.29, 4.6, LIGHT)
bullets(s, 9.65, 1.52, 3.2, 4.5, [
    ('h', 'What we learned'),
    ('s', "MLAVL's music and text graph: no measurable effect on RG, Fis-V or breaking Technique accuracy (in our reproduction)"),
    ('s', "RG: swapping in another video's codes removes the gain (p .005, passes Bonferroni; not pre-registered)"),
    ('s', 'Breaking: above the rule, but seed spread (0.554–0.584) is as large as the effects → 3 seeds cannot tell what drives it'),
], hsz=17, ssz=14, space=600)
foot(s, 'RG: paired t over 12 runs (4 apparatus × 3 seeds), Δ from unrounded means, Bonferroni .007 · RG 0.798 = Keypoint '
        'R-CNN pose; YOLO re-run (pre-registered): 0.799, +0.024 vs reproduction, p = .012 · Fis-V: paired t over 6 pairs, '
        'Bonferroni .025 · Breaking: 3-seed ensembles, 637 rounds, paired battle bootstrap; swap one-sided (primary), others '
        'two-sided, Bonferroni .01, none pass · breaking "remove audio" from an earlier addendum whose main test failed · '
        'bold p = passes Bonferroni · red box = pre-registered primary test that failed', size=9, y=6.2, h=0.62)

# ================================================================ 7. limits & next
s = S[6]; clear(s); title(s, 'Limits & Next')
lead(s, 'Technique is learnable from pose, the artistic criteria are not yet; next: opponent-aware scoring and a benchmark', size=16.5)
panel(s, 0.44, 1.5, 7.6, 3.95, LIGHT)
bullets(s, 0.5, 1.52, 7.5, 3.9, [
    ('h', 'Limits'),
    ('s', 'Simple baselines are strong: linear Swin (0.591) and Swin + AST (0.595) are as high as our MLAVL (0.586), no significant difference'),
    ('s', 'Dancer strength (0.661, n 416, outside the video) is higher than every video model; vs ours on the same 415 rounds +0.089 [exploratory]'),
    ('s', 'Data: training on 25–55% of rounds drops 0.586 → 0.542 [exploratory]; this channel adds at most ~10% more'),
    ('s', 'Pose on power moves: 11/20 frames seriously wrong (toprock 0/11) [exploratory, one expert]; fine-tuning helps on BRACE but is untested on WDSF'),
    ('s', 'Swin + pose codes together fail on breaking (0.540, p = .31), though they helped RG (+0.024)'),
], hsz=17, ssz=14, space=380)
pf = s.shapes.add_picture('assets/clips/wdsf_p7_fail.jpg', Inches(8.25), Inches(1.5), Inches(4.64), Inches(1.305))
textbox(s, 8.25, 2.82, 4.64, 0.45, "Power-move frame graded 'structure' wrong (H. Jung): off-the-shelf (left) vs fine-tuned (right), one example",
        size=10, color=GRAY)
panel(s, 8.25, 3.3, 4.64, 2.15, OURS_FILL)
bullets(s, 8.3, 3.32, 4.55, 2.1, [
    ('h', 'Next'),
    ('s', 'Opponent conditioning (Duolando-style cross-attention): judges compare, so should the model'),
    ('s', 'Bradley–Terry ranking of dancers (no anchor across battles)'),
    ('s', 'Benchmark: rule, strength, judges, audio-only, linear next to every model (course feedback, paraphrased)'),
], hsz=16, ssz=13, space=300)
bar2(s, 5.55, 'Conclusion',
     'Technique (0.586) and Execution (0.565) beat the rule; Vocabulary, Originality and Musicality do not, and judges agree on '
     'Originality only 0.50 within a battle. Skating and RG declare their program in advance; breaking is improvised and judged '
     'against the opponent, which we think makes it harder [interpretation, not tested]', h=0.8, size=13)
foot(s, '415 rounds: 0.663 vs 0.574, rule 0.549 · unseen-dancer rounds: pose 0.600 vs Swin 0.451, n = 50 · Duolando: Siyao et al., '
        'ICLR 2024 · power-move severity: H. Jung, 63 frames, levels defined after grading · Thank you', y=6.42, size=9)

# speaker notes stay empty (the script is a separate document)
for sl in prs.slides:
    if sl.has_notes_slide:
        sl.notes_slide.notes_text_frame.text = ''

prs.save(OUT)
print('saved', OUT)
