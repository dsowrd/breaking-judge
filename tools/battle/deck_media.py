"""Media for the final deck: WDSF frames / short clips with a YOLO pose overlay (research use, in-class slides only).

    sheet  VID T0 T1 --step 2            contact sheet of frames (to pick segments)
    clip   VID T0 T1 --w base [ft]       mp4 (H.264, no audio, 640 px per panel); two weights -> side by side
    still  VID T  --w base [ft]          jpg, one panel per weight

The dancer is the detection that overlaps most with the box the pipeline selected (pose_seq2 for base, pose_seq2_ft for
ft, 10 Hz grid); without a stored box, the largest conf * area detection near the previous centre.
"""
import argparse
import os
import subprocess

import cv2
import numpy as np

W = {'base': '/data/mlavl/cache/ultralytics/yolo11x-pose.pt',
     'ft': '/data/mlavl/ckpt_live/yolo_brace/ft1/weights/best.pt'}
LABEL = {'base': 'YOLO11x-pose (off the shelf)', 'ft': 'fine-tuned on BRACE (ours)'}
VDIR = '/data/mlavl/videos/wdsf'
EDGES = [(5, 7), (7, 9), (6, 8), (8, 10), (5, 6), (5, 11), (6, 12), (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
         (0, 5), (0, 6)]
LEFT = {5, 7, 9, 11, 13, 15}


def vpath(vid):
    for e in ('mp4', 'webm', 'mkv'):
        p = f'{VDIR}/{vid}.{e}'
        if os.path.exists(p):
            return p
    raise FileNotFoundError(vid)


def frames(vid, t0, t1, fps_out):
    cap = cv2.VideoCapture(vpath(vid))
    fps = cap.get(cv2.CAP_PROP_FPS)
    t = t0
    while t <= t1:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(t * fps)))
        ok, im = cap.read()
        if not ok:
            break
        yield t, im
        t += 1.0 / fps_out


SEL = {'base': '/data/mlavl/features/WDSF/pose_seq2', 'ft': '/data/mlavl/features/WDSF/pose_seq2_ft'}


def stored_box(vid, w, t):
    p = f'{SEL[w]}/{vid}.npz'
    if not os.path.exists(p):
        return None
    d = np.load(p)
    i = int(np.clip(round(t * float(d['hz']) - 0.5), 0, len(d['ok']) - 1))
    return d['box'][i] if d['ok'][i] else None


def iou(b, g):
    x1, y1 = np.maximum(b[:, 0], g[0]), np.maximum(b[:, 1], g[1])
    x2, y2 = np.minimum(b[:, 2], g[2]), np.minimum(b[:, 3], g[3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    return inter / ((b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]) + (g[2] - g[0]) * (g[3] - g[1]) - inter)


def pick(res, prev, g=None):
    if res.keypoints is None or len(res.boxes) == 0:
        return None, prev
    b = res.boxes.xyxy.cpu().numpy()
    c = res.boxes.conf.cpu().numpy()
    area = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    s = c * area
    if g is not None:
        if iou(b, g).max() <= 0.2:
            return None, prev      # the dancer was not detected: draw nothing rather than someone else
        s = iou(b, g)
    elif prev is not None:
        ctr = np.stack([(b[:, 0] + b[:, 2]) / 2, (b[:, 1] + b[:, 3]) / 2], 1)
        d = np.linalg.norm(ctr - prev, axis=1) / np.sqrt(area.max())
        s = s / (1 + 2 * d)
    i = int(np.argmax(s))
    kp = res.keypoints.data[i].cpu().numpy()
    return kp, np.array([(b[i, 0] + b[i, 2]) / 2, (b[i, 1] + b[i, 3]) / 2])


def draw(im, kp, label=None):
    im = im.copy()
    th = max(2, im.shape[0] // 160)
    if kp is not None:
        for a, b in EDGES:
            if kp[a, 2] > 0.2 and kp[b, 2] > 0.2:
                col = (255, 160, 40) if a in LEFT and b in LEFT else (40, 200, 255) if (a not in LEFT and b not in LEFT and a > 4) else (80, 255, 80)
                cv2.line(im, tuple(map(int, kp[a, :2])), tuple(map(int, kp[b, :2])), col, th, cv2.LINE_AA)
        for j in range(5, 17):
            if kp[j, 2] > 0.2:
                cv2.circle(im, tuple(map(int, kp[j, :2])), th + 1, (255, 255, 255), -1, cv2.LINE_AA)
    if kp is None and label:
        s = im.shape[0] / 720
        cv2.putText(im, 'dancer not detected', (int(12 * s), int(80 * s)), cv2.FONT_HERSHEY_SIMPLEX, 0.85 * s, (60, 60, 255), max(1, int(2 * s)), cv2.LINE_AA)
    if label:
        s = im.shape[0] / 720
        cv2.rectangle(im, (0, 0), (int(560 * s), int(44 * s)), (30, 30, 30), -1)
        cv2.putText(im, label, (int(12 * s), int(31 * s)), cv2.FONT_HERSHEY_SIMPLEX, 0.85 * s, (255, 255, 255), max(1, int(2 * s)), cv2.LINE_AA)
    return im


def resize(im, w=640):
    return cv2.resize(im, (w, int(im.shape[0] * w / im.shape[1])), interpolation=cv2.INTER_AREA)


def main(a):
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    if a.mode == 'sheet':
        ims = [cv2.putText(resize(im, 320), f'{t:.1f}', (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
               for t, im in frames(a.vid, a.t0, a.t1, 1 / a.step)]
        rows = [np.hstack(ims[i:i + 6] + [np.zeros_like(ims[0])] * (6 - len(ims[i:i + 6]))) for i in range(0, len(ims), 6)]
        cv2.imwrite(a.out, np.vstack(rows))
        return
    from ultralytics import YOLO
    models = [YOLO(W[w]) for w in a.w]
    lab = (lambda w: LABEL[w]) if len(a.w) > 1 else (lambda w: a.label)
    if a.mode == 'still':
        (t, im), = list(frames(a.vid, a.t0, a.t0, 1))
        pan = [resize(draw(im, pick(m(im, verbose=False, conf=0.1)[0], None, stored_box(a.vid, w, t))[0], lab(w)), a.width) for m, w in zip(models, a.w)]
        cv2.imwrite(a.out, np.hstack(pan), [cv2.IMWRITE_JPEG_QUALITY, 90])
        return
    # clip: the dancer is the track (fine-tuned model, ByteTrack) that moves most within the clip; every model then uses the
    # detection overlapping that track's box. (The stored pipeline choice can be the standing opponent.)
    ims = list(frames(a.vid, a.t0, a.t1, a.fps))
    tracker = YOLO(W['ft'])   # the fine-tuned model keeps the dancer's track through power moves
    tracks = {}
    for n, (t, im) in enumerate(ims):
        r = tracker.track(im, persist=True, verbose=False, conf=0.1)[0]
        if r.boxes.id is None:
            continue
        for tid, b, kp in zip(r.boxes.id.int().tolist(), r.boxes.xyxy.cpu().numpy(), r.keypoints.data.cpu().numpy()):
            tracks.setdefault(tid, {})[n] = (b, kp)
    def motion(tr):
        ks = sorted(tr)
        if len(ks) < len(ims) // 3:
            return -1
        h = np.median([tr[k][0][3] - tr[k][0][1] for k in ks])
        if h < 0.15 * ims[0][1].shape[0]:          # audience / far-away people
            return -1
        v = [np.abs(tr[j][1][5:, :2] - tr[i][1][5:, :2]).mean() for i, j in zip(ks, ks[1:])]   # pixels
        return float(np.mean(v)) * len(ks)
    dancer = tracks[max(tracks, key=lambda k: motion(tracks[k]))] if tracks else {}
    tmp = a.out + '.frames'
    os.makedirs(tmp, exist_ok=True)
    gprev = None
    for n, (t, im) in enumerate(ims):
        g = dancer[n][0] if n in dancer else gprev
        gprev = g
        pan = []
        for m, w in zip(models, a.w):
            kp = pick(m(im, verbose=False, conf=0.1)[0], None, g)[0] if g is not None else None
            pan.append(resize(draw(im, kp, lab(w)), a.width))
        cv2.imwrite(f'{tmp}/{n:05d}.jpg', np.hstack(pan), [cv2.IMWRITE_JPEG_QUALITY, 92])
    subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-framerate', str(a.fps), '-i', f'{tmp}/%05d.jpg', '-c:v', 'libx264',
                    '-pix_fmt', 'yuv420p', '-crf', '23', '-vf', 'scale=trunc(iw/2)*2:trunc(ih/2)*2', '-movflags', '+faststart', a.out],
                   check=True)
    subprocess.run(['rm', '-rf', tmp])
    cv2.imwrite(a.out.rsplit('.', 1)[0] + '_poster.jpg', np.hstack(pan))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('mode', choices=['sheet', 'clip', 'still'])
    p.add_argument('vid')
    p.add_argument('t0', type=float)
    p.add_argument('t1', type=float, nargs='?', default=None)
    p.add_argument('--w', nargs='+', default=['ft'])
    p.add_argument('--label', default=None)
    p.add_argument('--step', type=float, default=2)
    p.add_argument('--fps', type=float, default=15)
    p.add_argument('--width', type=int, default=640)
    p.add_argument('--out', required=True)
    main(p.parse_args())
