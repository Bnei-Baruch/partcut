"""Video master: the picture of a better recording of the same event, on the timeline of the multi-track original.

User 2026-12-05 (Kharkov congress 2012-08): the mltrus_o_ originals carry every language but a reduced picture
(black borders, ~654x520 inside 720x576); the rus_o_ recordings of the same lessons/workshops have the full
picture but only Russian. "make also mlt_s video from rus files" / "hq files do with the same rus video".

The master has the mltrus original's length and its audio tracks unchanged (stream copy); its picture is taken
from the rus_o files wherever they hold the moment (aligned by the Russian audio, then frame-exact by motion),
elsewhere from the mltrus picture itself, cropped to its active area and scaled to the rus_o framing. The master
is then used like the original: mpg_ori.sh converts it (mlt_s), and original.find_original() returns it for the
HQ video (mlt_o).
"""
import json
import logging
import os
import subprocess

import numpy as np

from . import audio, config

log = logging.getLogger("partcut.vmaster")

DIR = os.path.join(config.CACHE, "video_master")
FPS = 25
STEP = 10.0          # offset map step (s)
NEEDLE = 8.0


def master_path(orig):
    return os.path.join(DIR, os.path.basename(orig))


def _active_area(path, t):
    out = subprocess.run(["ffmpeg", "-nostdin", "-ss", "%.1f" % t, "-t", "20", "-i", path, "-vf", "cropdetect=24:2:0",
                          "-f", "null", "-"], capture_output=True, text=True).stderr
    crops = [l.split("crop=")[1].split()[0] for l in out.splitlines() if "crop=" in l]
    best = max(set(crops), key=crops.count)
    w, h, x, y = (int(v) for v in best.split(":"))
    return w, h, x, y


def _offset_at(m, t, r, guess, span):
    """time in r of m's moment t (Russian = first track of both), or None"""
    hit, pk, meth = audio.locate(m, t, r, max(0.0, t + guess - span / 2), NEEDLE, span + NEEDLE, "0:a:0", "0:a:0")
    # the two recordings of one microphone differ in level/processing: their waveforms barely correlate,
    # the loudness envelope does (rus_o vs mltrus_o n1: env 0.95, wave < 0.5)
    if hit is None or pk < (0.8 if meth == "wave" else 0.7):
        return None
    return round(hit - t, 3)


def offset_map(m, r):
    """[(t, offset)] every STEP s of m where r holds the moment (r_time = t + offset): coarse on the cached
    loudness envelopes of both first tracks, the offset of each run refined on the waveform afterwards."""
    from . import sources
    em, er = sources.envelope_of(m), sources.envelope_of(r)
    sr = sources.ENV_SR
    n = int(NEEDLE * sr)
    pts = []
    t = 2.0
    while (t + NEEDLE) * sr < len(em):
        ne = em[int(t * sr):int(t * sr) + n]
        if ne.std() > 1e-3:
            sc = sources._score(er, ne)
            k = int(np.argmax(sc))
            if sc[k] >= 0.9:
                pts.append((t, round(k / sr - t, 3)))
        t += STEP
    return pts


def _runs(pts, tol=0.1):
    """map points -> [(t_first, t_last, offset)]: one run per stretch of equal offset; points that did not
    match in between (silence, weak sound) do not split a run, only a different offset does"""
    runs = []
    for t, o in pts:
        if runs and abs(runs[-1][2] - o) <= tol:
            runs[-1] = (runs[-1][0], t, runs[-1][2])
        else:
            runs.append((t, t, o))
    return [x for x in runs if x[1] - x[0] >= 2 * STEP]       # at least 3 points


def _edge(m, r, o, inside, outside):
    """last time between inside and outside (m time) where r still holds m at offset o (bisection to 0.5 s)"""
    while abs(outside - inside) > 0.5:
        mid = (inside + outside) / 2
        x = _offset_at(m, mid, r, o, 1.0) if 0 <= mid + o else None
        if x is not None and abs(x - o) <= 0.08:
            inside = mid
        else:
            outside = mid
    return inside


def _sig(path, t, n):
    raw = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-ss", "%.3f" % t, "-i", path, "-frames:v", str(n),
                          "-map", "0:v:0", "-vf", "scale=64:36,format=gray", "-f", "rawvideo", "-"],
                         capture_output=True, check=True).stdout
    f = np.frombuffer(raw, np.uint8).reshape(-1, 36, 64).astype(np.float32)
    return np.abs(np.diff(f, axis=0)).mean(axis=(1, 2))


def _frame_lag(m, r, t, o):
    """frames to add to round((t+o)*25) so that r's frame shows m's frame t (motion signatures, +-6 frames)"""
    a = _sig(m, t, 300)
    b = _sig(r, t + o - 6 / FPS, 312)
    best = (0, -1.0)
    for k in range(0, 13):
        x, y = a, b[k:k + len(a)]
        n = min(len(x), len(y))
        x, y = x[:n] - x[:n].mean(), y[:n] - y[:n].mean()
        c = float(np.dot(x, y) / (np.linalg.norm(x) * np.linalg.norm(y) + 1e-9))
        if c > best[1]:
            best = (k - 6, c)
    return best


def plan(m, rus_files):
    """segments of m (frames) -> [(a, b, src_index or None, src_start_frame)], src None = m itself.
    A recording runs on continuously at one offset: a run reaches to where r has the moment (its start/end)
    or to the next run; at a change of offset the edge is found on the waveform (bisection to 0.5 s)."""
    dm = audio.duration(m)
    nfr = int(round(dm * FPS))
    segs = []
    for i, r in enumerate(rus_files):
        dr = audio.duration(r)
        runs = []
        for t0, t1, o in _runs(offset_map(m, r)):
            o = _offset_at(m, (t0 + t1) / 2, r, o, 1.0) or o
            runs.append([t0, t1, o])
        for k, (t0, t1, o) in enumerate(runs):
            lo = max(0.0, -o)                       # r has nothing before its start / after its end
            hi = min(dm, dr - o)
            a = lo if k == 0 else _edge(m, r, o, t0, max(lo, runs[k - 1][1] + NEEDLE))
            b = hi if k == len(runs) - 1 else _edge(m, r, o, t1, min(hi - NEEDLE, runs[k + 1][0])) + NEEDLE
            a, b = max(a, lo), min(b, hi)
            # the picture's lag at five points of the run: a still moment has no motion to compare
            tries = [_frame_lag(m, r, t0 + (t1 - t0) * q, o) for q in (0.1, 0.3, 0.5, 0.7, 0.9)
                     if t1 - t0 > 30]
            good = [x for x in tries if x[1] >= 0.6] or [max(tries or [_frame_lag(m, r, (t0 + t1) / 2, o)],
                                                            key=lambda x: x[1])]
            lags = [x[0] for x in good]
            lag = max(set(lags), key=lags.count)
            c = max(x[1] for x in good if x[0] == lag)
            if lags.count(lag) < min(2, len(tries) or 1) or c < 0.6:
                # (another camera cut in r: no lag repeats - 2012-08-16 n0 after 34 min)
                log.warning("%s: %s offset %+.3f - picture does not follow (corr %.2f), not used",
                            os.path.basename(m), os.path.basename(r), o, c)
                continue
            fa, fb = int(np.ceil(a * FPS)), int(np.floor(b * FPS))
            rs = int(round(fa / FPS * FPS + o * FPS)) + lag
            if rs < 0:
                fa, rs = fa - rs, 0
            segs.append([fa, fb, i, rs])
            log.info("%s: %s covers %.2f-%.2f s (offset %+.3f, frame lag %+d, corr %.2f)", os.path.basename(m),
                     os.path.basename(r), fa / FPS, fb / FPS, o, lag, c)
    segs.sort()
    out, pos = [], 0
    for fa, fb, i, rs in segs:
        if fb <= pos:
            continue
        if fa < pos:
            rs += pos - fa
            fa = pos
        if fa > pos:
            out.append((pos, fa, None, pos))
        out.append((fa, fb, i, rs))
        pos = fb
    if pos < nfr:
        out.append((pos, nfr, None, pos))
    return out, nfr


def build(m, rus_files):
    """write the master for original m -> path (or None if no rus_o picture is usable)"""
    segs, nfr = plan(m, rus_files)
    if not any(s[2] is not None for s in segs):
        return None
    w, h, x, y = _active_area(m, min(1200.0, audio.duration(m) / 2))
    rw, rh, rx, ry = _active_area(rus_files[0], 600.0)
    # interlaced scaling needs whole fields of even height: 574 (2 x 287) hangs swscale (2012-08-17 sadna-3)
    rw, rh = rw // 2 * 2, rh // 4 * 4
    rx, ry = min(rx, 720 - rw) // 2 * 2, min(ry, 576 - rh) // 2 * 2
    fill = "crop=%d:%d:%d:%d,scale=%d:%d:interl=1:flags=lanczos,pad=720:576:%d:%d,setsar=16/15" % (
        w, h, x, y, rw, rh, rx, ry)
    os.makedirs(DIR, exist_ok=True)
    out = master_path(m)
    cmd = ["nice", "-n", "10", "ffmpeg", "-nostdin", "-v", "error", "-y", "-i", m]
    for r in rus_files:
        cmd += ["-i", r]
    fc, labels = [], []
    for k, (a, b, i, rs) in enumerate(segs):
        if i is None:
            fc.append("[0:v:0]trim=start_frame=%d:end_frame=%d,setpts=PTS-STARTPTS,%s[s%d]" % (a, b, fill, k))
        else:
            fc.append("[%d:v:0]trim=start_frame=%d:end_frame=%d,setpts=PTS-STARTPTS,setsar=16/15[s%d]"
                      % (i + 1, rs, rs + (b - a), k))
        labels.append("[s%d]" % k)
    fc.append("%sconcat=n=%d:v=1:a=0,setfield=tff,setdar=4/3[v]" % ("".join(labels), len(segs)))
    cmd += ["-filter_complex", ";".join(fc), "-map", "[v]", "-map", "0:a", "-c:a", "copy",
            "-c:v", "mpeg2video", "-q:v", "2", "-maxrate", "25M", "-bufsize", "9M", "-g", "12",
            "-flags", "+ilme+ildct", "-top", "1", "-frames:v", str(nfr), "-f", "vob", out + ".part"]
    subprocess.run(cmd, check=True)
    os.replace(out + ".part", out)
    meta = {"original": m, "rus": rus_files, "segments": segs, "frames": nfr}
    json.dump(meta, open(out + ".json", "w"), indent=1)
    log.info("video master %s: %s", out, [(a / FPS, b / FPS, None if i is None else os.path.basename(rus_files[i]))
                                          for a, b, i, _ in segs])
    return out
