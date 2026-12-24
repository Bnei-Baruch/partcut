"""Add translation tracks that exist on the MDB part unit but not in the full lesson.

The unit's translation files are cut with the same in-point as its Hebrew file. We measure the
exact offset by correlating a translation that exists in BOTH places (e.g. MDB eng.mp3 vs the
cut's eng track); the missing languages are then muxed in with that offset.
"""
import json
import logging
import os
import subprocess

import numpy as np
import requests

from . import audio, config, cut, mdb

log = logging.getLogger("partcut.langs")

# archive filename prefixes that differ from the track codes used by mp4.sh/mpg.sh
NORMALIZE = {"trk": "tur", "chn": "chi"}
MAX_DUR_DIFF = 3.0


def file_lang(name):
    pre = name.split("_", 1)[0].lower()
    return NORMALIZE.get(pre, pre)


def cut_langs(path):
    return {s["index"]: (s.get("tags") or {}).get("language")
            for s in audio.probe(path)["streams"] if s["codec_type"] == "audio"}


def unit_translations(part):
    """{lang: best media file} for translation files (_t_) of the unit; mp3 preferred."""
    best = {}
    for f in part["files"]:
        n = f["name"].lower()
        if "_t_" not in n or not n.endswith((".mp3", ".mp4", ".m4a")):
            continue
        lang = file_lang(n)
        rank = (0 if n.endswith(".mp3") else 1, -(f.get("size") or 0))
        if lang not in best or rank < best[lang][0]:
            best[lang] = (rank, f)
    return {k: v[1] for k, v in best.items()}


def fetch(f):
    """CDN by uid; if the CDN doesn't have it (404), the file's own URL from MDB."""
    os.makedirs(os.path.join(config.CACHE, "langs"), exist_ok=True)
    ext = os.path.splitext(f["name"])[1].lower()
    dest = os.path.join(config.CACHE, "langs", f["uid"] + ext)
    try:
        return mdb.download(f["uid"], dest)
    except requests.HTTPError:
        url = (f.get("properties") or {}).get("url")
        if not url:
            raise
        r = requests.get(url, stream=True, timeout=120)
        r.raise_for_status()
        with open(dest + ".part", "wb") as fh:
            for chunk in r.iter_content(1 << 20):
                fh.write(chunk)
        os.replace(dest + ".part", dest)
        return dest


def _video_offset(ours, theirs, t_ours, t_theirs, L=60.0, W=40.0):
    """Where theirs(t_theirs) lands in ours, by picture motion (+-W s). -> (offset, corr)"""
    from . import original
    a = original.motion_signature(theirs, t_theirs, L)
    b = original.motion_signature(ours, max(0.0, t_ours - W), L + 2 * W)
    a = (a - a.mean()) / (a.std() + 1e-9)
    best = (-1.0, 0)
    for k in range(0, len(b) - len(a)):
        y = b[k:k + len(a)]
        c = float(np.dot(a, (y - y.mean()) / (y.std() + 1e-9)) / len(a))
        if c > best[0]:
            best = (c, k)
    return round(max(0.0, t_ours - W) + best[1] / 25.0 - t_theirs, 3), round(best[0], 3)


def align_by_video(row, part, lang):
    """Translation whose mp3 doesn't fit the part: align the language's video file (mp4/wmv/flv) by picture
    at start and end; both offsets must agree. -> (path_with_audio, offset, file, why) or (None, None, None, why)"""
    vids = [f for f in part["files"] if file_lang(f["name"]) == lang and "_t_" in f["name"].lower()
            and f["name"].lower().endswith((".mp4", ".wmv", ".flv"))]
    vids.sort(key=lambda f: [".mp4", ".wmv", ".flv"].index(os.path.splitext(f["name"].lower())[1]))
    why = []
    for f in vids:
        try:
            path = fetch(f)
        except requests.HTTPError as e:
            why.append("%s not downloadable (%s)" % (f["name"], e.response.status_code))
            continue
        d = audio.duration(path)
        # 0. local: expected near offset 0 (same cut points, slightly different length)
        if d > row["cut_duration"] * 0.5:
            o1, c1 = _video_offset(row["staging"], path, 30.0, 30.0)
            te = min(row["cut_duration"], d + o1) - 120
            o2, c2 = _video_offset(row["staging"], path, te, te - o1, W=10.0)
            if min(c1, c2) >= 0.4 and abs(o1 - o2) <= 0.5:
                return path, round((o1 + o2) / 2, 3), f, "aligned by picture %s: %+.2f/%+.2f s (%.2f/%.2f)" % (
                    f["name"], o1, o2, c1, c2)
        # 1. where does our first minute sit anywhere in their file (whole-file search by picture)
        from . import original
        ours = original.motion_signature(row["staging"], 30.0, 60.0)
        theirs = original.motion_signature(path, 0.0, d)
        if len(theirs) < len(ours):
            why.append("%s too short" % f["name"])
            continue
        lag, c1 = audio.xcorr(ours.astype(np.float32), theirs.astype(np.float32))
        o1, c1 = round(30.0 - lag / 25.0, 3), round(c1, 3)          # our time = their time + o1
        # 2. the same offset must hold near the end of the overlap (their file may cover only part of ours)
        ov0, ov1 = max(0.0, o1), min(row["cut_duration"], d + o1)
        cover = (ov1 - ov0) / row["cut_duration"]
        if cover < 0.10 and ov0 > max(300.0, 0.1 * row["cut_duration"]):
            why.append("%s covers only %d%% of the part, not from the start" % (f["name"], round(100 * cover)))
            continue
        t2 = ov1 - 120
        if t2 - 60 <= 30:
            why.append("%s overlap too short to confirm (offset %+.2f)" % (f["name"], o1))
            continue
        o2, c2 = _video_offset(row["staging"], path, t2, t2 - o1, W=10.0)
        if min(c1, c2) >= 0.4 and abs(o1 - o2) <= 0.5:
            note = "" if cover >= 0.99 else ", covers %d%% of the part (%s-%s)" % (
                round(100 * cover), "%d:%02d" % (ov0 // 60, ov0 % 60), "%d:%02d" % (ov1 // 60, ov1 % 60))
            return path, round((o1 + o2) / 2, 3), f, "aligned by picture %s: %+.2f/%+.2f s (%.2f/%.2f)%s" % (
                f["name"], o1, o2, c1, c2, note)
        why.append("%s picture offsets %+.2f/%+.2f (%.2f/%.2f) disagree" % (f["name"], o1, o2, c1, c2))
    return None, None, None, "; ".join(why) or "no video file for %s" % lang


MAP_WIN, MAP_STEP, MAP_CORR, MAP_TOL, MAP_NEED = 60.0, 30.0, 0.45, 0.2, 3


def _signature(path, key):
    """whole-file picture motion signature (25 fps), cached by key + size + mtime"""
    d = os.path.join(config.CACHE, "sig")
    os.makedirs(d, exist_ok=True)
    st = os.stat(path)
    f = os.path.join(d, "%s_%d_%d.npy" % (key, st.st_size, int(st.st_mtime)))
    if os.path.exists(f):
        return np.load(f)
    from . import original
    s = original.motion_signature(path, 0.0, audio.duration(path) + 1.0)
    np.save(f + ".tmp.npy", s)
    os.replace(f + ".tmp.npy", f)
    return s


def _zs(x):
    return (x - x.mean()) / (x.std() + 1e-9)


def _window_offsets(O, T, fps=25):
    """each 60 s window of T (every 30 s) searched in all of O by picture -> [(t_their, offset, corr)]"""
    L = int(MAP_WIN * fps)
    if len(O) < L or len(T) < L:
        return []
    oz = _zs(O)
    n = 1 << int(np.ceil(np.log2(len(oz) + L)))
    FO = np.fft.rfft(oz, n)
    cs = np.concatenate([[0.0], np.cumsum(oz)])
    cs2 = np.concatenate([[0.0], np.cumsum(oz * oz)])
    out = []
    for i0 in range(0, len(T) - L + 1, int(MAP_STEP * fps)):
        a = T[i0:i0 + L]
        if a.std() < 1e-3:
            continue
        a = _zs(a)
        c = np.fft.irfft(FO * np.conj(np.fft.rfft(a, n)), n)[:len(oz) - L + 1]
        m = (cs[L:L + len(c)] - cs[:len(c)]) / L
        v = (cs2[L:L + len(c)] - cs2[:len(c)]) / L - m * m
        c = c / (L * np.sqrt(np.maximum(v, 0.01)))
        k = int(np.argmax(c))
        out.append((i0 / fps, (k - i0) / fps, float(c[k])))
    return out


def picture_map(O, T, fps=25):
    """Piecewise offset of a translation video T on our cut O (2026-12-12, Berlin n6: the heb file has ~6 s cut
    out in the middle, the spa file starts 135 s into the lesson). Offsets confirmed by >= 3 windows; runs of
    one offset; the switch between two runs found frame by frame. -> ([(their_start, their_end, offset)], note)
    or (None, why). Pieces cover the whole of T."""
    wins = [w for w in _window_offsets(O, T, fps) if w[2] >= MAP_CORR]
    offs = [w[1] for w in wins]
    centers, left = [], list(offs)
    while left:
        o = max(left, key=lambda x: sum(abs(y - x) <= MAP_TOL for y in left))
        near = [y for y in left if abs(y - o) <= MAP_TOL]
        if len(near) < MAP_NEED:
            break
        centers.append(float(np.median(near)))
        left = [y for y in left if abs(y - o) > MAP_TOL]
    if not centers:
        return None, "picture: no offset confirmed by %d windows (%d windows >= %.2f)" % (MAP_NEED, len(wins), MAP_CORR)
    lab = []
    for t, o, c in wins:
        k = min(range(len(centers)), key=lambda j: abs(centers[j] - o))
        if abs(centers[k] - o) <= MAP_TOL:
            lab.append((t, k))
    # runs of one label; single stray windows dropped, neighbours of the same label merged
    while True:
        runs = []
        for t, k in lab:
            if runs and runs[-1][2] == k:
                runs[-1][1] = t
                runs[-1][3] += 1
            else:
                runs.append([t, t, k, 1])
        short = [r for r in runs if r[3] < 2]
        if not short or len(runs) == 1:
            break
        drop = {(r[0], r[2]) for r in short}
        lab = [(t, k) for t, k in lab if (t, k) not in drop]
    n_all = max(1, int((len(T) / fps - MAP_WIN) // MAP_STEP) + 1)
    n_used = sum(r[3] for r in runs)
    if n_used < 4 or n_used < 0.4 * n_all:
        return None, "picture: only %d of %d windows fit" % (n_used, n_all)
    zT, zO = _zs(T), _zs(O)

    def prod(i, o):
        j = i + int(round(o * fps))
        return float(zT[i] * zO[j]) if 0 <= j < len(zO) else 0.0
    cuts = []
    for a, b in zip(runs, runs[1:]):
        oa, ob = centers[a[2]], centers[b[2]]
        i0, i1 = int(a[1] * fps), min(len(T), int((b[0] + MAP_WIN) * fps))
        d = np.array([prod(i, oa) - prod(i, ob) for i in range(i0, i1)])
        c = np.concatenate([[0.0], np.cumsum(d)])
        score = c - (d.sum() - c)          # frames before the switch fit oa, from it on fit ob
        cuts.append((i0 + int(np.argmax(score))) / fps)
    ends = [0.0] + cuts + [len(T) / fps]
    pieces = [(ends[k], ends[k + 1], round(centers[r[2]], 3)) for k, r in enumerate(runs)]
    note = "picture map %s (%d/%d windows)" % (
        ", ".join("%s-%s %+.2f" % (_mmss(a), _mmss(b), o) for a, b, o in pieces), n_used, n_all)
    return pieces, note


def _mmss(t):
    return "%d:%02d" % (t // 60, t % 60)


def render_track(row, src, pieces, fill, out):
    """Write a translation on our cut's timeline (0..cut_duration, mono 48 kHz flac): pieces
    [(src_start, src_end, ours_start)]; where the file has nothing the cut's own track `fill` = (path, stream
    index) is stitched in (silence if None); where it has more (overlap) the spare is dropped.
    -> (out, [(ours_start, ours_end) filled])"""
    total = row["cut_duration"]
    cur, segs, gaps = 0.0, [], []
    for s0, s1, o0 in sorted(pieces, key=lambda p: p[2]):
        if o0 < cur:                                    # file has extra: drop it
            s0, o0 = s0 + (cur - o0), cur
        if s0 < 0:                                      # piece starts before the source does
            s0, o0 = 0.0, o0 - s0
        s1 = min(s1, s0 + (total - o0))
        if s1 - s0 < 0.04:
            continue
        if o0 - cur >= 0.02:
            segs.append(("fill", cur, o0))
            gaps.append((cur, o0))
        segs.append(("src", s0, s1))
        cur = o0 + (s1 - s0)
    if total - cur >= 0.02:
        segs.append(("fill", cur, total))
        gaps.append((cur, total))
    fmt = "aresample=48000,aformat=sample_fmts=fltp:sample_rates=48000:channel_layouts=mono"
    n_src = sum(1 for s in segs if s[0] == "src")
    n_fill = sum(1 for s in segs if s[0] == "fill")
    parts, lines, ks, kf = [], [], 0, 0
    if n_src:
        lines.append("[0:a:0]%s,asplit=%d%s" % (fmt, n_src, "".join("[s%d]" % i for i in range(n_src))))
    if n_fill and fill:
        lines.append("[1:%d]%s,asplit=%d%s" % (fill[1], fmt, n_fill, "".join("[f%d]" % i for i in range(n_fill))))
    for i, (kind, a, b) in enumerate(segs):
        if kind == "src":
            lines.append("[s%d]atrim=start=%.4f:end=%.4f,asetpts=PTS-STARTPTS[p%d]" % (ks, a, b, i))
            ks += 1
        elif fill:
            lines.append("[f%d]atrim=start=%.4f:end=%.4f,asetpts=PTS-STARTPTS,apad=whole_dur=%.4f[p%d]"
                         % (kf, a, b, b - a, i))
            kf += 1
        else:
            lines.append("anullsrc=r=48000:cl=mono,atrim=duration=%.4f[p%d]" % (b - a, i))
        parts.append("[p%d]" % i)
    lines.append("%sconcat=n=%d:v=0:a=1[out]" % ("".join(parts), len(parts)))
    cmd = ["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", src]
    if fill:
        cmd += ["-i", fill[0]]
    cmd += ["-filter_complex", ";".join(lines), "-map", "[out]", "-ac", "1", "-ar", "48000", "-c:a", "flac",
            "-t", "%.3f" % total, out + ".tmp.flac"]
    subprocess.run(cmd, check=True)
    os.replace(out + ".tmp.flac", out)
    return out, gaps


def _gaps_note(gaps, fill):
    if not gaps:
        return ""
    return "; not in the file, %s used: %s" % ("the recording's own track" if fill else "silence",
                                               ", ".join("%s-%s" % (_mmss(a), _mmss(b)) for a, b in gaps))


def map_by_video(row, part, lang, mp3, mp3f):
    """The language's video file(s) mapped piecewise by picture; audio from the mp3 when it is the same edit
    (checked per piece), else from the video. -> (src_path, [(src_start, src_end, ours_start)], file, how)
    or (None, None, None, why)"""
    vids = [f for f in part["files"] if file_lang(f["name"]) == lang and "_t_" in f["name"].lower()
            and f["name"].lower().endswith((".mp4", ".wmv", ".flv"))]
    vids.sort(key=lambda f: [".mp4", ".wmv", ".flv"].index(os.path.splitext(f["name"].lower())[1]))
    why, seen, O = [], set(), None
    for f in vids:
        if f["uid"] in seen:
            continue
        seen.add(f["uid"])
        try:
            path = fetch(f)
        except requests.HTTPError as e:
            why.append("%s not downloadable (%s)" % (f["name"], e.response.status_code))
            continue
        if O is None:
            O = _signature(row["staging"], row["part_uid"])
        pieces, note = picture_map(O, _signature(path, f["uid"]))
        if pieces is None:
            why.append("%s %s" % (f["name"], note))
            continue
        how = "%s %s" % (f["name"], note)
        if mp3:
            dm = audio.duration(mp3)
            deltas = []
            for a, b, o in pieces:
                if b - a < 90:
                    deltas.append(None)
                    continue
                t0 = max(30.0, min(dm - 40, (a + b) / 2))
                hit, pk, method = audio.locate(mp3, t0, path, t0 - 30, 20, 80, None, "0:a:0")
                deltas.append(round(hit - t0, 3) if hit is not None and method == "wave" and pk >= 0.8 else "x")
            if "x" not in deltas and any(d is not None for d in deltas):
                for k in range(len(deltas)):        # short pieces take a neighbour's delta
                    if deltas[k] is None:
                        deltas[k] = next(d for d in deltas[k:] + deltas[::-1] if d is not None)
                src_p = [(a - dl, b - dl, a + o) for (a, b, o), dl in zip(pieces, deltas)]
                return mp3, src_p, mp3f, how + "; mp3 same edit (%s)" % ", ".join("%+.2f" % d for d in deltas)
            how += "; mp3 not the same edit %s" % deltas
        return path, [(a, b, a + o) for a, b, o in pieces], f, how + "; audio from the video file"
    return None, None, None, "; ".join(why) or "no video file for %s" % lang


def heb_fill(path):
    """(path, stream index) of the cut's Hebrew track (src if none): what an added translation is filled with
    where its file has nothing (user 2026-12-20: Hebrew synced to the video, not silence)"""
    have = {l: i for i, l in cut_langs(path).items()}
    for l in ("heb", "src"):
        if l in have:
            return (path, have[l])
    return None


def audio_end(path):
    """end of the file's first audio stream (a container may run longer than its sound)"""
    try:
        st = json.loads(subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries",
                                        "stream=duration", "-of", "json", path],
                                       capture_output=True, text=True, check=True).stdout)["streams"]
        return float(st[0]["duration"])
    except (subprocess.CalledProcessError, KeyError, IndexError, ValueError):
        return audio.duration(path)


def place_on_cut(row, path, offset, fill, tag):
    """the file at `offset` s on our timeline, rendered 0..cut_duration: before/after the file the cut's
    track `fill` is stitched in, spare is dropped. -> (flac path, file audio end, filled spans)"""
    end = audio_end(path)
    out = os.path.join(config.CACHE, "langs", "oncut_%s_%s.flac" % (row["part_uid"], tag))
    os.makedirs(os.path.dirname(out), exist_ok=True)
    _, gaps = render_track(row, path, [(0.0, end, offset)], fill, out)
    return out, end, gaps


def shift_filter(offset):
    """audio filter putting a file at `offset` s on the cut's timeline inside the samples (silence before it, or
    its head cut off), so the track starts at 0 like the others - no reliance on per-track start times, which
    HLS packaging/players may not honour (2026-12-12: Berlin translations were placed by -itsoffset)"""
    if offset > 0.0005:
        return "adelay=%d:all=1" % round(offset * 1000)
    if offset < -0.0005:
        return "atrim=start=%.3f,asetpts=PTS-STARTPTS" % -offset
    return ""


def _bleed(ref, oth, t, W=40.0, L=30.0, sr=8000):
    """where ref[t, t+L] appears in oth (oth time - ref time, +-W s) by waveform -> (offset, peak, best elsewhere)"""
    def pcm(p, ss, d):
        return np.frombuffer(subprocess.run(
            ["ffmpeg", "-nostdin", "-v", "error", "-ss", "%.3f" % max(0.0, ss), "-t", "%.3f" % d, "-i", p, "-map", "0:a:0",
             "-ac", "1", "-ar", str(sr), "-af", "highpass=f=200,lowpass=f=3000", "-f", "f32le", "-"],
            capture_output=True).stdout, np.float32)
    a, b = pcm(ref, t, L), pcm(oth, t - W, L + 2 * W)
    if len(a) < L * sr * 0.95 or len(b) < len(a) + sr:
        return None
    n = 1 << int(np.ceil(np.log2(len(a) + len(b))))
    c = np.fft.irfft(np.fft.rfft(b, n) * np.conj(np.fft.rfft(a, n)), n)[:len(b) - len(a)]
    cs = np.concatenate([[0.0], np.cumsum(b.astype(np.float64) ** 2)])
    c = c / ((np.sqrt(np.maximum(cs[len(a):len(a) + len(c)] - cs[:len(c)], 0)) + 1e-9) * np.linalg.norm(a) + 1e-9)
    k = int(np.argmax(c))
    rest = np.concatenate([c[:max(0, k - sr // 10)], c[k + sr // 10:]])
    return k / sr - min(W, t), float(c[k]), float(rest.max()) if len(rest) else 0.0


BLEED_PEAK, BLEED_RATIO, BLEED_NEED = 0.08, 2.5, 3


def bleed_offset(row, path, n=14):
    """Offset of a translation file in the cut from the speaker's voice leaking into the interpreter's channel,
    matched against the MDB part audio (Berlin 2011-01: each booth's file starts at its own time, e8nZ7HeT heb
    15.6 s early). -> (offset or None, how)"""
    base = (row.get("lang_ref") or {}).get("offset")
    if base is None:
        base = row.get("head_offset") or 0.0
    D = min(row.get("part_duration") or row["cut_duration"], audio.duration(path))
    hits = []
    for t in np.linspace(120.0, max(200.0, D - 200.0), n):
        b = _bleed(row["media_path"], path, float(t))
        if b and b[1] >= BLEED_PEAK and b[1] >= BLEED_RATIO * b[2]:
            hits.append(b[0])
    if len(hits) < BLEED_NEED:
        return None, "speaker's voice: %d sure window(s) of %d" % (len(hits), n)
    med = float(np.median(hits))
    agree = [h for h in hits if abs(h - med) <= 0.15]
    if len(agree) < BLEED_NEED:
        return None, "speaker's voice: windows disagree %s" % [round(h, 2) for h in hits]
    x = float(np.median(agree))
    return round(base - x, 3), "aligned by the speaker's voice in %s: %d/%d windows, %+.2f s vs the MDB part audio" % (
        os.path.basename(path), len(agree), n, x)


def place_translation(row, part, lang, f, default, fill=None):
    """Camera-sound parts (sources.other_feed): an MDB translation file need not start with the MDB part audio
    (each booth recorded on its own) and may have pieces cut out or added. The track is always synced to the
    video (user, 2026-12-12): 1. piecewise by picture (the language's video file, audio in sync with it),
    2. by the speaker's voice in the file, 3. the shared offset (flagged). Rendered on our timeline: where the
    file has nothing, the recording's own track `fill` = (path, stream) is stitched in; spare is dropped.
    -> (rendered path, 0.0, how, file) or (None, None, why, None)"""
    path, why_dl = None, ""
    try:
        path = fetch(f)
    except requests.HTTPError as e:
        why_dl = "%s not downloadable (%s)" % (f["name"], e.response.status_code if e.response is not None else e)
    out = os.path.join(config.CACHE, "langs", "placed_%s_%s.flac" % (row["part_uid"], lang))
    src, pieces, sf, how = map_by_video(row, part, lang, path, f)
    if src is None:
        why = how
        if not path:
            return None, None, "%s; %s" % (why_dl, why), None
        off, how = bleed_offset(row, path)
        if off is not None:
            how += " (picture: %s)" % why
        else:
            off, how = default, "ASSUMED the part audio's timing %+.2f s (picture: %s; %s)" % (default, why, how)
        src, sf, pieces = path, f, [(0.0, audio.duration(path), off)]
    _, gaps = render_track(row, src, pieces, fill, out)
    return out, 0.0, how + _gaps_note(gaps, fill), sf


def measure_offset(row, trans, have):
    """Offset of the unit's translation files inside the cut, from a shared language."""
    by_lang = {lang: idx for idx, lang in have.items()}
    pdur = row["part_duration"]
    for lang in sorted(set(trans) & set(by_lang) - {"heb", "src"}):
        try:
            path = fetch(trans[lang])
        except requests.HTTPError:
            continue
        offs, peaks = [], []
        for t0 in (min(60.0, pdur * 0.1), pdur * 0.5, max(0.0, pdur - 60.0)):
            t, pk, _ = audio.locate(path, t0, row["staging"], t0 + row["lead"] - 3, 20, 26,
                                    None, "0:%d" % by_lang[lang])
            if t is not None:
                offs.append(t - t0)
                peaks.append(pk)
        if len(offs) == 3 and min(peaks) >= config.XCORR_MIN_PEAK and max(offs) - min(offs) <= 0.1:
            return {"lang": lang, "offset": round(sorted(offs)[1], 3), "peaks": [round(p, 3) for p in peaks]}
        log.info("  %s: shared lang %s did not align (offs %s peaks %s)", row["part_uid"], lang, offs, peaks)
    return None


def drop_wrong_tracks(row, trans, have, ref):
    """A track tagged with a language whose MDB file does not sound in it (2012-08-16 Kharkov congress n0: the
    "heb" channel carries the Russian original, the other channels are empty) is removed, so that the MDB
    file of that language is added in its place. Checked at two points with the offset of `ref`."""
    pdur, bad = row["part_duration"], []
    for idx, lang in sorted(have.items()):
        if lang in ("src", ref["lang"]) or lang not in trans or idx == 0:
            continue
        try:
            path = fetch(trans[lang])
        except requests.HTTPError:
            continue
        ok = 0
        for t0 in (pdur * 0.3, pdur * 0.7):
            t, pk, _ = audio.locate(path, t0, row["staging"], t0 + ref["offset"] - 3, 20, 26, None, "0:%d" % idx)
            if t is not None and pk >= config.XCORR_MIN_PEAK and abs((t - t0) - ref["offset"]) <= 0.3:
                ok += 1
        if ok == 0:
            bad.append((idx, lang))
    if not bad:
        return have
    out = row["staging"]
    tmp = out + ".drop.mp4"
    cmd = ["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", out, "-map", "0"]
    for idx, _ in bad:
        cmd += ["-map", "-0:%d" % idx]
    cmd += ["-c", "copy", "-movflags", "+faststart", "-metadata", "comment=" + config.CUT_MARKER, tmp]
    subprocess.run(cmd, check=True)
    os.replace(tmp, out)
    row["dropped_wrong"] = [l for _, l in bad]
    log.info("  %s: tracks %s do not carry their MDB language - removed, MDB files added instead",
             row["part_uid"], row["dropped_wrong"])
    return cut_langs(out)


def add_missing(row, part):
    """Mux missing translation tracks into row['staging']; updates sha1/size/duration in row."""
    out = row["staging"]
    have = cut_langs(out)
    trans = unit_translations(part)
    row["added_langs"], row["lang_ref"] = [], None
    row.pop("lang_skipped", None)
    ref = measure_offset(row, trans, have) if set(trans) & set(have.values()) - {"heb", "src"} else None
    if ref is not None and row.get("speed", 1.0) == 1.0:
        have = drop_wrong_tracks(row, trans, have, ref)
    # Hebrew is added like any translation when the unit has it as one (_t_: the original is another language)
    missing = sorted(set(trans) - set(have.values()) - {"src"})
    if not missing:
        return
    if ref is None:
        # no shared translation to align on: fall back to the Hebrew offset, flag for review
        ref = {"lang": "heb", "offset": row.get("head_offset") or row["lead"], "peaks": None}
        row["lang_note"] = "added languages aligned on Hebrew offset only (no shared translation)"
    row["lang_ref"] = ref

    adds, skipped = [], []
    speed = row.get("speed", 1.0)
    # measure by picture where the "same timing as the part" assumption is unsafe
    risky = speed != 1.0 or ref["lang"] == "heb"
    from . import sources
    feed = sources.other_feed(row.get("full"))
    for lang in missing:
        if feed:
            p_, off_, how_, f_ = place_translation(row, part, lang, trans[lang], ref["offset"], fill=heb_fill(out))
            d_ = audio.duration(p_) if p_ else None
            d_file = audio.duration(fetch(f_)) if f_ else None      # the MDB file itself, not the rendered track
            if p_ and (not how_.startswith("ASSUMED") or (d_file and abs(d_file - row["part_duration"]) <= MAX_DUR_DIFF)):
                adds.append((lang, p_, f_, d_, off_, how_))
            else:
                skipped.append("%s: %s" % (lang, how_))
            continue
        try:
            path = fetch(trans[lang])
        except requests.HTTPError as e:      # listed in MDB but not on the CDN
            path = None
            why_dl = "%s not downloadable (%s)" % (trans[lang]["name"], e.response.status_code)
        d = audio.duration(path) if path else None
        same_len = d is not None and abs(d - row["part_duration"]) <= MAX_DUR_DIFF
        if same_len and not risky:
            adds.append((lang, path, trans[lang], d, None, "same length as the part (offset from %s)" % ref["lang"]))
            continue
        vpath, voff, vf, why = align_by_video(row, part, lang)
        if vpath:
            hit, pk, method = (None, 0.0, "none")
            if path and abs(d - audio.duration(vpath)) <= 60:          # prefer the mp3 (better audio)
                t0 = min(300.0, d / 2)
                hit, pk, method = audio.locate(path, t0, vpath, t0 - 30, 20, 80, None, "0:a:0")
            if hit is not None and method == "wave" and pk >= 0.8:
                off = round(voff + (hit - t0), 3)
                adds.append((lang, path, trans[lang], d, off, why + "; mp3 matched to it (%.2f) -> offset %+.2f s" % (pk, off)))
            else:
                adds.append((lang, vpath, vf, audio.duration(vpath), voff, why + "; audio from the video file"))
        elif same_len:
            adds.append((lang, path, trans[lang], d, None, "same length as the part; picture not available (%s) - "
                         "ASSUMED part timing" % why))
        else:
            skipped.append("%s: %s; %s" % (lang, "duration %.1fs vs part %.1fs" % (d, row["part_duration"])
                                           if d else why_dl, why))
    if skipped:
        row["lang_skipped"] = skipped
    if not adds:
        return

    n_audio = len(have)
    # each file rendered on our timeline (Hebrew stitched in where it has nothing), except files that take the
    # MDB part's timing with a speed error (resampled below)
    fill = heb_fill(out)
    inputs, row["_content_end"] = [], {}
    for i, (lang, path, _, d, off, _) in enumerate(adds):
        if row.get("speed", 1.0) != 1.0 and off is None:
            inputs.append(path)
            continue
        o = ref["offset"] if off is None else off
        if path.endswith(".flac") and os.path.basename(path).startswith("placed_"):   # place_translation did it
            inputs.append(path)
            continue
        rp, end, gaps = place_on_cut(row, path, o, fill, lang)
        row["_content_end"][lang] = o + end
        if gaps:
            log.info("  %s: %s filled with Hebrew at %s", row["part_uid"], lang,
                     ", ".join("%s-%s" % (_mmss(a), _mmss(b)) for a, b in gaps))
        inputs.append(rp)
    cmd = ["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", out]
    for path in inputs:
        cmd += ["-i", path]
    cmd += ["-map", "0"]
    for i in range(len(adds)):
        cmd += ["-map", "%d:a:0" % (i + 1)]
    cmd += ["-c", "copy"]
    speed = row.get("speed", 1.0)
    for i, (lang, _, _, _, _, _) in enumerate(adds):
        k = n_audio + i
        # only files that take the MDB part's timing share its speed error; files aligned by picture were
        # measured on our timeline at both ends and are already at the right speed
        flt = []
        if speed != 1.0 and adds[i][4] is None:
            # resample (not atempo): a pure 0.3% speed change keeps the waveform comparable for check_added
            sr = int(json.loads(subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries",
                     "stream=sample_rate", "-of", "json", adds[i][1]], capture_output=True, text=True).stdout)
                     ["streams"][0]["sample_rate"])
            flt.append("asetrate=%.3f,aresample=48000" % (sr / speed))
        if inputs[i] == adds[i][1] and not adds[i][1].endswith(".flac"):     # not rendered: shift here
            sh = shift_filter(ref["offset"] if adds[i][4] is None else adds[i][4])
            if sh:
                flt.append(sh)
        if flt:
            cmd += ["-filter:a:%d" % k, ",".join(flt)]
        cmd += ["-c:a:%d" % k, "aac", "-b:a:%d" % k, "128k", "-ac:a:%d" % k, "1", "-ar:a:%d" % k, "48000",
                "-metadata:s:a:%d" % k, "language=%s" % lang]
    tmp = out + ".langs.mp4"
    cmd += ["-t", "%.3f" % row["cut_duration"], "-movflags", "+faststart",
            "-metadata", "comment=" + config.CUT_MARKER, tmp]
    subprocess.run(cmd, check=True)
    os.replace(tmp, out)
    check_added(row, adds, ref)
    row.pop("_content_end", None)
    row["added_langs"] = [{"lang": l, "file": f["name"], "uid": f["uid"], "duration": round(d, 3),
                           "offset": ref["offset"] if off is None else off, "how": how}
                          for l, _, f, d, off, how in adds]
    row.update(cut_duration=round(audio.duration(out), 3), size=os.path.getsize(out), sha1=cut.sha1(out))
    log.info("  %s: added %s", row["part_uid"],
             ["%s %+.2fs (%s)" % (a[0], ref["offset"] if a[4] is None else a[4], a[5]) for a in adds])


def check_added(row, adds, ref):
    """After mixing: each added track must sit where intended (offset and speed) at two points."""
    from . import amatch
    out = row["staging"]
    have = {l: i for i, l in cut_langs(out).items()}
    tlen = {(st.get("tags") or {}).get("language"): float(st.get("duration") or 0)
            for st in json.loads(subprocess.run(
                ["ffprobe", "-v", "error", "-select_streams", "a", "-show_entries", "stream=duration:stream_tags=language",
                 "-of", "json", out], capture_output=True, text=True, check=True).stdout)["streams"]}
    speed = row.get("speed", 1.0)
    fails = []
    for lang, path, f, d, off, how in adds:
        tempo = speed if (speed != 1.0 and off is None) else 1.0
        o = ref["offset"] if off is None else off
        res = []
        # two points inside the span where the file and the cut overlap (2010-09-30 mPq5M5Rc: a 17-min file
        # starting 184 s before a 11-min part - fixed points fell outside the part)
        # ... and before the track's own end in the cut (2010-09-30 mPq5M5Rc: the Turkish file's audio stops
        # at 7:52 of the part although its container runs 17 min)
        end = min(row["cut_duration"], tlen.get(lang) or row["cut_duration"],
                  (row.get("_content_end") or {}).get(lang) or row["cut_duration"])
        lo, hi = max(0.0, -o / tempo), min(d - 20, (end - 25 - o) / tempo)
        pts = (min(lo + 120.0, lo + (hi - lo) * 0.2), lo + (hi - lo) * 0.8) if hi > lo else ()
        for t in pts:
            est = o + tempo * t
            if est < 0 or est > row["cut_duration"] - 25:
                continue
            got, pk = amatch.confirm_speed(path, t, out, "0:%d" % have[lang], est, tempo, window=4.0)
            if got is None or pk < 0.5:
                # translations are judged leniently: the loudness shape survives any audio processing
                nd = amatch.scaled_needle(path, t, tempo)
                hay = audio.pcm(out, max(0.0, est - 2), len(nd) / 8000 + 4, 8000, "0:%d" % have[lang])
                lag, ep = audio.xcorr(audio.envelope(nd, 8000, 200), audio.envelope(hay, 8000, 200))
                if lag is not None:
                    got, pk = max(0.0, est - 2) + lag / 200.0, round(ep, 3)
            res.append((None if got is None else round(got - est, 3), pk))
        # a translator lags the speaker anyway: catch errors of seconds, not tenths
        bad = [r for r in res if r[0] is None or abs(r[0]) > 1.0 or r[1] < 0.5]
        if not res or bad:
            fails.append("%s: %s" % (lang, res))
    row["lang_check"] = "ok" if not fails else "; ".join(fails)
    if fails:
        log.warning("  %s: added-language check failed: %s", row["part_uid"], row["lang_check"])
