"""Censored parts (user, 2026-11-28): kabbalahmedia's part was edited after the lesson - spans were cut out of
it - while the full lesson was not touched. The HQ files must be exactly the published part: the recording's
segments without the removed spans.

- splices(row): where the part's offset into the recording jumps (30 s map, then refined to 20 ms by short-window
  waveform correlation on both alignments) -> [{"part_t", "off1", "off2"}]
- segments(row, spl): the recording's kept segments on the 25 fps frame grid (sum == part duration)
- cut_spliced(full, segs, out): mlt_s = the segments joined, re-encoded exactly like mpg.sh (libx264, interlaced
  tff, GOP 25, aac 128k), every audio track and its language kept
- the mlt_o video takes the same segments from the original (original.rebuild_o_video, frame counts from one
  calibrated seek), and check(row) compares the audio on both sides of every splice with the MDB part.
"""
import logging
import os
import subprocess

import numpy as np

from . import audio, config, cut

log = logging.getLogger("partcut.splice")
FPS = 25
SR = 8000
# smallest jump of the offset taken as a cut-out: one frame. Was 0.1 s - 2011-01-03 IZF02ID0 has a 0.087 s
# (2-frame) cut-out between two big ones; ignored, everything after it was 0.1 s late and the part failed check
MIN_JUMP = 0.035


def _off(row, t, guess, fstream):
    """exact offset (recording - part) at part time t near `guess`, or None"""
    hit, peak, _ = audio.locate(row["media_path"], t, row["full"], t + guess - 3, 10, 16, None, fstream)
    if hit is None:
        return None, peak
    # a weak MDB copy (2010-10-17 zIOtnatW, 96k mp3: peaks 0.74-0.85 all along) still lands exactly on the
    # alignment it continues -> a lower peak is enough there; a new alignment needs a real match
    need = 0.65 if abs((hit - t) - guess) <= 0.05 else 0.8
    return (round(hit - t, 3), peak) if peak >= need else (None, peak)


def offset_map(row, step=30.0):
    fstream = audio.heb_stream(row["full"])
    pdur, out, guess = row["part_duration"], [], row["delta_head"]
    # a cut-out can be a whole other part (2010-10-16 fxbZ74fX: a talk, then a 43 min lesson, then the talk
    # goes on) - the wide search reaches up to where the part's end is aligned (its tail match)
    end_off = (row.get("end") or 0) - pdur
    t = 2.0
    while t < pdur - 12:
        o, p = _off(row, t, guess, fstream)
        if o is None:                         # maybe right after a splice: search wider
            span = max(1560, end_off - guess + 180)
            if ((row.get("xcorr_tail") or [0])[0] or 0) < 0.5:
                # the tail did not match, so its offset says nothing (2010-10-17 mJzNUlmw: cut-outs add up to
                # 52 min, one jump 29 min): search the rest of the recording
                span = max(span, (row.get("full_duration") or 0) - (t + guess - 60))
            hit, p2, _ = audio.locate(row["media_path"], t, row["full"], t + guess - 60, 10, span, None, fstream)
            if hit is not None and p2 >= 0.8:
                o = round(hit - t, 3)
            elif hit is not None and p2 >= 0.7 and t + step < pdur - 12:
                # weak copy: a new alignment counts only if the next point confirms it
                o2, _ = _off(row, t + step, round(hit - t, 3), fstream)
                if o2 is not None and abs(o2 - (hit - t)) <= 0.05:
                    o = round(hit - t, 3)
        if o is not None:
            out.append((t, o))
            guess = o
        t += step
    end = _tail_point(row, out, fstream) if out and pdur - out[-1][0] > step + 12 else None
    if end:
        out.append(end)
    return _densify(row, out, fstream)


TAIL_L, TAIL_PEAK, TAIL_RATIO = 2.0, 0.8, 1.5


def _tail_point(row, m, fstream):
    """The map ends long before the part does: are the part's last seconds in the recording, right after the last
    mapped point? 2012-03-14 yF0spr7M: 79 s of quiet class the recording lacks, then only 2.5 s of closing sound,
    too short for the 10 s needles. Searched only between the last mapped place and where the part would end
    without a gap; needs a peak that stands out from every other place there. -> (t, offset) or None"""
    pdur, (t0, o0) = row["part_duration"], m[-1]
    t = pdur - TAIL_L - 0.1
    x = audio.pcm(row["media_path"], t, TAIL_L, SR)
    f = audio.pcm(row["full"], t0 + o0, pdur - t0, SR, fstream)
    n = len(x)
    if n < SR * TAIL_L * 0.9 or len(f) <= n or float((x ** 2).mean() ** 0.5) < 0.01:
        return None
    k = 1 << int(np.ceil(np.log2(len(f) + n)))
    c = np.fft.irfft(np.fft.rfft(f, k) * np.conj(np.fft.rfft(x, k)), k)[:len(f) - n + 1]
    cs = np.concatenate([[0.0], np.cumsum(f.astype(np.float64) ** 2)])
    c = c / (np.sqrt(np.maximum(cs[n:] - cs[:-n], 1e-9)) * np.linalg.norm(x) + 1e-9)
    i = int(np.argmax(c))
    rest = np.concatenate([c[:max(0, i - SR // 2)], c[i + SR // 2:]])
    second = float(rest.max()) if len(rest) else 0.0
    off = round(t0 + o0 + i / SR - t, 3)
    log.info("  %s: end of the part at %.2f s: offset %.3f, peak %.2f (next best %.2f)", row["part_uid"], t, off, c[i], second)
    return (round(t, 3), off) if c[i] >= TAIL_PEAK and c[i] >= TAIL_RATIO * second else None


def _densify(row, m, fstream, min_gap=12.0):
    """Between two map points with different offsets there can be more than one cut (2010-09-17 cnejxxB5:
    31 s on a third alignment between two cut-outs 30 s apart): probe the middle until each jump sits
    between points less than `min_gap` s apart or the middle can't be placed."""
    m, i = list(m), 0
    while i < len(m) - 1:
        (ta, oa), (tb, ob) = m[i], m[i + 1]
        if abs(ob - oa) < MIN_JUMP or tb - ta <= min_gap:
            i += 1
            continue
        tm = round((ta + tb) / 2, 3)
        o, _ = _off(row, tm, oa, fstream)
        if o is None:
            o, _ = _off(row, tm, ob, fstream)
        if o is None:
            lo = min(oa, ob) - 60
            hit, p2, _ = audio.locate(row["media_path"], tm, row["full"], tm + lo, 10, abs(ob - oa) + 130, None, fstream)
            o = round(hit - tm, 3) if hit is not None and p2 >= 0.8 else None
        if o is None:
            i += 1                                 # the middle can't be placed (silence, a splice in the window)
            continue
        m.insert(i + 1, (tm, o))                  # then look again at (ta, tm)
    return m


def _corr_curve(p, f, win, hop):
    n = min(len(p), len(f))
    res = []
    for i in range(0, n - win, hop):
        a, b = p[i:i + win], f[i:i + win]
        if float((a ** 2).mean() ** 0.5) < 0.003:
            res.append(None)                  # silence: says nothing
            continue
        a, b = a - a.mean(), b - b.mean()
        res.append(float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9)))
    return res


def _near_curve(row, p, start, L, fstream, win, hop, slack=0.002):
    """_corr_curve of the part against the recording at `start`, each window at its best offset within
    +-slack s: a weak MDB copy (2010-10-17 zIOtnatW) correlates 0.8 at the exact offset and < 0.6 just
    1 ms off, and the map's offsets are only that precise"""
    k = int(round(slack * SR))
    f = audio.pcm(row["full"], max(0.0, start - slack), L + 2 * slack, SR, fstream)
    best = None
    for j in range(0, 2 * k + 1):
        c = _corr_curve(p, f[j:j + len(p)], win, hop)
        best = c if best is None else [None if a is None or b is None else max(a, b) for a, b in zip(best, c)]
    return best


def _refine(row, t1, t2, off1, off2, fstream):
    """part time where the content switches from alignment off1 to off2 (t1 < switch < t2+10)"""
    L = (t2 + 10) - t1
    p = audio.pcm(row["media_path"], t1, L, SR)
    win, hop = int(0.2 * SR), int(0.02 * SR)
    c1, c2 = _near_curve(row, p, t1 + off1, L, fstream, win, hop), _near_curve(row, p, t1 + off2, L, fstream, win, hop)
    last1 = max((i for i, c in enumerate(c1) if c is not None and c > 0.6), default=None)
    first2 = min((i for i, c in enumerate(c2) if c is not None and c > 0.6 and (last1 is None or i > last1 - 10)),
                 default=None)
    if last1 is None or first2 is None:
        raise RuntimeError("splice between part %.0f and %.0f s not found (%s/%s, offsets %.3f/%.3f)"
                           % (t1, t2, last1, first2, off1, off2))
    a = t1 + (last1 * hop + win) / SR         # content up to here is on off1
    b = t1 + first2 * hop / SR                # content from here is on off2
    # where the content fits off1 before and off2 after best, over the whole window: a single stray late match
    # on off1 (a repeated sound) must not drag the switch along (2011-01-03 IZF02ID0: stray off1 window at
    # 1569.3 s, real switch 1561.9 s - the cut-out was placed 7 s late)
    v1 = np.array([0.0 if c is None else c for c in c1])
    v2 = np.array([0.0 if c is None else c for c in c2])
    n = min(len(v1), len(v2))
    gain = np.concatenate([[0.0], np.cumsum(v1[:n] - v2[:n])])
    kbest = int(np.argmax(gain))
    t_fit = round(t1 + (kbest * hop + win / 2) / SR, 3)
    if abs(t_fit - (a + b) / 2) > 0.3 and b < a + 0.3:
        log.info("  %s: switch %.2f-%.2f s is not where the content fits best (%.2f s) - stray match, using %.2f s",
                 row["part_uid"], a, b, t_fit, t_fit)
        return t_fit, round(a, 3), round(b, 3)
    # a hard cut makes the 0.2 s windows straddling it correlate on both sides, so a and b may overlap by
    # up to one window (seen 0.12-0.14 s on the 2010-09 Shabbat/holiday parts)
    if b < a - win / SR - 0.05:
        # the same sound on both sides of the cut (2010-09-18 IjfdD5Ze: 0.38 s matching both alignments, a word
        # said again right after the cut-out): switch where the content fits the two alignments best;
        # splice.check() still confirms the audio on both sides of the result
        lo, hi = max(0, first2 - 5), min(len(c1), last1 + 5)
        v1 = [0.0 if c is None else c for c in c1]
        v2 = [0.0 if c is None else c for c in c2]
        best = max(range(lo, hi + 1), key=lambda k: sum(v1[lo:k]) + sum(v2[k:hi]))
        t = round(t1 + (best * hop + win / 2) / SR, 3)
        log.info("  %s: alignments overlap near %.2f s (%.2f > %.2f) - switch at the best fit %.2f s",
                 row["part_uid"], t, a, b, t)
        return t, round(a, 3), round(b, 3)
    return round((a + b) / 2, 3), round(a, 3), round(b, 3)


def speed_fixed(row):
    """Speed-shifted MDB part (runs at `speed` of the recording): a copy of its audio on the recording's timeline
    (part time t -> t*speed), so cut-outs are found and checked as for any part. Returns a row view."""
    sp = row.get("speed", 1.0)
    if sp == 1.0:
        return row
    src = row["media_path"]
    out = os.path.join(config.CACHE, "parts", "%s.x%.5f.wav" % (row["part_uid"], sp))
    if not os.path.exists(out):
        base = 200000
        subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", src, "-map", "0:a:0", "-ac", "1",
                        "-af", "aresample=%d,asetrate=%d,aresample=16000" % (base, int(round(base / sp))),
                        "-c:a", "pcm_s16le", out + ".tmp.wav"], check=True)
        os.replace(out + ".tmp.wav", out)
    return dict(row, media_path=out, part_duration=round(audio.duration(out), 3), speed=1.0)


def splices(row):
    row = speed_fixed(row)
    fstream = audio.heb_stream(row["full"])
    m = offset_map(row)
    out = []
    for (ta, oa), (tb, ob) in zip(m, m[1:]):
        if abs(ob - oa) < MIN_JUMP:
            continue
        if ob < oa - 0.1:
            raise RuntimeError("part %.0f-%.0f s: offset goes back %.1f s (repeated content, not a cut-out)" % (ta, tb, oa - ob))
        o1, _ = _off(row, ta, oa, fstream)
        o2, _ = _off(row, tb, ob, fstream)
        if (o2 or ob) - (o1 or oa) < MIN_JUMP:
            continue                          # measurement noise / a few ms back: not a cut-out
        t, a, b = _refine(row, ta, tb, o1 or oa, o2 or ob, fstream)
        out.append({"part_t": t, "off1": o1 or oa, "off2": o2 or ob, "removed": round((o2 or ob) - (o1 or oa), 3),
                    "between": [a, b]})
        log.info("  %s: cut-out at part %.2f s: %.2f s removed (recording %.2f-%.2f)", row["part_uid"], t,
                 out[-1]["removed"], t + out[-1]["off1"], t + out[-1]["off2"])
    return out


class NeedsStitch(RuntimeError):
    """cut-outs, and the part also reaches outside the recording: stitched (patch.py takes the missing edge from
    the MDB file and keeps the cut-outs; 2010-11-13 B8N5JU5A/CkUfwhEJ head, zGEXI0JQ tail 0.32 s)"""


def _fr(t):
    return int(round(t * FPS))


def segments(row, spl):
    """recording frames [(start_frame, end_frame)] kept; the part is their concatenation"""
    row = speed_fixed(row)
    if not spl:
        raise RuntimeError("no cut-out found")
    start = row["delta_head"]
    if start < -0.02:
        raise NeedsStitch("starts %.2f s before the recording" % -start)
    segs, cur = [], _fr(max(0.0, start))
    for s in spl:
        e = _fr(s["part_t"] + s["off1"])
        segs.append((cur, e))
        cur = e + _fr(s["removed"])
    end = _fr(row["part_duration"] + spl[-1]["off2"])
    if end > _fr(row["full_duration"]) + 1:
        raise NeedsStitch("ends %.2f s past the recording" % ((end - _fr(row["full_duration"])) / FPS))
    segs.append((cur, min(end, _fr(row["full_duration"]))))
    total = sum(b - a for a, b in segs) / FPS
    if abs(total - row["part_duration"]) > 0.25:
        raise RuntimeError("segments add up to %.2f s, the part is %.2f s" % (total, row["part_duration"]))
    return segs


def cut_spliced(full, segs, out):
    """mlt_s from the full lesson's segments, encoded like mpg.sh. Returns the full's time of the first frame."""
    astreams = cut.audio_order(full)
    probe = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a", "-show_entries", "stream_tags=language",
                            "-of", "csv=p=0", full], capture_output=True, text=True, check=True).stdout.split()
    k0 = cut.keyframe_at_or_before(full, max(0.0, segs[0][0] / FPS - 2))
    f0 = _fr(k0)
    K, N = len(segs), len(astreams)
    fc = ["[0:v:0]split=%d%s" % (K, "".join("[vs%d]" % i for i in range(K)))]
    for j in range(N):
        fc.append("[0:a:%d]asplit=%d%s" % (j, K, "".join("[as%d_%d]" % (j, i) for i in range(K))))
    order = []
    for i, (a, b) in enumerate(segs):
        fc.append("[vs%d]trim=start_frame=%d:end_frame=%d,setpts=PTS-STARTPTS[v%d]" % (i, a - f0, b - f0, i))
        order.append("[v%d]" % i)
        for j in range(N):
            fc.append("[as%d_%d]atrim=start=%.3f:end=%.3f,asetpts=PTS-STARTPTS[a%d_%d]"
                      % (j, i, (a - f0) / FPS, (b - f0) / FPS, j, i))
            order.append("[a%d_%d]" % (j, i))
    fc.append("%sconcat=n=%d:v=1:a=%d[vo]%s" % ("".join(order), K, N, "".join("[ao%d]" % j for j in range(N))))
    maps = ["-map", "[vo]"]
    meta = []
    for j in range(N):
        maps += ["-map", "[ao%d]" % j]
        lang = probe[j] if j < len(probe) else "und"
        meta += ["-metadata:s:a:%d" % j, "language=" + lang, "-metadata:s:a:%d" % j, "handler_name=SoundHandler"]
    tmp = out + ".tmp.mp4"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    subprocess.run(["nice", "-n", "10", "ffmpeg", "-nostdin", "-v", "error", "-y", "-ss", "%.3f" % k0, "-i", full,
                    "-filter_complex", ";".join(fc)] + maps +
                   ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-flags", "+ildct+ilme", "-top", "1",
                    "-x264-params", "tff=1", "-r", "25", "-g", "25", "-c:a", "aac", "-b:a", "128k"] + meta +
                   ["-map_metadata", "-1", "-metadata", "network=mltcap", "-metadata", "comment=" + config.CUT_MARKER]
                   + cut._fix_args(full) + ["-movflags", "+faststart", tmp], check=True)
    os.replace(tmp, out)
    return segs[0][0] / FPS


def out_splice_times(segs):
    """times in the cut where a splice is"""
    t, res = 0.0, []
    for a, b in segs[:-1]:
        t += (b - a) / FPS
        res.append(round(t, 3))
    return res


def check(row):
    """audio of the cut vs the MDB part on both sides of every splice (same time in both) -> list of fails"""
    fails, res = [], []
    orig, row = row, speed_fixed(row)
    ost = audio.heb_stream(row["staging"])
    segs = row["segments"]
    if segs and isinstance(segs[0], dict):
        from . import patch
        times = patch.splice_times(segs)
    else:
        times = out_splice_times(segs)
    for T in times:
        for t0 in (T - 7, T + 2):
            if t0 < 0 or t0 + 5 > row["part_duration"]:
                continue
            hit, peak, _ = audio.locate(row["media_path"], t0, row["staging"], t0 - 2, 5, 9, None, ost)
            off = None if hit is None else round(hit - t0, 3)
            res.append((T, t0, off, round(peak, 3)))
            if peak >= 0.5 and (off is None or abs(off) > 0.1):
                fails.append("splice %.1f s: audio %s s off (peak %.2f)" % (T, off, peak))
    orig["splice_check"] = res
    return fails


def classify(row):
    """What edit makes the HQ part equal to the published one (rule 2026-12-01, for parts whose start and end
    offsets agree but whose check failed: 9yYrT99q head + cut-out, wwvlTrIq tail past the recording,
    IjfdD5Ze speed + cut-outs). Maps the whole part against its recording (30 s steps).
    -> ("censored" | "stitch" | None, offset of part time 0, why); may set row["speed"] (an MDB file that runs
    slightly slow/fast, found by the envelope fit, as amatch.locate_speed)"""
    if row.get("speed", 1.0) == 1.0:
        from . import amatch
        fit = amatch.speed_fit(row["media_path"], row["part_duration"], row["full"],
                               amatch.envelope_of(row["full"], audio.heb_stream(row["full"])))
        if fit and 0.0005 < abs(fit["b"] - 1) <= amatch.MAX_SPEED_DEV and fit["resid"] <= 0.1 \
                and fit["min_score"] >= 0.7:
            row["speed"] = round(fit["b"], 6)
            log.info("  %s: MDB file runs at %.4f of the recording's speed", row["part_uid"], fit["b"])
    r = speed_fixed(row)
    m = offset_map(r)
    pdur = r["part_duration"]
    want = max(1, int((pdur - 14) / 30))
    if len(m) < 0.8 * want:
        return None, None, "map covers %d of %d points - not this recording all along" % (len(m), want)
    o0 = m[0][1]
    back = any(b[1] < a[1] - 0.1 for a, b in zip(m, m[1:]))
    fwd = any(b[1] > a[1] + 0.1 for a, b in zip(m, m[1:]))
    past = pdur + m[-1][1] > row["full_duration"] + 0.04
    if o0 < -0.02 or back or past:
        return "stitch", o0, "head %s, back %s, past end %s, cut-outs %s" % (o0 < -0.02, back, past, fwd)
    if fwd:
        return "censored", o0, "cut-outs"
    return None, o0, "map is one straight line - nothing to cut or stitch"
