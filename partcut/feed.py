"""Recordings whose sound is another feed than the MDB parts' audio (sources.OTHER_FEED, Berlin congress 2011-01).

User 2026-12-10: the HQ part takes the camera sound for the original language; "where missing video or audio in
the camera recording take it from mdb files":
- plan(): picture+sound the recording lacks (the part starts before it / runs past its end) -> stitched from the
  MDB files (patch.cut_mixed); one constant offset per part (checked by the 9-point envelope verification)
- fill_silent(): spans where the camera recorded no sound but the MDB part has sound -> the original-language
  tracks (src + its language) take the MDB original-language file there; the picture stays the recording's
"""
import logging
import os
import subprocess

import numpy as np

from . import audio, cut, langs

log = logging.getLogger("partcut.feed")
FPS = 25
SR = 2000                 # decode rate for the silence scan
WIN = 0.25                # s
CAM_SILENT_DB = -80.0     # the camera's "no sound" is digital silence (-91..-180 dB)
MDB_SOUND_DB = -50.0
MIN_GAP = 1.0             # s


def _fr(t):
    return int(round(t * FPS))


def needs_stitch(row):
    o, pdur, fdur = row.get("delta_head"), row.get("part_duration"), row.get("full_duration")
    return o is not None and pdur and fdur and (o < -0.04 or o + pdur > fdur + 0.04)


def plan(row):
    """segments [{src, a, b}] (frames) for one constant offset o (recording time = part time + o)"""
    o, pdur, fdur = row["delta_head"], row["part_duration"], row["full_duration"]
    vdur = audio.duration(row["mdb_video"])
    if abs(vdur - pdur) > 0.5:
        raise RuntimeError("MDB video %.2f s, the part's audio %.2f s - not on one timeline" % (vdur, pdur))
    segs = []
    if o < -0.02:                                   # the part starts before the recording
        segs.append({"src": "mdb", "a": 0, "b": _fr(-o)})
    rec_a = max(0.0, o)
    rec_b = min(fdur, pdur + o)
    segs.append({"src": "rec", "a": _fr(rec_a), "b": _fr(rec_b)})
    if pdur + o > fdur + 0.02:                      # the part runs past the recording's end
        segs.append({"src": "mdb", "a": _fr(fdur - o), "b": _fr(pdur)})
    segs = [s for s in segs if s["b"] > s["a"]]
    total = sum(s["b"] - s["a"] for s in segs) / FPS
    if abs(total - pdur) > 0.25:
        raise RuntimeError("segments add up to %.2f s, the part is %.2f s" % (total, pdur))
    return segs


def _db(x):
    n = len(x) // int(WIN * SR)
    if n == 0:
        return np.zeros(0)
    w = x[: n * int(WIN * SR)].reshape(n, -1)
    return 20 * np.log10(np.sqrt((w.astype(np.float64) ** 2).mean(axis=1)) + 1e-9)


def _decode(path, stream=None):
    cmd = ["ffmpeg", "-nostdin", "-v", "error", "-i", path, "-map", stream or "0:a:0", "-ac", "1", "-ar", str(SR),
           "-f", "f32le", "-"]
    return np.frombuffer(subprocess.run(cmd, capture_output=True, check=True).stdout, np.float32)


def silent_spans(row):
    """[(a, b)] cut times where the camera (src track) is silent and the MDB part has sound"""
    out, lead = row["staging"], row.get("lead") or 0.0
    have = langs.cut_langs(out)
    src = next((i for i, l in have.items() if l == "src"), None)
    if src is None:
        return []
    cam = _db(_decode(out, "0:%d" % src))
    mdb = _db(_decode(row["media_path"]))
    k0 = int(round(lead / WIN))                     # cut window of part time 0
    mdb_segs = [(s["a"] / FPS, s["b"] / FPS) for s in _mdb_spans_in_cut(row)]
    gaps, cur = [], None
    for i in range(len(cam)):
        j = i - k0
        t = i * WIN
        gap = 0 <= j < len(mdb) and cam[i] < CAM_SILENT_DB and mdb[j] > MDB_SOUND_DB and \
            not any(a <= t < b for a, b in mdb_segs)
        if gap and cur is None:
            cur = t
        elif not gap and cur is not None:
            gaps.append((cur, t))
            cur = None
    if cur is not None:
        gaps.append((cur, len(cam) * WIN))
    # join gaps separated by short sound bursts (< 1 s), keep spans >= MIN_GAP
    merged = []
    for a, b in gaps:
        if merged and a - merged[-1][1] < 1.0:
            merged[-1] = (merged[-1][0], b)
        else:
            merged.append((a, b))
    return [(round(a, 2), round(b, 2)) for a, b in merged if b - a >= MIN_GAP]


def _mdb_spans_in_cut(row):
    """cut-time spans already taken from MDB by a stitch (as frames on the cut timeline)"""
    segs, res, t = row.get("segments") or [], [], 0
    if not segs or not isinstance(segs[0], dict):
        return []
    for s in segs:
        n = s["b"] - s["a"]
        if s["src"] == "mdb":
            res.append({"a": t, "b": t + n})
        t += n
    return res


def _original(row):
    """the language of the camera sound: mltrus_s_... -> rus, heb_s_/mlt_s_... -> heb"""
    m = __import__("re").match(r"^mlt([a-z]{3})_s_", row.get("full_name") or "")
    return m.group(1) if m else "heb"


# Camera sound much quieter than the MDB part's (Brazil congress 2012-05: 7 LU on average, ~20 dB in quiet
# stretches, yet peaks at -0.4 dB) - user 2026-12-27: "raise the Hebrew from the camera, better to use it".
# One fixed gain would clip, so: a slow gain that follows the speech level + a limiter.
QUIET_LU = 3.0
RAISE = "dynaudnorm=f=500:g=31:p=0.8:m=16:s=0,volume=3dB,alimiter=limit=0.84:level=false:attack=5:release=80"


def loudness(path, stream="0:a:0"):
    """integrated loudness (LUFS)"""
    err = subprocess.run(["ffmpeg", "-nostdin", "-hide_banner", "-i", path, "-map", stream, "-af", "ebur128", "-f",
                          "null", "-"], capture_output=True, text=True, errors="replace", check=True).stderr
    return float(__import__("re").findall(r"I:\s+(-?[\d.]+) LUFS", err)[-1])


def raise_level(row):
    """raise the src/original-language tracks when they are clearly quieter than the MDB part; before the
    translations are added, so that their spans filled from this track get the raised sound too"""
    out, ori = row["staging"], _original(row)
    have = langs.cut_langs(out)
    streams = sorted(have)
    targets = [i for i in streams if have[i] in ("src", ori)]
    if not targets:
        return
    cam, ref = loudness(out, "0:%d" % targets[0]), loudness(row["media_path"])
    if cam >= ref - QUIET_LU:
        return
    cmd = ["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", out, "-map", "0:v:0"]
    for n, i in enumerate(streams):
        cmd += ["-map", "0:%d" % i, "-metadata:s:a:%d" % n, "language=%s" % have[i]]
        cmd += ["-filter:a:%d" % n, RAISE, "-c:a:%d" % n, "aac", "-b:a:%d" % n, "192k", "-ar:a:%d" % n, "48000"] \
            if i in targets else ["-c:a:%d" % n, "copy"]
    tmp = out + ".raise.mp4"
    end = ["-c:v", "copy", "-map_metadata", "0", "-movflags", "+faststart", tmp]
    subprocess.run(cmd + end, check=True)
    over = loudness(tmp, "0:%d" % targets[0]) - ref
    if over > 1.0:                                  # not louder than the MDB part (2012-05-05 sadna-2: +6 LU)
        subprocess.run([c.replace(RAISE, "%s,volume=%.1fdB" % (RAISE, -over)) for c in cmd] + end, check=True)
    if abs(audio.duration(tmp) - audio.duration(out)) > 0.1:
        os.remove(tmp)
        raise RuntimeError("raising the camera sound changed the duration")
    os.replace(tmp, out)
    new = loudness(out, "0:%d" % targets[0])
    row.update(size=os.path.getsize(out), sha1=cut.sha1(out), cut_duration=round(audio.duration(out), 3),
               camera_raised=[cam, new, ref])
    log.info("  %s: camera sound raised %.1f -> %.1f LUFS (MDB part %.1f)", row["part_uid"], cam, new, ref)


def fill_silent(row, part):
    """put the MDB original-language audio into the src/original-language tracks where the camera is silent"""
    spans = silent_spans(row)
    row["camera_gaps"] = spans
    if not spans:
        return
    out, lead = row["staging"], row.get("lead") or 0.0
    have = langs.cut_langs(out)                      # {stream index: lang}
    ori = _original(row)
    streams = sorted(have)                           # audio stream indexes in order
    targets = [i for i in streams if have[i] in ("src", ori)]
    info = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a", "-show_entries",
                           "stream=index,channels,sample_rate", "-of", "csv=p=0", out],
                          capture_output=True, text=True, check=True).stdout.split()
    chs = {int(x.split(",")[0]): (int(x.split(",")[2]), int(x.split(",")[1])) for x in info}  # idx -> (ch, sr)
    G = "+".join("between(t,%.3f,%.3f)" % (a, b) for a, b in spans)
    fc, maps, codec = [], ["-map", "0:v:0"], []
    # the MDB file's t=0 is the cut's t=lead: shifted inside the filter (amix ignores an input -itsoffset -
    # seen 2011-01-28 KnCT3ygH: filled audio 0.775 s early, caught by the start-edge check)
    shift = ("adelay=%d:all=1," % round(lead * 1000)) if lead > 0.0005 else \
        ("atrim=start=%.3f,asetpts=PTS-STARTPTS," % -lead) if lead < -0.0005 else ""
    fc.append("[1:a:0]%sasplit=%d%s" % (shift, len(targets), "".join("[m%d]" % k for k in range(len(targets)))))
    k = 0
    for n, i in enumerate(streams):
        a = n                                         # output audio index
        if i in targets:
            ch, sr = chs[i]
            lay = "mono" if ch == 1 else "stereo"
            fc.append("[0:%d]volume='1-min(1,%s)':eval=frame[c%d]" % (i, G, k))
            fc.append("[m%d]aresample=%d,aformat=sample_fmts=fltp:sample_rates=%d:channel_layouts=%s,"
                      "volume='min(1,%s)':eval=frame[d%d]" % (k, sr, sr, lay, G, k))
            fc.append("[c%d][d%d]amix=inputs=2:normalize=0:duration=first[o%d]" % (k, k, k))
            maps += ["-map", "[o%d]" % k]
            codec += ["-c:a:%d" % a, "aac", "-b:a:%d" % a, "128k"]
            k += 1
        else:
            maps += ["-map", "0:%d" % i]
            codec += ["-c:a:%d" % a, "copy"]
        codec += ["-metadata:s:a:%d" % a, "language=%s" % have[i], "-metadata:s:a:%d" % a,
                  "handler_name=SoundHandler"]
    tmp = out + ".fill.mp4"
    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", out,
                    "-i", row["media_path"], "-filter_complex", ";".join(fc)] + maps + ["-c:v", "copy"] + codec +
                   ["-map_metadata", "0", "-movflags", "+faststart", tmp], check=True)
    if abs(audio.duration(tmp) - audio.duration(out)) > 0.1:
        os.remove(tmp)
        raise RuntimeError("camera-gap fill changed the duration")
    os.replace(tmp, out)
    row.update(size=os.path.getsize(out), sha1=cut.sha1(out), cut_duration=round(audio.duration(out), 3))
    total = sum(b - a for a, b in spans)
    row["warnings"] = [w for w in row.get("warnings") or [] if not w.startswith("camera sound missing")] + \
        ["camera sound missing %.1f s (%s) - %s/src taken from MDB %s there" % (
            total, ", ".join("%.1f-%.1f" % s for s in spans), ori, os.path.basename(row["media_path"]))]
    log.info("  %s: camera silent %s -> original-language audio from MDB", row["part_uid"], spans)
