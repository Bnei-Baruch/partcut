"""Parts whose published file has content the recording lacks (user, 2026-11-30: "we should stitch the missing
parts from the mdb files although its quality not good but we cant loose this content").

The HQ part = the recording's segments + the missing spans taken from the MDB part's own files: picture from the
Hebrew mp4 (320x240, enlarged), every audio track from the MDB file of its language (silence if there is none).

Segments: [{"src": "rec", "a": frame, "b": frame}  - recording frames (25 fps)
           {"src": "mdb", "a": frame, "b": frame}] - MDB part frames (part time * 25)

- plan(row, part): tail cases (the part runs past the recording's end) and one-gap cases (the part has a span the
  recording lacks: its offset into the recording goes BACK by that span's length)
- cut_mixed(row, segs, out): mlt_s, encoded like mpg.sh (as splice.cut_spliced)
- original._encode_cmd(..., segs) takes the same segments for mlt_o
"""
import logging
import os
import subprocess

from . import audio, config, cut, langs, mdb, splice

log = logging.getLogger("partcut.patch")
FPS = 25
LANG2 = {"heb": "he", "eng": "en", "rus": "ru", "spa": "es", "fre": "fr", "ita": "it", "ger": "de", "tur": "tr",
         "por": "pt", "ukr": "ua", "chn": "zh", "src": "he"}


def _fr(t):
    return int(round(t * FPS))


def heb_video(part_uid, lang="he"):
    """the part's Hebrew MDB mp4 (picture + Hebrew audio), downloaded once. lang: another language's mp4 (a
    non-Hebrew original, Berlin: the rus_o mp4 is on the same timeline as the part's Russian audio)"""
    u = mdb._get("/content_units/", query=part_uid)["data"][0]
    files = [f for f in mdb._get("/content_units/%d/files/" % u["id"])
             if f["language"] == lang and f["name"].endswith(".mp4") and f["type"] == "video"]
    if not files:
        raise RuntimeError("%s: no Hebrew mp4 in MDB to take the missing picture from" % part_uid)
    files.sort(key=lambda f: ("_1." in f["name"], f["name"]))
    f = files[0]
    d = os.path.join(config.CACHE, "mdbvid")
    os.makedirs(d, exist_ok=True)
    return mdb.download(f["uid"], os.path.join(d, "%s_%s" % (part_uid, f["name"]))), f["name"]


def plan(row):
    """-> segments for the part, or raise. Uses the MDB mp4 for all timing (the picture comes from it).
    Any mix of (rule 2026-12-01, seen 2010-09-25 9yYrT99q): a head the recording lacks (the part starts before
    it), spans the recording lacks (offset goes BACK), cut-outs (offset goes FORWARD, censored) and a tail past
    the recording's end."""
    if row.get("speed", 1.0) != 1.0:
        raise RuntimeError("speed-shifted part: stitching from the MDB file is not supported")
    from . import sources
    if sources.other_feed(row.get("full")):       # camera sound (Berlin): one offset, head/tail from MDB
        from . import feed
        return feed.plan(row)
    vid = row["mdb_video"]
    r = dict(row, media_path=vid, part_duration=audio.duration(vid))
    fs = audio.heb_stream(r["full"])
    pdur, fdur = r["part_duration"], row["full_duration"]
    m = splice.offset_map(r)
    if not m:
        raise RuntimeError("MDB video does not match the recording")
    segs = []
    cur_rec = m[0][1]                             # recording time of part time 0
    if cur_rec < -0.02:                           # the part starts before the recording: its head from MDB
        segs.append({"src": "mdb", "a": 0, "b": _fr(-cur_rec)})
        cur_rec = 0.0
    for (ta, oa), (tb, ob) in zip(m, m[1:]):
        if abs(ob - oa) < 0.1:
            continue
        _, a, b = splice._refine(r, ta, tb, oa, ob, fs)     # a: last part time on oa; b: first on ob
        if ob < oa:
            # the recording lacks a span: it runs on from rec(a) = a + oa and resumes at part time p2 + ob = a + oa
            p2 = a + oa - ob
            segs.append({"src": "rec", "a": _fr(cur_rec), "b": _fr(a + oa)})
            segs.append({"src": "mdb", "a": _fr(a), "b": _fr(p2)})
            cur_rec = a + oa
        else:
            # a cut-out (censored): the recording skips (ob - oa) s at part time t
            t = (a + b) / 2
            segs.append({"src": "rec", "a": _fr(cur_rec), "b": _fr(t + oa)})
            cur_rec = t + ob
    o_last = m[-1][1]
    end_rec = pdur + o_last
    if end_rec > fdur + 0.04:                     # the part runs past the recording's end
        segs.append({"src": "rec", "a": _fr(cur_rec), "b": _fr(fdur)})
        segs.append({"src": "mdb", "a": _fr(fdur - o_last), "b": _fr(pdur)})
    else:
        segs.append({"src": "rec", "a": _fr(cur_rec), "b": _fr(end_rec)})
    segs = [s for s in segs if s["b"] > s["a"]]
    if not any(s["src"] == "mdb" for s in segs):
        raise NothingMissing("nothing missing: the recording has the whole part")
    if not any(s["src"] == "rec" for s in segs):
        raise RuntimeError("no recording segment")
    total = sum(s["b"] - s["a"] for s in segs) / FPS
    if abs(total - pdur) > 0.25:
        raise RuntimeError("segments add up to %.2f s, the part is %.2f s" % (total, pdur))
    return segs


class NothingMissing(RuntimeError):
    pass


def lead_frames(segs):
    """MDB frames before the first recording segment (a head the recording lacks)"""
    n = 0
    for s in segs:
        if s["src"] == "rec":
            return n
        n += s["b"] - s["a"]
    return n


def lang_audio(part, tracks, row=None):
    """MDB audio file per mlt_s audio track language (None = silence there)"""
    trans = langs.unit_translations(part)
    out = {}
    from . import sources
    feed = row is not None and sources.other_feed(row.get("full"))
    m = __import__("re").match(r"^mlt([a-z]{3})_s_", (row or {}).get("full_name") or "")
    ori = m.group(1) if m else None
    for lang in tracks:
        if feed and lang in ("src", ori):          # the original language: the MDB original file (the part's audio)
            out[lang] = row["media_path"]
            continue
        if feed and lang == "heb" and trans.get("heb"):  # Hebrew is a translation there: its own MDB file
            out[lang] = langs.fetch(trans["heb"])
            continue
        if lang in ("heb", "src"):
            out[lang] = "heb"
            continue
        f = trans.get(lang)
        try:
            out[lang] = langs.fetch(f) if f else None
        except Exception as e:                    # listed but not downloadable
            log.info("  %s: %s audio not downloadable (%s) - silence in the patched span", part["uid"], lang, e)
            out[lang] = None
    return out


def _track_info(full):
    p = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a", "-show_entries",
                        "stream=channels,sample_rate:stream_tags=language", "-of", "json", full],
                       capture_output=True, text=True, check=True)
    import json
    return [(s.get("tags", {}).get("language", "und"), int(s["channels"]), int(s["sample_rate"]))
            for s in json.loads(p.stdout)["streams"]]


def cut_mixed(row, part, segs, out):
    """mlt_s = recording segments + MDB spans, encoded like mpg.sh. Returns the full's time of the first frame."""
    full, vid = row["full"], row["mdb_video"]
    tracks = _track_info(full)
    src_audio = lang_audio(part, [t[0] for t in tracks], row)
    rec = [s for s in segs if s["src"] == "rec"]
    k0 = cut.keyframe_at_or_before(full, max(0.0, rec[0]["a"] / FPS - 2))
    f0 = _fr(k0)
    w, h = (int(x) for x in subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                                            "stream=width,height", "-of", "csv=p=0", full],
                                           capture_output=True, text=True, check=True).stdout.strip().split(","))
    inputs = ["-ss", "%.3f" % k0, "-i", full, "-i", vid]
    extra = {}                                    # audio file -> input index
    for lang, f in src_audio.items():
        if f and f != "heb" and f not in extra:
            extra[f] = 2 + len(extra)
            inputs += ["-i", f]
    K, N = len(segs), len(tracks)
    nrec, nmdb = len(rec), K - len(rec)
    fc = ["[0:v:0]split=%d%s" % (nrec, "".join("[rv%d]" % i for i in range(nrec)))]
    fc.append("[1:v:0]split=%d%s" % (nmdb, "".join("[mv%d]" % i for i in range(nmdb))))
    for j in range(N):
        fc.append("[0:a:%d]asplit=%d%s" % (j, nrec, "".join("[ra%d_%d]" % (j, i) for i in range(nrec))))
    # MDB audio inputs: one split per (input, mdb segment, track using it)
    uses = {}
    for j, (lang, ch, sr) in enumerate(tracks):
        f = src_audio.get(lang)
        idx = 1 if f == "heb" else extra.get(f)
        if idx is not None:
            uses.setdefault(idx, []).append(j)
    for idx, js in uses.items():
        n = len(js) * nmdb
        fc.append("[%d:a:0]asplit=%d%s" % (idx, n, "".join("[ma%d_%d]" % (idx, i) for i in range(n))))
    use_ctr = {idx: 0 for idx in uses}
    order = []
    ri = mi = 0
    for i, s in enumerate(segs):
        a, b = s["a"], s["b"]
        if s["src"] == "rec":
            fc.append("[rv%d]trim=start_frame=%d:end_frame=%d,setpts=PTS-STARTPTS,setsar=1[v%d]" % (ri, a - f0, b - f0, i))
        else:
            fc.append("[mv%d]trim=start_frame=%d:end_frame=%d,setpts=PTS-STARTPTS,fps=25,"
                      "scale=%d:%d:flags=lanczos,setsar=1,format=yuv420p[v%d]" % (mi, a, b, w, h, i))
        order.append("[v%d]" % i)
        for j, (lang, ch, sr) in enumerate(tracks):
            fmt = "aresample=%d,aformat=sample_fmts=fltp:sample_rates=%d:channel_layouts=%s" % (
                sr, sr, "mono" if ch == 1 else "stereo")
            dur = (b - a) / FPS
            if s["src"] == "rec":
                fc.append("[ra%d_%d]atrim=start=%.3f:end=%.3f,asetpts=PTS-STARTPTS,%s[a%d_%d]"
                          % (j, ri, (a - f0) / FPS, (b - f0) / FPS, fmt, j, i))
            else:
                f = src_audio.get(lang)
                idx = 1 if f == "heb" else extra.get(f)
                if idx is None:
                    fc.append("anullsrc=r=%d:cl=%s,atrim=duration=%.3f,%s[a%d_%d]"
                              % (sr, "mono" if ch == 1 else "stereo", dur, fmt, j, i))
                else:
                    k = use_ctr[idx]
                    use_ctr[idx] += 1
                    fc.append("[ma%d_%d]atrim=start=%.3f:end=%.3f,asetpts=PTS-STARTPTS,apad,atrim=duration=%.3f,%s[a%d_%d]"
                              % (idx, k, a / FPS, b / FPS, dur, fmt, j, i))
            order.append("[a%d_%d]" % (j, i))
        if s["src"] == "rec":
            ri += 1
        else:
            mi += 1
    # unused MDB audio splits (a track whose language has no segment use) cannot dangle: all were used above
    fc.append("%sconcat=n=%d:v=1:a=%d[vo]%s" % ("".join(order), K, N, "".join("[ao%d]" % j for j in range(N))))
    maps, meta = ["-map", "[vo]"], []
    for j, (lang, ch, sr) in enumerate(tracks):
        maps += ["-map", "[ao%d]" % j]
        meta += ["-metadata:s:a:%d" % j, "language=" + lang, "-metadata:s:a:%d" % j, "handler_name=SoundHandler"]
    tmp = out + ".tmp.mp4"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    subprocess.run(["nice", "-n", "10", "ffmpeg", "-nostdin", "-v", "error", "-y"] + inputs +
                   ["-filter_complex", ";".join(fc)] + maps +
                   ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-flags", "+ildct+ilme", "-top", "1",
                    "-x264-params", "tff=1", "-r", "25", "-g", "25", "-c:a", "aac", "-b:a", "128k"] + meta +
                   ["-map_metadata", "-1", "-metadata", "network=mltcap", "-metadata", "comment=" + config.CUT_MARKER]
                   + cut._fix_args(full) + ["-movflags", "+faststart", tmp], check=True)
    os.replace(tmp, out)
    return (rec[0]["a"] - lead_frames(segs)) / FPS     # recording time of the cut's first frame (< 0: MDB head)


def splice_times(segs):
    """times in the cut where the source changes"""
    t, res = 0.0, []
    for s in segs[:-1]:
        t += (s["b"] - s["a"]) / FPS
        res.append(round(t, 3))
    return res


def describe(segs):
    return ["%s %.2f-%.2f" % (s["src"], s["a"] / FPS, s["b"] / FPS) for s in segs]
