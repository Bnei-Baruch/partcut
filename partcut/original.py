"""mlt_o video from the ORIGINAL recording (one GPU encode), instead of copying the converted mlt_s video.

The full-lesson conversion (mpg.sh/mp4.sh) does not trim, so the original and mlt_s_..._full share one
timeline. That is confirmed per lesson by audio correlation (offset cached). For each part:
  original [cut_start+offset, +cut_duration] -> yadif=1 (50p) -> 1080 (4:3 pillarboxed like mpg.sh)
  -> h264_qsv high 4500k g100 (the live fhd settings) ; audio copied from the staged mlt_o
and the result is checked against the part's mlt_s video (frame-level motion signature).
"""
import glob
import json
import logging
import os
import subprocess
import threading

import numpy as np
import requests

from . import audio, config

log = logging.getLogger("partcut.original")

ORIGINAL_ROOT = "/mnt/filer/original"
SOURCE_KV = config.WFDB_KV + "/source/kv"
CACHE = os.path.join(config.CACHE, "originals.json")
BITRATE = os.environ.get("PARTCUT_O_BITRATE", "4500K")


def _load():
    try:
        with open(CACHE) as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def _save(c):
    with open(CACHE + ".tmp", "w") as f:
        json.dump(c, f, indent=1)
    os.replace(CACHE + ".tmp", CACHE)


def find_original(full_path):
    """Original recording of a converted full lesson (WFDB first, then by name); its video master
    (vmaster.py: a better picture of the same event on the original's timeline) when one was built."""
    o = _find_original(full_path)
    if o:
        from . import vmaster
        if os.path.exists(vmaster.master_path(o)):
            return vmaster.master_path(o)
    return o


def _find_original(full_path):
    name = os.path.basename(full_path)[:-4]
    try:
        for r in requests.get(SOURCE_KV, params={"file_name": name}, timeout=30).json() or []:
            orig = ((r.get("source") or {}).get("parent") or {}).get("original_name")
            if orig:
                hits = glob.glob(os.path.join(ORIGINAL_ROOT, "*", "*", orig))
                if hits:
                    return hits[0]
    except (requests.RequestException, ValueError, IndexError):
        pass
    base = name.replace("_s_", "_o_", 1)
    from . import sources
    for wrong in sources.RENAMED:                          # an original used under another name (link)
        link = sources.renamed(wrong)
        if link and os.path.basename(link)[:-4] == base:
            return link
    for ext in (".mpg", ".mp4", ".mov", ".mxf"):
        # the same name may also be in Rawmaterial (another recording, 2012-07-05 n6): ShiurBoker / Special first
        hits = sorted(glob.glob(os.path.join(ORIGINAL_ROOT, "*", "*", base + ext)),
                      key=lambda p: ("/ShiurBoker/" not in p, "/Special/" not in p, p))
        if hits:
            return hits[0]
    return None


_TL_LOCK = threading.Lock()


def timeline(full_path):
    with _TL_LOCK:
        return _timeline(full_path)


def _timeline(full_path):
    """{'original', 'offset'}: original time = mlt_s time + offset. Cached per full lesson."""
    c = _load()
    if full_path in c:
        return c[full_path]
    orig = find_original(full_path)
    if not orig:
        c[full_path] = {"original": None}
        _save(c)
        return c[full_path]
    dur = audio.duration(full_path)
    heb = audio.heb_stream(full_path)
    offs, peaks = [], []
    for t in (min(300.0, dur * 0.1), dur * 0.5, max(0.0, dur - 300.0)):
        # needle from mlt_s, searched in the original's first audio track (+-10 s)
        hit, peak, _ = audio.locate(full_path, t, orig, t - 10, 20, 40, heb, "0:a:0")
        if hit is not None:
            offs.append(round(hit - t, 3))
            peaks.append(round(peak, 3))
    ok = len(offs) == 3 and min(peaks) >= config.XCORR_MIN_PEAK and max(offs) - min(offs) <= 0.1
    c[full_path] = {"original": orig, "offset": sorted(offs)[1] if ok else None, "offsets": offs, "peaks": peaks, "ok": ok}
    _save(c)
    log.info("timeline %s -> %s offsets %s peaks %s ok=%s", os.path.basename(full_path), orig, offs, peaks, ok)
    return c[full_path]


def _vfilter(orig):
    """Video profile for an original: SD -> native 576p50 square pixels (PAL); HD -> 1080p50 (fHD)."""
    p = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                        "stream=width,height,display_aspect_ratio,field_order", "-of", "json", orig],
                       capture_output=True, text=True, check=True)
    s = json.loads(p.stdout)["streams"][0]
    dar = s.get("display_aspect_ratio") or "%d:%d" % (s["width"], s["height"])
    w, h = (int(x) for x in dar.split(":"))
    sd = s["height"] <= 576
    # SD originals: enlarged to 1080 here with lanczos (sharper than the player's own scaling of 576p),
    # at 2500k - extra bitrate adds nothing visible for an SD source (tested). Label fHD (it is 1080).
    if abs(w / h - 16 / 9) < 0.05:
        scale = "scale=1920:1080:flags=lanczos"
    else:
        sw = int(round(1080 * w / h / 2)) * 2
        scale = "scale=%d:1080:flags=lanczos,pad=1920:1080:(ow-iw)/2:0" % sw
    # a progressive source (an MDB mp4 of a part with no recording): frames doubled, not deinterlaced -
    # yadif on progressive frames would halve the vertical detail
    deint = "fps=50" if s.get("field_order") == "progressive" else "yadif=1"
    return {"filter": "%s,%s,setsar=1" % (deint, scale), "quality": "fHD", "tag": "fhd", "handler": "1080p",
            "bitrate": os.environ.get("PARTCUT_SD_BITRATE", "2500K") if sd else BITRATE, "size": "1920x1080",
            "nhd_bitrate": "500K" if sd else "600K", "qualities": ["nHD", "fHD"]}


def motion_signature(path, start, length, fps=25):
    raw = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-ss", "%.3f" % start, "-t", "%.3f" % length, "-i", path,
                          "-map", "0:v:0", "-vf", "fps=%d,scale=64:36,format=gray" % fps, "-f", "rawvideo", "-"],
                         capture_output=True, check=True).stdout
    f = np.frombuffer(raw, np.uint8).reshape(-1, 36, 64).astype(np.float32)
    return np.abs(np.diff(f, axis=0)).mean(axis=(1, 2))


def sync_frames(a_path, b_path, start, length=60, b_shift=0.0):
    """Frame lag of b relative to a (at 25 fps) from motion signatures; (lag, corr).
    b_shift: b's timeline starts b_shift s later than a's (a's time t = b's time t - b_shift)."""
    a, b = motion_signature(a_path, start, length), motion_signature(b_path, start - b_shift, length)
    n = min(len(a), len(b))
    a, b = a[:n] - a[:n].mean(), b[:n] - b[:n].mean()
    best = (0, -1.0)
    for lag in range(-12, 13):
        x, y = (a[lag:], b[:n - lag]) if lag >= 0 else (a[:n + lag], b[-lag:])
        c = float(np.dot(x, y) / (np.linalg.norm(x) * np.linalg.norm(y) + 1e-9))
        if c > best[1]:
            best = (lag, round(c, 3))
    return best


def _frames_signature(path, start, length):
    """Motion signature per decoded frame (no fps filter: frame sequence only, timestamps ignored)."""
    raw = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-ss", "%.3f" % start, "-i", path,
                          "-frames:v", str(int(length * 25)), "-map", "0:v:0", "-vf", "scale=64:36,format=gray",
                          "-f", "rawvideo", "-"], capture_output=True, check=True).stdout
    f = np.frombuffer(raw, np.uint8).reshape(-1, 36, 64).astype(np.float32)
    return np.abs(np.diff(f, axis=0)).mean(axis=(1, 2))


def _lag(a, b, rng=25):
    n = min(len(a), len(b))
    a, b = a[:n] - a[:n].mean(), b[:n] - b[:n].mean()
    best = (0, -1.0)
    for lag in range(-rng, rng + 1):
        x, y = (a[lag:], b[:n - lag]) if lag >= 0 else (a[:n + lag], b[-lag:])
        c = float(np.dot(x, y) / (np.linalg.norm(x) * np.linalg.norm(y) + 1e-9))
        if c > best[1]:
            best = (lag, round(c, 3))
    return best


PREROLL = 5.0


def anchor_segment(row):
    """(part_time, rec_frames): where start_frame/calibrate measure the sync. Normally the part's start;
    a censored part whose first kept segment is shorter than 25 s (2010-09-18 IjfdD5Ze: cut at 12.9 s)
    uses its first segment of >= 25 s - every recording frame is placed by counting from the same seek
    point (frame a = nskip + a - segs[0][0]), so a sync found there holds for the whole part."""
    segs = row.get("segments")
    if not segs or isinstance(segs[0], dict) or segs[0][1] - segs[0][0] >= 25 * 25:
        return 0.0, 0
    pos = 0
    for a, b in segs:
        if b - a >= 25 * 25:
            if a - segs[0][0] > 300 * 25:
                break
            return pos / 25.0, a - segs[0][0]
        pos += b - a
    raise RuntimeError("censored part: no kept segment of 25 s within the first 5 min (calibration window)")


def start_frame(row, orig, start, at=(0.0, 0)):
    """(coarse_seek, N): seeking the original to coarse_seek and dropping N decoded frames lands exactly
    on the part's first frame. ffmpeg's -ss into MPEG-PS snaps to a nearby GOP, but a given -ss value
    always lands on the same frame, so we count frames from there instead of trusting timestamps.
    at=(part_time, rec_frames): match there instead of at the part's start (anchor_segment)."""
    coarse = max(0.0, start - PREROLL)
    sig_o = _frames_signature(orig, coarse, PREROLL + at[1] / 25.0 + 25)
    ref = _frames_signature(row["staging"], at[0], 15)
    # the part starts before the original's first frame (2010-09-25 9yYrT99q: a 0.96 s head stitched from MDB):
    # match from the part's frame where the original begins; N comes out negative (padding, as for plain cuts)
    k = int(round(-start * 25)) + 1 if start < 0 and not at[0] else 0
    ref = ref[k:]
    m = len(ref)
    best = (None, -1.0)
    for n in range(0, len(sig_o) - m):
        x = sig_o[n:n + m] - sig_o[n:n + m].mean()
        y = ref - ref.mean()
        c = float(np.dot(x, y) / (np.linalg.norm(x) * np.linalg.norm(y) + 1e-9))
        if c > best[1]:
            best = (n, c)
    if best[1] < 0.6:      # first guess only: calibration probes + the final sync check (both >= 0.6) confirm it
        raise RuntimeError("cannot locate the part's first frame in the original (corr %.2f)" % best[1])
    return coarse, best[0] - k - at[1], round(best[1], 3)


def head_trim_frames(row):
    """user 2026-12-11: the HQ file must not start before the MDB file. mlt_s is stream-copied from the keyframe
    at or before the part's start (GOP 1 s: 0-1 s early, row['lead']); mlt_o is re-encoded anyway, so it drops
    those frames and starts on the MDB start. Published parts keep their timeline ("leave the published ones")."""
    if row.get("registered"):
        return 0
    return max(0, int(round((row.get("lead") or 0.0) * 25)))


def _encode_cmd(orig, coarse, nskip, duration, out, segs=None, skip=0):
    """nskip < 0: the part starts before the original's first frame (the converted full lesson repeats
    the first frame there) -> pad with that many copies of the first frame.
    segs (censored parts): recording frames [(a, b)] kept; taken from the same decode by frame count
    (frame a of the recording = decoded frame nskip + a - segs[0][0])."""
    extra_in = []
    if segs and isinstance(segs[0], dict):
        # stitched part (patch.py): recording frames from the original + MDB spans (input 1, enlarged)
        from .patch import lead_frames
        lead = lead_frames(segs)                  # MDB head frames before the first recording frame
        if nskip + lead < 0:
            raise RuntimeError("stitched part: recording starts before the original - not supported")
        vid = segs[0].get("mdb_video") or next(s["mdb_video"] for s in segs if s.get("mdb_video"))
        extra_in = ["-i", vid]
        p = json.loads(subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                                       "stream=width,height,sample_aspect_ratio", "-of", "json", orig],
                                      capture_output=True, text=True, check=True).stdout)["streams"][0]
        sar = (p.get("sample_aspect_ratio") or "1:1").replace(":", "/")
        rec = [x for x in segs if x["src"] == "rec"]
        mdbs = [x for x in segs if x["src"] == "mdb"]
        r0 = rec[0]["a"]
        head = "[0:v:0]split=%d%s;" % (len(rec), "".join("[s%d]" % i for i in range(len(rec))))
        head += "[1:v:0]split=%d%s;" % (len(mdbs), "".join("[m%d]" % i for i in range(len(mdbs))))
        ri = mi = 0
        for i, x in enumerate(segs):
            if x["src"] == "rec":
                st = nskip + lead + x["a"] - r0
                head += "[s%d]trim=start_frame=%d:end_frame=%d,setpts=PTS-STARTPTS,setsar=%s,format=yuv420p[t%d];" % (
                    ri, st, st + x["b"] - x["a"], sar, i)
                ri += 1
            else:
                head += ("[m%d]trim=start_frame=%d:end_frame=%d,setpts=PTS-STARTPTS,fps=25,scale=%d:%d:flags=lanczos,"
                         "setsar=%s,format=yuv420p[t%d];") % (mi, x["a"], x["b"], p["width"], p["height"], sar, i)
                mi += 1
        head += "%sconcat=n=%d:v=1:a=0" % ("".join("[t%d]" % i for i in range(len(segs))), len(segs))
    elif segs:
        if nskip < 0:
            raise RuntimeError("censored part starting before the original - not supported")
        K = len(segs)
        head = "[0:v:0]split=%d%s;" % (K, "".join("[s%d]" % i for i in range(K)))
        for i, (a, b) in enumerate(segs):
            st = nskip + a - segs[0][0]
            head += "[s%d]trim=start_frame=%d:end_frame=%d,setpts=PTS-STARTPTS[t%d];" % (i, st, st + b - a, i)
        head += "%sconcat=n=%d:v=1:a=0" % ("".join("[t%d]" % i for i in range(K)), K)
    else:
        pre = "trim=start_frame=%d,setpts=PTS-STARTPTS" % nskip if nskip >= 0 else \
              "setpts=PTS-STARTPTS,tpad=start=%d:start_mode=clone" % -nskip
        head = "[0:v:0]" + pre
    if skip > 0:                                        # head trim (head_trim_frames), after splices/stitching
        head += ",trim=start_frame=%d,setpts=PTS-STARTPTS" % skip
    return ["nice", "-n", "10", "ffmpeg", "-nostdin", "-v", "error", "-y",
            "-init_hw_device", "qsv=hw", "-filter_hw_device", "hw",
            "-ss", "%.3f" % coarse, "-i", orig] + extra_in + [
            "-filter_complex", "%s,%s,hwupload=extra_hw_frames=64,format=qsv,split=2[v][n];"
            "[n]vpp_qsv=w=640:h=360[vn]" % (head, _vfilter(orig)["filter"]), "-t", "%.3f" % duration,
            # v:0 = fhd (1080), v:1 = nhd (360, scaled on the GPU - the site's default quality, needed by trim)
            "-map", "[v]", "-map", "[vn]", "-an", "-c:v", "h264_qsv", "-profile:v", "high",
            "-b:v:0", _vfilter(orig)["bitrate"], "-b:v:1", _vfilter(orig)["nhd_bitrate"], "-g", "100",
            "-movflags", "+faststart", out]


def calibrate(row, orig, coarse, nskip, at=(0.0, 0)):
    """Probe-encode 20 s with the real pipeline and correct nskip until the picture lines up with mlt_s.
    at: see start_frame (probe from recording frame segs[0][0] + at[1], compared at part time at[0])."""
    probe = row["o_staging"] + ".probe.mp4"
    env = dict(os.environ, LIBVA_MESSAGING_LEVEL="0")
    tried = {}                   # nskip -> (|lag|, -corr)
    try:
        for _ in range(4):
            if nskip in tried:       # oscillating between offsets one frame apart (e.g. -1/+1)
                break
            subprocess.run(_encode_cmd(orig, coarse, nskip + at[1], 20, probe), check=True, env=env)
            lag, corr = _lag(motion_signature(row["staging"], at[0] + 1, 15), motion_signature(probe, 1, 15))
            if corr < 0.6:      # same threshold as the final sync check (low-motion lessons score ~0.7)
                raise RuntimeError("probe does not match mlt_s (corr %.2f)" % corr)
            tried[nskip] = (abs(lag), -corr)
            if lag == 0:
                return nskip
            nskip -= lag
            if nskip + at[1] < -50:          # more than 2 s of padding would not be the first-frame case
                raise RuntimeError("calibration out of range")
        best = min(tried, key=lambda k: tried[k])
        if tried[best][0] <= 1:      # within the final sync check's tolerance (that check still runs)
            log.info("  %s: calibration settled at 1 frame (tried %s)", row["part_uid"], tried)
            row["calibration_note"] = "1-frame (oscillating %s)" % sorted(tried)
            return best
        raise RuntimeError("calibration did not converge (tried %s)" % tried)
    finally:
        if os.path.exists(probe):
            os.remove(probe)


def rebuild_o_video_from(row, src):
    """mlt_o video from a file on the part's own timeline (frommdb: the part's MDB video), sync-checked."""
    o = row["o_staging"]
    vid, mux = o + ".v.mp4", o + ".mux.mp4"
    prof = _vfilter(src)
    checks, _ = _encode_and_check(row, {"original": src}, 0.0, 0, None, vid, mux, o, prof)
    if [c for c in checks if abs(c[0]) > 1 or c[1] < 0.6]:
        raise RuntimeError("video from %s not in sync with mlt_s: %s" % (os.path.basename(src), checks))
    os.replace(mux, o)
    os.remove(vid)
    row["o_head_trim"] = row.pop("_head_trim_pending", 0.0)
    from . import cut
    row.update(o_video="mdb", o_quality=prof["quality"], o_qualities=prof["qualities"], o_size_px=prof["size"],
               o_video_sync=checks, o_size=os.path.getsize(o), o_sha1=cut.sha1(o), o_duration=round(audio.duration(o), 3))
    log.info("  %s: mlt_o video from %s sync %s", row["part_uid"], os.path.basename(src), checks)


def rebuild_o_video(row):
    """Replace the video of row['o_staging'] with a fresh encode from the original. Updates row."""
    if row.get("o_video_source"):                       # no recording: the part's own MDB video (frommdb)
        return rebuild_o_video_from(row, row["o_video_source"])
    tl = timeline(row["full"])
    if not tl.get("original") or not tl.get("ok"):
        raise RuntimeError("no aligned original for %s: %s" % (row["full_name"], tl))
    o = row["o_staging"]
    vid = o + ".v.mp4"
    at = anchor_segment(row)
    segs = row.get("segments")
    # inside the part's first stretch of the recording, part time t = recording time cut_start + t: uncut, or
    # stitched from the MDB file before it (2010-11-19 XDfwmiYz 1.3 s head, 2012-08-25 wufoPe07 10.6 s head),
    # also when later stretches follow a cut-out (2010-11-12 B8N5JU5A: every recording frame is counted from the
    # same seek point) - so an anchor anywhere inside that stretch places the whole part
    lead, limit = 0, 0.0
    if not segs:
        limit = row.get("cut_duration") or 0
    elif isinstance(segs[0], dict):
        from .patch import lead_frames
        lead = lead_frames(segs)
        r0 = next(x for x in segs if x["src"] == "rec")
        limit = (lead + r0["b"] - r0["a"]) / 25.0

    def later_anchor(why):
        """calibrate at a later point of the first recording stretch (after a stitched head of > 2 s, or past a
        still picture at the start - 2012-08 lesson preparations: a slide with music, corr ~0.2)"""
        first = lead / 25.0 + 2
        for t in sorted({max(first, x) for x in (5.0, 30.0, 60.0, 120.0, 180.0)}):
            if t + 25 > limit:          # probe 20 s + compare from t+1 for 15 s
                break
            try:
                a2 = (t, int(round(t * 25)))
                c, n, k = start_frame(row, tl["original"], row["cut_start"] + tl["offset"], a2)
                n2 = calibrate(row, tl["original"], c, n, a2)
                log.info("  %s: %s - anchored at %.1f s", row["part_uid"], why, t)
                return a2, c, n, k, n2
            except RuntimeError:
                continue
        raise RuntimeError("%s; no anchor in the first %.0f s of recording matched" % (why, limit))

    if lead > 50 and not at[1] and limit:
        # a stitched head longer than 2 s: the start is MDB picture, not the original's
        at, coarse, nskip, corr, nskip2 = later_anchor("stitched head of %.1f s" % (lead / 25.0))
    else:
        try:
            coarse, nskip, corr = start_frame(row, tl["original"], row["cut_start"] + tl["offset"], at)
            nskip2 = calibrate(row, tl["original"], coarse, nskip, at)
        except RuntimeError as e:
            if not ("first frame" in str(e) or "probe does not match" in str(e)) or not limit or at[1]:
                raise
            at, coarse, nskip, corr, nskip2 = later_anchor("still picture at the start")
    row["original_seek"] = {"coarse": coarse, "skip_frames": nskip2, "first_guess": nskip, "corr": corr}
    if at[1]:
        row["original_seek"]["anchor"] = list(at)
    segs = row.get("segments")
    if segs and isinstance(segs[0], dict):
        from .patch import lead_frames
        r0 = next(x for x in segs if x["src"] == "rec")
        # (calibrated at the part's start; anchored later inside the recording, the start does not matter -
        # the whole-part sync checks below still run)
        if not at[1] and (lead_frames(segs) > 50 or r0["b"] - r0["a"] < 25 * 25):
            raise RuntimeError("stitched part: no 25 s of recording at the start (calibration window)")
        segs = [dict(x, mdb_video=row["mdb_video"]) for x in segs]
    mux = o + ".mux.mp4"
    prof = _vfilter(tl["original"])
    for attempt in (1, 2):
        checks, raw = _encode_and_check(row, tl, coarse, nskip2, segs, vid, mux, o, prof)
        bad = [c for c in checks if abs(c[0]) > 1 or c[1] < 0.6]
        from . import sources
        if bad and sources.other_feed(row.get("full")) and all(c[0] == 0 for c in checks) and \
                min(c[1] for c in checks) >= 0.5 and max(c[1] for c in checks) >= 0.8:
            # Berlin 2011-01 (fixed camera, still hall): every check on the exact frame, one sure -> in sync
            log.info("  %s: sync checks all at lag 0 %s - accepted (still picture)", row["part_uid"], checks)
            bad = []
        if not bad:
            break
        os.remove(vid)
        os.remove(mux)
        # calibration measures only 15 s; on a near-still start it can settle on a wrong lag (2010-10-03 MlH4fVIM:
        # lag 1 for every nskip, corr 0.71) while the whole-part checks agree on one lag with high correlation
        # (+2 at 5 s and at 2505 s, corr 0.97/0.98) -> shift by that lag and encode once more
        sure = [c for c in raw if c[1] >= 0.9]
        lags = {c[0] for c in sure}
        if attempt == 1 and len(sure) >= 2 and len(lags) == 1 and 0 not in lags:
            L = lags.pop()
            log.info("  %s: all confident sync checks agree on lag %+d (%s) - nskip %d -> %d, encoding again",
                     row["part_uid"], L, raw, nskip2, nskip2 - L)
            nskip2 -= L
            row["original_seek"].update(skip_frames=nskip2, corrected_by_sync=L)
            continue
        raise RuntimeError("video from original not in sync with mlt_s: %s" % checks)
    os.replace(mux, o)
    os.remove(vid)
    row["o_head_trim"] = row.pop("_head_trim_pending", 0.0)
    from . import cut
    row.update(o_video="original", o_quality=prof["quality"], o_qualities=prof["qualities"], o_size_px=prof["size"], original=tl["original"], original_offset=tl["offset"], o_video_sync=checks,
               o_size=os.path.getsize(o), o_sha1=cut.sha1(o), o_duration=round(audio.duration(o), 3))
    log.info("  %s: mlt_o video from %s (offset %.3f) sync %s", row["part_uid"], os.path.basename(tl["original"]),
             tl["offset"], checks)


def trimmed_audio_args(path, trim):
    """ffmpeg args to cut `trim` s off the head of every audio track of `path` (the 2nd input): (input args,
    codec args). Re-encoded, not copied: a copied AAC cut by -ss keeps the cut samples behind an edit list, which
    ffmpeg honours but the HLS packaging does not - the audio then plays `trim` s late (2026-12-12, 2zri8fOu
    0.76 s)."""
    if trim <= 0.001:
        return [], []
    st = json.loads(subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a", "-show_entries",
                                    "stream=channels", "-of", "json", path],
                                   capture_output=True, text=True, check=True).stdout)["streams"]
    codec = ["-c:a", "aac"]
    for k, x in enumerate(st):
        codec += ["-b:a:%d" % k, "128k" if (x.get("channels") or 1) == 1 else "192k"]
    return ["-ss", "%.3f" % trim], codec


def _encode_and_check(row, tl, coarse, nskip2, segs, vid, mux, o, prof):
    """encode the video from the original, mux it with the part's audio, sync-check against mlt_s.
    -> (checks, raw): checks after one retry window per point, raw = the first window of each point"""
    skip = head_trim_frames(row) if tl.get("original") and row.get("o_video_source") is None else 0
    shift = skip / 25.0
    # the audio in `o` may already be trimmed (a video-only rebuild of a built mlt_o)
    a_trim = shift - (row.get("o_head_trim") or 0.0)
    if a_trim < -0.001:
        raise RuntimeError("mlt_o audio trimmed %.3f s, more than the head trim %.3f s" % (row.get("o_head_trim"), shift))
    cmd = _encode_cmd(tl["original"], coarse, nskip2, row["cut_duration"] - shift, vid, segs, skip=skip)
    subprocess.run(cmd, check=True, env=dict(os.environ, LIBVA_MESSAGING_LEVEL="0"))
    meta = ["-metadata:s:v:0", "language=" + prof["tag"], "-metadata:s:v:0", "handler_name=" + prof["handler"],
            "-metadata:s:v:1", "language=nhd", "-metadata:s:v:1", "handler_name=360p",
            "-metadata", "network=Bnei Baruch",
            "-metadata", "comment=" + (row.get("sid") or config.CUT_MARKER)]
    a_ss, a_codec = trimmed_audio_args(o, a_trim)
    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", vid] + a_ss + ["-i", o, "-map", "0:v:0", "-map", "0:v:1", "-map", "1:a",
                    "-c", "copy"] + a_codec + ["-map_metadata", "1"] + meta + ["-movflags", "+faststart", mux], check=True)
    # picture must line up with the part's mlt_s (same audio there) - check twice
    at = [5.0, max(5.0, row["cut_duration"] - 70)]
    if segs:                                # and on both sides of every splice
        from . import splice
        from . import patch
        for T in (patch.splice_times(segs) if isinstance(segs[0], dict) else splice.out_splice_times(segs)):
            at += [max(5.0, T - 62), T + 2]
    dur = row["cut_duration"]
    at = [t for t in at if t < dur - 5]                 # a stitched tail can end right after the splice
    checks, raw = [], []
    for t in at:
        c = sync_frames(row["staging"], mux, t, length=min(60, dur - t), b_shift=shift)
        raw.append(c)
        if abs(c[0]) > 1 or c[1] < 0.6:                 # a still picture has no motion to compare: one more window
            t2 = t - 90 if t - 90 >= 5 else t + 90
            if t2 < dur - 5:
                c2 = sync_frames(row["staging"], mux, t2, length=min(60, dur - t2), b_shift=shift)
                log.info("  %s: sync at %.1f s %s -> retried at %.1f s %s", row["part_uid"], t, c, t2, c2)
                c = max(c, c2, key=lambda x: (abs(x[0]) <= 1, x[1]))
        checks.append(c)
    row["_head_trim_pending"] = shift
    return checks, raw
