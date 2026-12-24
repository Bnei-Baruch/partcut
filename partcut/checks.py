"""Gates that keep a broken file from being cut or published (added 2026-12-20).

1. staged_problems(path): every audio track of a staged mlt_s/mlt_o starts with the video (no track whose
   offset is only a start time), has channels, a sample rate and a known AAC profile. U66B8yoE (published
   2026-12-06): its French track started at 15.85 s (placed by -itsoffset); the HLS packager made a first
   segment with 0 channels and the player stopped. publish refuses a file with any problem.
2. hls_audio_problems(master_url): after publishing, the first segment of EVERY audio rendition is fetched
   and must decode as AAC with channels (the old check looked at the video segment only).
3. short_full(path): a converted full lesson clearly shorter than its original is not used for cutting.
   2011-10-14: an mpg.sh rerun stopped at 8:52 without an error and replaced the good 2:56:48 conversion.
"""
import glob
import json
import logging
import os
import re
import subprocess
import threading
import time
from urllib.parse import urljoin

import requests

from . import config

log = logging.getLogger("partcut.checks")

LATE_START = 0.05       # s an audio track may start after the video
SHORT_FULL = 60.0       # s a conversion may be shorter than its original


def _probe(path):
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries",
                        "stream=index,codec_type,codec_name,start_time,channels,sample_rate,profile,extradata_size"
                        ":stream_tags=language", "-of", "json", path], capture_output=True, text=True)
    if r.returncode:
        return None
    return json.loads(r.stdout or "{}").get("streams")


def staged_problems(path):
    """-> list of problems (empty = fine)"""
    st = _probe(path)
    if not st:
        return ["ffprobe failed on %s" % os.path.basename(path)]
    v = [float(x.get("start_time") or 0) for x in st if x["codec_type"] == "video"]
    if not v:
        return ["no video track"]
    out = []
    for k, x in enumerate(x for x in st if x["codec_type"] == "audio"):
        lang = (x.get("tags") or {}).get("language") or "a:%d" % k
        late = float(x.get("start_time") or 0) - v[0]
        if late > LATE_START:
            out.append("%s starts %.2f s after the video" % (lang, late))
        if not x.get("channels"):
            out.append("%s has no channels" % lang)
        if not int(x.get("sample_rate") or 0):
            out.append("%s has no sample rate" % lang)
        if x.get("codec_name") == "aac" and x.get("profile") in (None, "", "unknown"):
            out.append("%s AAC profile unknown" % lang)
    return out


def require_clean(*paths):
    """raise if any staged file has a problem (called right before anything is published)"""
    bad = ["%s: %s" % (os.path.basename(p), "; ".join(pr)) for p in paths for pr in [staged_problems(p)] if pr]
    if bad:
        raise RuntimeError("staged file check failed - " + " | ".join(bad))


def _seg_audio(data):
    tmp = "/tmp/partcut_aseg_%d_%d.ts" % (os.getpid(), threading.get_ident())
    with open(tmp, "wb") as f:
        f.write(data)
    try:
        r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a", "-show_entries",
                            "stream=codec_name,channels", "-of", "csv=p=0", tmp], capture_output=True, text=True)
        dec = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-i", tmp, "-map", "0:a:0", "-f", "null", "-"],
                             capture_output=True, text=True)
    finally:
        os.remove(tmp)
    errs = [l for l in dec.stderr.splitlines() if l.strip() and "non monotonically increasing dts" not in l]
    return r.stdout.strip(), dec.returncode == 0 and not errs


def hls_audio_problems(master_url, get=requests.get):
    """first segment of every audio rendition of an HLS master must decode as AAC with channels.
    -> (n_renditions, problems)"""
    m = get(master_url, timeout=30).text
    rends = re.findall(r'#EXT-X-MEDIA:TYPE=AUDIO[^\n]*', m)
    out = []
    for line in rends:
        name = (re.search(r'LANGUAGE="([^"]*)"', line) or re.search(r'NAME="([^"]*)"', line))
        name = name.group(1) if name else "?"
        if re.search(r'CHANNELS="0"', line):
            out.append("%s: CHANNELS=0 in master" % name)
        uri = re.search(r'URI="([^"]*)"', line)
        if not uri:
            continue
        idx_url = urljoin(master_url, uri.group(1))
        idx = get(idx_url, timeout=30).text
        seg = next((l for l in idx.splitlines() if l and not l.startswith("#")), None)
        if not seg:
            out.append("%s: no segment in its playlist" % name)
            continue
        info, decoded = _seg_audio(get(urljoin(idx_url, seg), timeout=60).content)
        tracks = [l.strip().strip(",").split(",") for l in info.splitlines() if l.strip().strip(",")]
        if not tracks or any(t[0] != "aac" or len(t) < 2 or t[1] in ("", "0") for t in tracks):
            out.append("%s: first segment %s" % (name, " ".join(",".join(t) for t in tracks) or "has no audio"))
        elif not decoded:
            out.append("%s: first segment does not decode" % name)
    return len(rends), out


# ---------------------------------------------------------------- full lessons

SETTLE = 120            # s since the last write below which a file may still be on its way into SOURCES
SETTLE_STEP = 5         # s between two looks at its size
SETTLE_MAX = 1800       # s to wait at most


def wait_settled(path, step=SETTLE_STEP, limit=SETTLE_MAX):
    """mpg.sh moves a conversion to another filesystem (a copy of minutes): seen half-copied, it has no moov and
    ffprobe fails (2012-03-10 full_erev stopped auto 2012-03 on 2026-12-23). A copy in progress has a fresh mtime
    and grows: wait until neither changes any more. Older files pass at once."""
    if time.time() - os.path.getmtime(path) > SETTLE:
        return
    end, last, said = time.time() + limit, None, False
    while time.time() < end:
        st = os.stat(path)
        now = (st.st_size, st.st_mtime)
        if now == last:
            return
        if last is not None and not said:
            log.info("%s is still being written, waiting", os.path.basename(path))
            said = True
        last = now
        time.sleep(step)
    raise RuntimeError("%s still changing after %d s" % (path, limit))

_LEN_CACHE = os.path.join(config.CACHE, "full_len.json")
_len_lock = threading.Lock()
_len = None
_reported = set()


def _duration(path):
    global _len
    with _len_lock:
        if _len is None:
            try:
                _len = json.load(open(_LEN_CACHE))
            except (OSError, ValueError):
                _len = {}
        key = "%s:%d" % (path, os.path.getsize(path))
        if key in _len:
            return _len[key]
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", path],
                       capture_output=True, text=True).stdout.strip()
    try:
        d = float(r)
    except ValueError:
        d = None
    with _len_lock:
        _len[key] = d
        tmp = _LEN_CACHE + ".tmp"
        with open(tmp, "w") as f:
            json.dump(_len, f)
        os.replace(tmp, _LEN_CACHE)
    return d


def original_of(full):
    """the original a converted full lesson was made from (mlt_s_X.mp4 <- */<year>/mlt_o_X.*), or None"""
    from . import sources
    base = os.path.basename(full)[:-4]
    if "_s_" not in base:
        return None
    o = base.replace("_s_", "_o_", 1)
    year = (re.search(r"_(\d{4})-\d{2}-\d{2}", base) or [None, ""])[1]
    for root in ("ShiurBoker", "Special", "Rawmaterial", "LT"):
        for ext in (".mpg", ".mp4", ".mov", ".mxf"):
            hits = glob.glob(os.path.join(sources.ORIGINAL_ROOT, root, year, o + ext))
            if hits:
                return hits[0]
    for name, new in getattr(sources, "RENAMED", {}).items():   # originals filed under a wrong date
        if os.path.splitext(new)[0] == o:
            return sources.renamed(name)
    return None


def short_full(full):
    """-> "x of y s" if the conversion is clearly shorter than its original, else None"""
    orig = original_of(full)
    if not orig or not os.path.exists(orig):
        return None
    ds, do = _duration(full), _duration(orig)
    if ds is None or do is None or ds >= do - SHORT_FULL:
        return None
    msg = "%.0f of %.0f s" % (ds, do)
    if full not in _reported:
        _reported.add(full)
        log.error("%s is shorter than its original %s (%s) - not used; reconvert it", os.path.basename(full),
                  os.path.basename(orig), msg)
        with open(os.path.join(config.REPORTS, "short_fulls.txt"), "a") as f:
            f.write("%s\t%s\t%s\t%s\n" % (time.strftime("%Y-%m-%d %H:%M:%S"), full, orig, msg))
    return msg
