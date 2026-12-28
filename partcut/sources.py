"""Originals (ShiurBoker/Special) for parts that match no converted full lesson.

1. is_converted(): an original counts as converted if ANY of these has it
     - /backup/files/sources/<year>/**/mlt_s_<name>.mp4
     - WFDB source registry (WFDB_KV/source/kv?file_name=...), the mpg.sh dedup check
     - an MDB file named mlt_s_<name>
   If found, the existing conversion is used, never converted again.
2. find_part(): locate a part's audio in the unconverted originals. Coarse search on a 200 Hz
   log-energy envelope of the whole original (cached), confirmed by 8 kHz waveform correlation.
"""
import glob
import hashlib
import logging
import os
import subprocess

import numpy as np
import requests
from scipy.signal import fftconvolve

from . import audio, config, mdb

log = logging.getLogger("partcut.sources")

ORIGINAL_ROOT = "/mnt/filer/original"
FOLDERS = ("ShiurBoker", "Special")
EXTS = (".mpg", ".mp4")
SOURCE_KV = config.WFDB_KV + "/source/kv"
ENV_SR = 200
NEEDLE = 20.0


def converted_name(orig):
    base = os.path.splitext(os.path.basename(orig))[0]
    return base.replace("_o_", "_s_", 1)


def is_converted(orig):
    """Path of an existing conversion of `orig`, 'mdb:<name>' if only MDB knows it, or None."""
    name = converted_name(orig)
    year = name.split("_")[3][:4] if len(name.split("_")) > 3 else ""
    for p in glob.glob(os.path.join(config.SOURCES, year, "*", "*", name + ".mp4")):
        return p
    try:
        rec = requests.get(SOURCE_KV, params={"file_name": name}, timeout=30).json() or []
        for r in rec:
            f = ((r.get("source") or {}).get("converted") or {}).get("filename")
            if f and os.path.exists(f):
                return f
        if rec:
            return "wfdb:" + name
    except (requests.RequestException, ValueError):
        log.warning("WFDB source kv lookup failed for %s", name)
    try:
        files = mdb._get("/files/", query=name).get("data") or []
        if any(f["name"] in (name, name + ".mp4") for f in files):
            return "mdb:" + name
    except requests.RequestException:
        log.warning("MDB lookup failed for %s", name)
    return None


# originals whose name carries a wrong date: name -> the real recording date. They are used through a link
# named with the real date (cache/renamed), so the conversion (mpg.sh names it from the file name), the parts
# and every file name carry the real date.
WRONG_DATE = {
    "mlt_o_rav_2012-08-02_lesson_full.mpg": "2012-09-02",     # user 2026-12-06: "its actually 2-9-2012"
}


# originals used under another name, through a link in cache/renamed: real file name -> name to use
RENAMED = {n: __import__("re").sub(r"\d{4}-\d{2}-\d{2}", real, n, count=1) for n, real in WRONG_DATE.items()}
# Berlin congress 2011-01-28..30 (user 2026-12-10 "berlin is in scope, do it like kharkov"): Russian originals named
# rus_o_ (no "mlt"); only a0 carries sound (the Rav's Russian, L=R, other tracks silent). Named like Kharkov
# (mltrus_o_) so CONGRESS_ABROAD / mpg_ori.sh / FULL_ORI handle them. Top-level files only (the copies in
# 2011-01-28_lesson_congress/ are ignored).
for _d, _ns in (("2011-01-28", (1, 2, 3)), ("2011-01-29", (4, 5, 6)), ("2011-01-30", (7,))):
    for _n in _ns:
        RENAMED["rus_o_rav_%s_lesson_congress_n%d.mpg" % (_d, _n)] = "mltrus_o_rav_%s_lesson_congress_n%d.mpg" % (_d, _n)

# recordings whose sound is ANOTHER FEED than the MDB parts' audio (user 2026-12-10, Berlin: the parts' audio
# came from the translation-system recorder, the mpg has the camera sound - same speech, waveforms differ,
# peak ~0.4). The HQ part takes the camera sound; matching/verification use the loudness envelope (other_feed()).
OTHER_FEED = {converted_name(new) for old, new in RENAMED.items() if old.startswith("rus_o_rav_2011-01-")}
# Brazil congress 2012-05-04..06: Hebrew-only recordings with the camera sound (user 2026-12-27: use it, raised)
OTHER_FEED |= {"heb_s_rav_%s" % x for x in (
    "2012-05-04_lesson_congress_n1", "2012-05-05_lesson_congress_n2", "2012-05-05_lesson_congress_n3",
    "2012-05-05_lesson_congress_n4", "2012-05-05_rawmaterial_congress_sadna-2",
    "2012-05-05_rawmaterial_congress_sadna-3", "2012-05-06_lesson_congress_n5")}


def other_feed(path):
    return bool(path) and os.path.splitext(os.path.basename(path))[0] in OTHER_FEED


def renamed(name):
    """the link (name to use) for an original in RENAMED -> path, or None"""
    new = RENAMED.get(name)
    if not new:
        return None
    hits = glob.glob(os.path.join(ORIGINAL_ROOT, "*", name[name.find("20"):][:4], name))
    if not hits:
        return None
    d = os.path.join(config.CACHE, "renamed")
    os.makedirs(d, exist_ok=True)
    link = os.path.join(d, new)
    if not os.path.islink(link):
        os.symlink(hits[0], link)
    return link


def originals(date):
    """(unconverted, converted_paths) originals for `date` in ShiurBoker/Special."""
    y = date[:4]
    todo, done = [], []
    fixed = [x for x in (renamed(n) for n, new in RENAMED.items() if "_%s_" % date in new) if x]
    abroad = [x for x in fixed if CONGRESS_ABROAD.match(os.path.basename(x))]
    fixed = [x for x in fixed if x not in abroad]
    for folder in FOLDERS:
        for p in sorted(glob.glob(os.path.join(ORIGINAL_ROOT, folder, y, "*%s*" % date))) + \
                [x for x in fixed if folder == FOLDERS[0]]:
            if os.path.basename(p) in RENAMED:             # used through its link
                continue
            if not p.lower().endswith(EXTS) or not os.path.isfile(p):
                continue
            c = is_converted(p)
            if c is None:
                todo.append(p)
            elif os.path.exists(c):
                done.append(c)
            else:
                log.info("%s already converted (%s) but file not found locally", os.path.basename(p), c)
    # congress lessons and workshops of the Rav recorded abroad (user 2026-12-05 "lessons and workshops":
    # Kharkov 2012-08 mltrus_o_rav_..._lesson_congress_n1 / _rawmaterial_congress_sadna-1, Russian original)
    for folder in ("Rawmaterial", "LT"):
        for p in sorted(glob.glob(os.path.join(ORIGINAL_ROOT, folder, y, "*%s*" % date))) + \
                (abroad if folder == "Rawmaterial" else []):
            if not CONGRESS_ABROAD.match(os.path.basename(p)) or not p.lower().endswith(EXTS) or not os.path.isfile(p):
                continue
            c = is_converted(p)
            if c is None:
                todo.append(p)
            elif os.path.exists(c):
                done.append(c)
    return todo, done


CONGRESS_ABROAD = __import__("re").compile(r"^mlt([a-z]{3})_o_rav_\d{4}-\d{2}-\d{2}_(lesson|rawmaterial|program)_congress_(n\d|sadna)", __import__("re").I)


# congress lessons and workshops of the Rav with a Hebrew original (a0) in Rawmaterial (user 2026-12-27: convert these
# too): heb_o_rav_..._lesson_congress_n1 / mlt_o_rav_..._rawmaterial_congress_sadna-1. Used only for a part found in no
# ShiurBoker/Special original. Not here: norav, evenings, openings, presentations, and rus_o_ (a0 is Russian).
CONGRESS_RAW = __import__("re").compile(r"^(heb|mlt)_o_rav_\d{4}-\d{2}-\d{2}_"
                                        r"(lesson_congress_n\d+|rawmaterial_congress_(sadna|lesson)[_-]n?\d+)\.(mpg|mp4)$",
                                        __import__("re").I)


def convertible_congress(path):
    """a Rawmaterial recording that may be queued for conversion (all other Rawmaterial/LT hits are report-only)"""
    return "/Rawmaterial/" in path and bool(CONGRESS_RAW.match(os.path.basename(path)))


def original_language(orig):
    """3-letter original language of an original by its name: mltrus_o_... -> rus; mlt_o_... -> heb."""
    m = CONGRESS_ABROAD.match(os.path.basename(orig))
    return m.group(1).lower() if m else "heb"


def envelope_of(path):
    """Envelope of the first audio track of the whole file (cached; reading a 16 GB mpg is the slow part)."""
    st = os.stat(path)
    key = hashlib.sha1(("%s|%d" % (path, st.st_size)).encode()).hexdigest()[:12]
    cpath = os.path.join(config.CACHE, "env", "%s.%s.npy" % (os.path.basename(path), key))
    if os.path.exists(cpath):
        return np.load(cpath)
    os.makedirs(os.path.dirname(cpath), exist_ok=True)
    log.info("reading audio of %s", path)
    proc = subprocess.Popen(["nice", "-n", "19", "ffmpeg", "-nostdin", "-v", "error", "-i", path, "-map", "0:a:0",
                             "-ac", "1", "-ar", "8000", "-f", "f32le", "-"], stdout=subprocess.PIPE)
    hop, chunks, rest = 8000 // ENV_SR, [], np.zeros(0, np.float32)
    while True:
        buf = proc.stdout.read(8000 * 4 * 60)          # one minute at a time
        if not buf:
            break
        x = np.concatenate([rest, np.frombuffer(buf, np.float32)])
        n = len(x) // hop
        chunks.append(audio.envelope(x[: n * hop], 8000, ENV_SR))
        rest = x[n * hop:]
    proc.wait()
    env = np.concatenate(chunks) if chunks else np.zeros(0, np.float32)
    np.save(cpath, env)
    return env


def _score(env, ne):
    n = len(ne)
    a = (ne - ne.mean()).astype(np.float64)
    e = env.astype(np.float64)
    num = fftconvolve(e, a[::-1], mode="valid")
    c1 = np.concatenate([[0.0], np.cumsum(e)])
    c2 = np.concatenate([[0.0], np.cumsum(e * e)])
    ws = c1[n:] - c1[:-n]
    wv = (c2[n:] - c2[:-n]) - ws * ws / n
    return num / (np.sqrt(np.maximum(wv, 1e-12)) * np.linalg.norm(a))


def _top(score, k=5, sep=ENV_SR * 5):
    s, idx = score.copy(), []
    for _ in range(k):
        i = int(np.argmax(s))
        if s[i] <= -1:
            break
        idx.append(i)
        s[max(0, i - sep): i + sep] = -2
    return idx


def find_part(media, t0, orig_paths):
    """Locate part audio [t0, t0+20s] in the originals -> (path, time_in_original_of_t0, peak) or None.
    If the first needle is not found, a second one 60 s later is tried: the part may start a little before
    the recording (pre-roll not in the archive), so its first seconds exist in no original."""
    best = _find_needle(media, t0, orig_paths)
    if best is None and audio.duration(media) > t0 + 60 + NEEDLE + 5:
        best = _find_needle(media, t0 + 60, orig_paths)
        if best:
            best = (best[0], round(best[1] - 60, 3), best[2])
    return best


def _find_needle(media, t0, orig_paths):
    from . import amatch
    ne = audio.envelope(audio.pcm(media, t0, NEEDLE, 8000), 8000, ENV_SR)
    best = None
    for path in orig_paths:
        env = amatch.envelope_of(path, "0:a:0")     # gap-filled, like the full lessons
        if len(env) < len(ne):
            continue
        for i in _top(_score(env, ne)):
            t, peak, _ = audio.locate(media, t0, path, i / ENV_SR - 5, NEEDLE, NEEDLE + 10, None, "0:a:0")
            # real matches score 0.97+; 0.5 let through false positives (2016 hitkalelut n3, 0.50/0.51)
            if t is not None and peak >= 0.8 and (best is None or peak > best[2]):
                best = (path, round(t, 3), round(peak, 3))
    return best


OTHER_FOLDERS = ("Rawmaterial", "LT")
MEDIA_EXTS = (".mpg", ".mp4", ".mov", ".mxf", ".mts", ".avi", ".wmv")


def other_candidates(date, hint=""):
    """Recordings of `date` in Rawmaterial/LT (incl. date-named subfolders), best name match first.
    Report-only, except the Rav's congress recordings (convertible_congress)."""
    y = date[:4]
    found = set()
    for folder in OTHER_FOLDERS:
        base = os.path.join(ORIGINAL_ROOT, folder, y)
        for pat in ("*%s*" % date, "*%s*/*" % date):
            for p in glob.glob(os.path.join(base, pat)):
                if os.path.isfile(p) and p.lower().endswith(MEDIA_EXTS):
                    found.add(p)
    words = set(w for w in os.path.basename(hint).lower().replace("-", "_").split("_") if len(w) > 2)

    def score(p):
        name = os.path.basename(p).lower().replace("-", "_")
        return -sum(w in name for w in words)
    return sorted(found, key=lambda p: (score(p), p))
