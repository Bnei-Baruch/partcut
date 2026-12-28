"""partcut: cut HQ lesson parts out of converted full lessons.

  step 1:  python -m partcut.cli cut --dates 2010-01-01,2010-01-02
           python -m partcut.cli cut --year 2010 --limit 3
           -> staging files + reports/<run>.json/.csv   (no MDB writes)
  step 2:  python -m partcut.cli register --report reports/<run>.json [--uids a,b]
"""
import argparse
import numpy as np
import datetime
import csv
import glob
import json
import logging
import os
import re
import fcntl
import shutil
import requests
import threading
from concurrent.futures import ThreadPoolExecutor
import sys
import time

from . import amatch, audio, checks, config, cut, langs, lessons, mdb, outputs, sources
import subprocess

log = logging.getLogger("partcut")
STATE = os.path.join(config.CACHE, "state.json")


def setup_logging(run):
    os.makedirs(config.LOGDIR, exist_ok=True)
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    for h in (logging.FileHandler(os.path.join(config.LOGDIR, "parts_%s.log" % run)), logging.StreamHandler()):
        h.setFormatter(fmt)
        root.addHandler(h)
    logging.getLogger("faster_whisper").setLevel(logging.WARNING)


_SNAP = {}       # id(state dict) -> {uid: json of the row as loaded/last saved by this process}


def _dump(row):
    return json.dumps(row, sort_keys=True, ensure_ascii=False)


def load_state():
    try:
        with open(STATE) as f:
            state = json.load(f)
    except (OSError, ValueError):
        state = {}
    _SNAP[id(state)] = {u: _dump(r) for u, r in state.items()}
    return state


_STATE_LOCK = threading.Lock()


def save_state(state):
    """Write the state under a file lock, merged with what is on disk: entries written by another command
    (or worker) are kept, and a registration on disk is never lost. What is written and what is remembered as
    saved are the same frozen copy: a part another worker finishes during the write is left for its own save
    (until 2026-12-25 it was remembered as saved without being written, and the next save put the old row back:
    2012-03-28 e6ZGwI7U, 2012-03-15 AsAGithS and two more were verified but never published)."""
    with _STATE_LOCK, open(STATE + ".lock", "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        try:
            with open(STATE) as f:
                disk = json.load(f)
        except (OSError, ValueError):
            disk = {}
        snap = _SNAP.setdefault(id(state), {})
        for uid, d in disk.items():
            if uid not in state:
                state[uid] = d
            elif uid in snap and _dump(state[uid]) == snap[uid]:
                state[uid] = d          # not changed by this process: never write back a stale copy
            elif d.get("registered") and not state[uid].get("registered"):
                state[uid]["registered"], state[uid]["sid"] = d["registered"], d.get("sid")
        frozen = {u: json.loads(json.dumps(r, ensure_ascii=False)) for u, r in list(state.items())}
        with open(STATE + ".tmp", "w") as f:
            json.dump(frozen, f, ensure_ascii=False, indent=1)
        os.replace(STATE + ".tmp", STATE)
        _SNAP[id(state)] = {u: _dump(r) for u, r in frozen.items()}


def put_row(state, uid, row):
    """a worker thread's finished row into the shared state - never in the middle of another worker's save"""
    with _STATE_LOCK:
        state[uid] = row


def full_lessons(date, state=None):
    y, m, d = date.split("-")
    # our published cuts (copied into SOURCES); an unpublished part's name may equal its recording's when the
    # part is the whole recording (2010-11-18 jbYpfinx = mlt_s_rav_2010-11-18_lesson_parashat-ashavua_veishlah)
    pub = [r for r in (state or {}).values() if r.get("registered")]
    ours = {r.get("out_name") for r in pub} | {r.get("o_name") for r in pub}
    out = []
    for p in sorted(glob.glob(os.path.join(config.SOURCES, y, m, d, "*_s_*.mp4"))):   # mlt_s_, heb_s_, ...
        if os.path.basename(p)[:-4] in ours:
            continue
        checks.wait_settled(p)                  # a conversion may still be on its way here
        tags = audio.probe(p)["format"].get("tags") or {}
        if tags.get("comment") == config.CUT_MARKER:
            continue
        try:
            if checks.short_full(p):            # a conversion that stopped early (2011-10-14) is not cut from
                continue
        except Exception:
            log.exception("length check of %s failed", os.path.basename(p))
        out.append(p)
    return out


def hms(t):
    sign, t = ("-" if t < 0 else ""), int(round(abs(t)))
    return "%s%d:%02d:%02d" % (sign, t // 3600, t % 3600 // 60, t % 60)


# ------------------------------------------------------------------ locate

NEAR_DAYS = 3        # Shabbat/holiday parts can carry a date a few days off the recording
NEAR_MIN_PEAK = 0.8  # ... but a match on another day needs both ends found with real-match scores
NEAR_EDGE_PEAK = 0.95  # ... or, when one end lies at the recording's edge, the other end at least this


def near_dates(date, k=NEAR_DAYS):
    d0 = datetime.date.fromisoformat(date)
    return [(d0 + datetime.timedelta(days=i)).isoformat() for i in sorted(range(-k, k + 1), key=abs) if i]


class Full:
    def __init__(self, path):
        self.path, self.name = path, os.path.basename(path)
        self.duration = audio.duration(path)
        self.stream = audio.heb_stream(path)
        self._env = None

    @property
    def env(self):
        if self._env is None:
            self._env = amatch.envelope_of(self.path, self.stream)
        return self._env


def locate_part(row, part, fulls):
    """Audio matching (no transcription): see amatch.py."""
    media_list = mdb.media_candidates(part)
    if not media_list:
        row.update(status="no_media")
        return
    os.makedirs(os.path.join(config.CACHE, "parts"), exist_ok=True)
    cands = [(f.path, f.stream, f.env) for f in fulls]

    def use(media):
        ext = os.path.splitext(media["name"])[1].lower()
        mp = mdb.download(media["uid"], os.path.join(config.CACHE, "parts", media["uid"] + ext))
        d = audio.duration(mp)
        row.update(media_name=media["name"], media_uid=media["uid"], media_path=mp, part_duration=round(d, 3))
        return mp, d

    # the first file is usually enough; if it does not match, try the part's other Hebrew media of another
    # format (seen 2010-08-20: the 96k mp3 is a re-encode at another speed whose waveform barely correlates,
    # while the mp4 of the same part matches 0.99)
    tried, m, first_ok = set(), None, None
    for media in media_list:
        ext = os.path.splitext(media["name"])[1].lower()
        if ext in tried or len(tried) >= 3:
            continue
        tried.add(ext)
        try:
            mpath, pdur = use(media)
        except requests.HTTPError as e:          # e.g. a file MDB lists but the CDN no longer has (404)
            log.info("  %s: %s not downloadable (%s) - next file", part["uid"], media["name"], e)
            tried.discard(ext)
            continue
        first_ok = first_ok or media
        m = amatch.locate(mpath, pdur, cands)
        if not m:
            m = amatch.locate_speed(mpath, pdur, cands)      # old MDB files that run slightly slow/fast
        if not m:
            m = amatch.locate_speed_edited(mpath, pdur, cands)   # ... and were edited (cut-outs) as well
        if m:
            if media is not media_list[0]:
                log.info("  %s: matched with %s (preferred file %s did not match)", part["uid"], media["name"],
                         media_list[0]["name"])
            break
    if not m and first_ok is None:            # no file of the part can be downloaded (2010-11-16 qIyQhtOo: 400)
        row.update(status="no_media", reason="no MDB file of the part is downloadable")
        return
    if not m:
        mpath, pdur = use(first_ok)            # report with the preferred downloadable file
    if not m:
        row.update(status="no_match", reason="no full lesson on this date contains the part audio",
                   t0_head=amatch.anchors(mpath, pdur)[0])
        return
    f = next(x for x in fulls if x.path == m["full"])
    dh = m["delta_head"] if m["delta_head"] is not None else m["delta_tail"]
    dt = m["delta_tail"] if m["delta_tail"] is not None else m["delta_head"]
    start, end = dh, dt + pdur
    speed = m.get("speed", 1.0)
    row.update(full=f.path, full_name=f.name, full_duration=round(f.duration, 3), match="audio", speed=speed,
               delta_head=dh, delta_tail=dt, xcorr_head=[m["peak_head"], "wave", True],
               xcorr_tail=[m["peak_tail"], "wave", True], t0_head=m["t0_head"], t0_tail=m["t0_tail"],
               start=round(start, 3), end=round(end, 3), drift=round(dt - dh, 3))
    reasons, warnings = [], []
    if m["delta_head"] is None or m["delta_tail"] is None:
        warnings.append("only %s matched" % ("tail" if m["delta_head"] is None else "head"))
    if speed != 1.0:
        warnings.append("MDB part file runs at %.3f%% of the recording's speed (corrected)" % (100 * speed))
    if abs((dt - dh) - (speed - 1) * pdur) > config.MAX_HEAD_TAIL_DRIFT:
        reasons.append("not_continuous: head/tail offsets differ by %.1fs (part edited?)" % (dt - dh))
    # up to PREROLL_MAX s of the MDB part may lie outside the recording (e.g. a spliced pre-roll):
    # cut what the recording has and note it; more than that -> review (probably another recording)
    if start < -0.5:
        if start >= -config.PREROLL_MAX:
            warnings.append("MDB part starts %.1fs before the recording (not in the archive) - cut from the recording start" % -start)
        else:
            reasons.append("range outside full lesson (starts %.1fs before the recording)" % -start)
    if end > f.duration + 0.5:
        if end <= f.duration + config.PREROLL_MAX:
            warnings.append("MDB part ends %.1fs after the recording - cut at the recording end" % (end - f.duration))
        else:
            reasons.append("range outside full lesson (ends %.1fs after the recording)" % (end - f.duration))
    if sources.other_feed(f.path):
        warnings.append("camera sound: the MDB part audio is another recorder's (matched/verified by envelope)")
    row.update(status="review" if reasons else "ok", reason="; ".join(reasons), warnings=warnings)
    row["start"] = round(start, 3) if start >= -config.PREROLL_MAX else round(max(0.0, start), 3)
    row["end"] = round(min(f.duration, end), 3)
    log.info("  %s -> %s %s-%s peaks %.2f/%.2f %s", part["uid"], f.name, hms(row["start"]), hms(row["end"]),
             m["peak_head"], m["peak_tail"], row["status"])


def check_sequence(rows):
    """Timeline of the parts of one full lesson; overlaps and a wrong collection order are noted as warnings."""
    by_full = {}
    for r in rows:
        if r.get("status") in ("ok", "review") and r.get("full"):
            by_full.setdefault(r["full"], []).append(r)
    timelines = {}
    for full, rs in by_full.items():
        rs.sort(key=lambda r: r["start"])
        prev = None
        for r in rs:
            if prev is not None:
                if prev["end"] - r["start"] > config.ORDER_TOLERANCE and not mdb.fine_overlap(prev, r):
                    # user 2026-12-25 (2012-03-14 yF0spr7M / cnaMTPUy): an overlap is no problem, every part stays
                    # as it is in MDB - noted only; each part's own verification still decides
                    for x, other in ((prev, r), (r, prev)):
                        x.setdefault("warnings", []).append("overlaps %s" % other["part_uid"])
                pp, rp = prev.get("position"), r.get("position")
                if pp is not None and rp is not None and prev.get("collection") == r.get("collection") and rp < pp:
                    r.setdefault("warnings", []).append("out of collection order")
            prev = r
        tl, last = [], 0.0
        for r in rs:
            if r["start"] - last > 2:
                tl.append("gap %s" % hms(r["start"] - last))
            tl.append("%s[%s] %s-%s" % (r.get("position"), r["part_uid"], hms(r["start"]), hms(r["end"])))
            last = max(last, r["end"])
        fd = rs[0]["full_duration"]
        if fd - last > 2:
            tl.append("tail %s" % hms(fd - last))
        timelines[os.path.basename(full)] = " | ".join(tl)
    return timelines


# ------------------------------------------------------------------ missing full lessons

QUEUE = os.path.join(config.CACHE, "convert_queue.json")


def load_queue():
    try:
        with open(QUEUE) as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def save_queue(q):
    with open(QUEUE + ".tmp", "w") as f:
        json.dump(q, f, ensure_ascii=False, indent=1)
    os.replace(QUEUE + ".tmp", QUEUE)


_QUEUE_LOCK = threading.Lock()      # the background conversion and the date scan both write the queue


def queue_add(path, part_uid, date):
    """Queue `path` for conversion for `part_uid` (MDB date `date`): read-modify-write under the lock."""
    with _QUEUE_LOCK:
        q = load_queue()
        rec = re.search(r"\d{4}-\d{2}-\d{2}", os.path.basename(path))
        e = q.setdefault(path, {"date": rec.group(0) if rec else date, "parts": [], "status": "pending"})
        if part_uid not in e["parts"]:
            e["parts"].append(part_uid)
        e.setdefault("dates", [])
        if date not in e["dates"]:          # MDB date(s) of the parts: re-processed after the conversion
            e["dates"].append(date)
        save_queue(q)


def queue_set(path, **fields):
    with _QUEUE_LOCK:
        q = load_queue()
        q.setdefault(path, {}).update(fields)
        save_queue(q)


def pending_for(date):
    """Queued, not yet converted originals the parts of `date` wait for."""
    return [p for p, e in load_queue().items() if e.get("status") == "pending"
            and (e.get("date") == date or date in e.get("dates", []))]


def search_sources(date, rows, parts_by_uid):
    """Unmatched parts: find which unconverted ShiurBoker/Special original contains them."""
    lost = [r for r in rows if r.get("status") in ("no_match", "no_full")]
    if not lost:
        return
    todo, _ = sources.originals(date)
    near = [p for nd in near_dates(date) for p in sources.originals(nd)[0] if p not in todo]
    log.info("%d unmatched part(s); %d unconverted original(s) on the date, %d within +-%d days", len(lost),
             len(todo), len(near), NEAR_DAYS)
    todo = todo + near
    for r in lost:
        if not todo:
            r.update(status="no_source", reason="no unconverted original in ShiurBoker/Special within +-%d days" % NEAR_DAYS)
            continue
        try:
            if not r.get("media_path"):
                media = mdb.pick_media(parts_by_uid[r["part_uid"]])
                if not media:
                    r.update(status="no_media")
                    continue
                ext = os.path.splitext(media["name"])[1].lower()
                os.makedirs(os.path.join(config.CACHE, "parts"), exist_ok=True)
                r["media_path"] = mdb.download(media["uid"], os.path.join(config.CACHE, "parts", media["uid"] + ext))
                r["media_name"] = media["name"]
            hit = sources.find_part(r["media_path"], r.get("t0_head", 5.0), todo)
        except Exception as e:
            log.exception("source search %s failed", r["part_uid"])
            r.update(status="error", reason="source search: %s" % str(e)[:200])
            continue
        if hit:
            path, t, peak = hit
            r.update(status="needs_convert", original=path, original_peak=peak,
                     reason="part found in unconverted %s at %s (peak %.2f)" % (os.path.basename(path), hms(t), peak))
            queue_add(path, r["part_uid"], date)
        else:
            r.update(status="no_source", reason="not found in any unconverted ShiurBoker/Special original")
        log.info("  %s -> %s %s", r["part_uid"], r["status"], r.get("reason", ""))
    # parts still not found -> look in Rawmaterial / LT recordings of the same date (report-only, except congresses)
    for r in rows:
        if r.get("status") not in ("no_source", "no_match") or not r.get("media_path"):
            continue
        other = sources.other_candidates(date, r.get("media_name") or "")
        if not other:
            continue
        try:
            hit = sources.find_part(r["media_path"], r.get("t0_head", 5.0), other)
        except Exception as e:
            log.warning("  %s: other-folder search failed: %s", r["part_uid"], str(e)[:200])
            continue
        if hit:
            path, t, peak = hit
            if sources.convertible_congress(path):
                r.update(status="needs_convert", original=path, original_peak=peak,
                         reason="part found in unconverted Rawmaterial congress recording %s at %s (peak %.2f)"
                                % (os.path.basename(path), hms(t), peak))
                queue_add(path, r["part_uid"], date)
                log.info("  %s -> %s %s", r["part_uid"], r["status"], r["reason"])
                continue
            r.update(status="found_in_other", original=path, original_peak=peak,
                     reason="found in %s at %s (peak %.2f) - Rawmaterial/LT, not converted (report only)"
                            % (path.replace(sources.ORIGINAL_ROOT + "/", ""), hms(t), peak))
        else:
            r["reason"] = (r.get("reason", "") + "; also not in %d Rawmaterial/LT file(s)" % len(other)).strip("; ")
        log.info("  %s -> %s %s", r["part_uid"], r["status"], r.get("reason", ""))


def batch_busy():
    # a process running one of the scripts (argv[0] or [1] is the script), not a shell whose command text names it
    pat = re.compile(r"^(batch|mpg|mpg_ori|mp4|16mpg|man_mp4)\.sh$")
    for d in os.listdir("/proc"):
        if not d.isdigit():
            continue
        try:
            argv = open("/proc/%s/cmdline" % d, "rb").read().decode(errors="replace").split("\0")[:2]
        except OSError:
            continue
        if any(pat.match(os.path.basename(a)) for a in argv):
            return True
    return False


def cmd_convert(args, run):
    """Convert queued originals with the existing /opt/filer scripts, one at a time, then cut their parts."""
    q = load_queue()
    only = set(d.strip() for d in args.dates.split(",")) if args.dates else None
    pending = [p for p, e in q.items() if e["status"] == "pending"
               and (only is None or e["date"] in only or only & set(e.get("dates", [])))]
    log.info("%d original(s) queued for conversion", len(pending))
    state = load_state()
    for path in pending:
        e = q[path]
        if not convert_one(path):
            continue
        for pd in [e["date"]] + [x for x in e.get("dates", []) if x != e["date"]]:   # recording date + part dates
            rows, timelines = process_date(pd, state)
        write_report("%s_%s" % (run, e["date"]), [e["date"]], rows, timelines)


_SECRET_RX = [(re.compile(r"(Bearer\s+)[A-Za-z0-9._~+/=-]+"), r"\1<masked>"),
              (re.compile(r"\b((?:TKN|TOKEN|token|access_token|refresh_token|password|PASS|client_secret)"
                          r"[\"']?\s*[=:]\s*[\"']?)[^\s\"',}]+"), r"\1<masked>"),
              (re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+"), "<masked-jwt>")]


def mask_secrets(s):
    for rx, rep in _SECRET_RX:
        s = rx.sub(rep, s)
    return s


def convert_one(path, own=False):
    """Convert one queued original with the existing /opt/filer script (mpg.sh / mp4.sh / mpg_ori.sh), unchanged.
    `own`: called by the run's background converter - a conversion it started itself is not "another batch".
    -> True when the converted file exists."""
    existing = sources.is_converted(path)
    if existing:
        log.info("%s already converted (%s), skipping conversion", path, existing)
    else:
        while batch_busy():
            log.info("batch.sh/mpg.sh/mp4.sh running, waiting before converting %s", os.path.basename(path))
            time.sleep(600)
        script = "./mpg.sh" if path.lower().endswith(".mpg") else "./mp4.sh"
        env = None
        ori = sources.original_language(path)
        if ori != "heb":                  # original not in Hebrew: a0 = that language (mpg_ori.sh, not in the repo)
            script = "./mpg_ori.sh"
            env = dict(os.environ, ORI_LANG=ori, ORI_ISO={"rus": "ru", "eng": "en", "spa": "es"}.get(ori, ori[:2]))
        log.info("converting %s with %s%s%s", path, script, "" if ori == "heb" else " (original language %s)" % ori,
                 " (in the background)" if own else "")
        queue_set(path, status="converting", started=time.strftime("%Y-%m-%d %H:%M:%S"))
        from . import vmaster
        src = vmaster.master_path(path) if os.path.exists(vmaster.master_path(path)) else path
        if src != path:
            log.info("converting the video master %s (better picture, same audio)", src)
        # the scripts run with `set -x`: their trace shows the curl lines with the bearer token - mask it
        # before anything is written; in the background the output goes to its own log, not the run's log
        os.makedirs(os.path.join(config.REPORTS, "convert"), exist_ok=True)
        clog = os.path.join(config.REPORTS, "convert", os.path.basename(path) + ".log")
        with open(clog, "w") if own else open(os.devnull, "w") as fh:
            out = fh if own else sys.stdout
            p = subprocess.Popen([script, src], cwd="/opt/filer", env=env, stdout=subprocess.PIPE,
                                 stderr=subprocess.STDOUT, text=True, errors="replace")
            for line in p.stdout:
                out.write(mask_secrets(line))
                out.flush()
            rc = p.wait()
        existing = sources.is_converted(path)
        if rc != 0 or not existing or not os.path.exists(existing):
            queue_set(path, status="failed", rc=rc)
            log.error("conversion of %s failed (rc=%s, output=%s)", path, rc, existing)
            return False
        log.info("converted %s -> %s", os.path.basename(path), os.path.basename(existing))
    queue_set(path, status="converted", output=existing, finished=time.strftime("%Y-%m-%d %H:%M:%S"))
    return True


class Converter:
    """One conversion at a time in a background thread (the script is a subprocess; this thread only waits),
    so that the next date converts while the current one is cut, verified and encoded."""
    def __init__(self):
        self.thread, self.paths = None, []

    def start(self, paths):
        self.wait()
        self.paths = list(paths)
        if self.paths:
            self.thread = threading.Thread(target=lambda: [convert_one(p, own=True) for p in self.paths],
                                           name="convert", daemon=True)
            self.thread.start()

    def wait(self):
        if self.thread:
            self.thread.join()
        self.thread, self.paths = None, []


# ------------------------------------------------------------------ verify

def verify(row):
    """Compare the cut file with the MDB part file (audio offset, text, duration)."""
    out, mpath, pdur, lead = row["staging"], row["media_path"], row["part_duration"], row["lead"]
    ostream = audio.heb_stream(out)
    res = {}
    trim = max(0.0, -lead)          # MDB-part seconds before the recording start (not in the cut)
    speed = row.get("speed", 1.0)
    if speed != 1.0:
        return verify_speed(row, out, mpath, pdur, lead, ostream, speed, trim)
    # follow-full parts (the full was censored, not the part): the end sits `drift` s off in the cut
    shift = (row.get("drift") or 0.0) if row.get("follow_full") else 0.0
    for side, t0 in (("head", max(row["t0_head"], trim + 0.5)), ("tail", row["t0_tail"])):
        sh = shift if side == "tail" else 0.0
        t, peak, method = audio.locate(mpath, t0, out, t0 + lead + sh - 3, config.XCORR_LEN, config.XCORR_LEN + 6,
                                       None, ostream)
        res[side + "_offset"] = None if t is None else round(t - t0, 3)
        res[side + "_peak"] = round(peak, 3)
        res[side + "_method"] = method
    # Edges: the first/last seconds of the part, often a song or music with no speech.
    # Compared by waveform (works for music too). Near-silent windows can't be correlated.
    L = min(config.EDGE_CHECK_SEC, pdur / 2)
    for side, t0 in (("start_edge", trim + 0.5), ("end_edge", max(0.0, pdur - L - 0.5))):
        a = audio.pcm(mpath, t0, L, 8000)
        if len(a) == 0 or float((a ** 2).mean() ** 0.5) < config.EDGE_SILENT_RMS:
            res[side + "_offset"], res[side + "_peak"] = "silent", None
            continue
        sh = shift if side == "end_edge" else 0.0
        t, peak, method = audio.locate(mpath, t0, out, t0 + lead + sh - 3, L, L + 6, None, ostream)
        res[side + "_offset"] = None if t is None else round(t - t0, 3)
        res[side + "_peak"] = round(peak, 3)
        res[side + "_method"] = method
    res["dur_diff"] = round(row["cut_duration"] - (pdur + lead), 3)
    feed = sources.other_feed(row.get("full"))

    def low(side):     # waveform peak, or (other-feed recording) envelope peak
        if feed and res.get(side + "_method") == "env":
            # edges (applause, music: hall mic vs mixer differ most there): a lower envelope peak is enough
            # when the edge sits on the exact offset (+-0.1 s) - seen 2011-01-28 e8nZ7HeT end 0.739 at 0.87/0.88
            if side.endswith("_edge") and res[side + "_offset"] is not None and \
                    abs(res[side + "_offset"] - lead) <= 0.1:
                return res[side + "_peak"] < 0.6
            return res[side + "_peak"] < amatch.ENV_MIN_PEAK
        return res[side + "_peak"] < config.XCORR_MIN_PEAK
    fails = []
    for side in ("head", "tail"):
        o = res[side + "_offset"]
        if o is None or abs(o - lead) > 0.5 or low(side):
            fails.append("%s audio offset %s (peak %s)" % (side, o, res[side + "_peak"]))
    for side in ("start_edge", "end_edge"):
        o = res[side + "_offset"]
        if o == "silent":
            continue
        if o is None or abs(o - lead) > 0.5 or low(side):
            fails.append("%s audio offset %s (peak %s)" % (side, o, res[side + "_peak"]))
    if feed and "start_edge" in " ".join(fails):
        # the camera's sound may start some seconds after the part (2011-01-28 KnCT3ygH: digital silence for 12 s
        # where the MDB part, another recorder, has sound): check the start edge at the camera's first sound
        a = audio.pcm(out, max(0.0, trim + lead), 30.0, 8000, ostream)
        k = next((i for i in range(30) if len(a) >= (i + 1) * 8000 and
                  float(np.sqrt((a[i * 8000:(i + 1) * 8000] ** 2).mean())) > 10 ** (-60 / 20)), None)
        if k:
            t0 = trim + 0.5 + k
            t, peak, method = audio.locate(mpath, t0, out, t0 + lead - 3, L, L + 6, None, ostream)
            if t is not None and abs(t - t0 - lead) <= 0.1 and peak >= amatch.ENV_MIN_PEAK:
                fails = [f for f in fails if not f.startswith("start_edge")]
                res["start_edge_offset"], res["start_edge_peak"] = round(t - t0, 3), round(peak, 3)
                res["camera_sound_late"] = k
                row["warnings"] = [w for w in row.get("warnings") or [] if not w.startswith("camera sound starts")] + \
                    ["camera sound starts %d s into the part (the MDB part's recorder has sound there)" % k]
    if feed:
        # the sound is another feed than the part's: the whole timeline is checked too - 9 points through the
        # part, the envelope must sit at the same offset (+-0.1 s) at >= 6 of them (some stretches - hall
        # questions, music - are not on the camera sound)
        pts = []
        for k in range(1, 10):
            t0 = trim + (pdur - trim - config.XCORR_LEN) * k / 10.0
            t, peak, method = audio.locate(mpath, t0, out, t0 + lead - 3, config.XCORR_LEN, config.XCORR_LEN + 6,
                                           None, ostream)
            pts.append(t is not None and abs(t - t0 - lead) <= 0.1 and
                       peak >= (config.XCORR_MIN_PEAK if method == "wave" else amatch.ENV_MIN_PEAK))
        res["feed_points"] = "%d/9" % sum(pts)
        if sum(pts) < 6:
            fails.append("other-feed sound: only %d/9 points on the offset" % sum(pts))
    if abs(res["dur_diff"]) > config.VERIFY_MAX_DUR_DIFF:
        fails.append("duration diff %.2fs" % res["dur_diff"])
    res["verify_fail"] = "; ".join(fails)
    return res, not fails


def verify_speed(row, out, mpath, pdur, lead, ostream, speed, trim):
    """verify() for speed-shifted MDB parts: part time t <-> cut time lead + speed * t."""
    res, fails = {}, []
    L = min(config.EDGE_CHECK_SEC, pdur / 2)
    checks = (("head", max(row["t0_head"], trim / speed + 0.5)), ("tail", row["t0_tail"]),
              ("start_edge", trim / speed + 0.5), ("end_edge", max(0.0, pdur - amatch.NEEDLE - 0.5)))
    for side, t0 in checks:
        est = lead + speed * t0
        t, pk = amatch.confirm_speed(mpath, t0, out, ostream, est, speed, window=6.0)
        res[side + "_offset"] = None if t is None else round(t - speed * t0, 3)
        res[side + "_peak"] = pk
        o = res[side + "_offset"]
        if o is None or abs(o - lead) > 0.5 or pk < config.XCORR_MIN_PEAK:
            fails.append("%s audio offset %s (peak %s)" % (side, o, pk))
    res["dur_diff"] = round(row["cut_duration"] - (speed * pdur + lead), 3)
    if abs(res["dur_diff"]) > config.VERIFY_MAX_DUR_DIFF:
        fails.append("duration diff %.2fs" % res["dur_diff"])
    res["verify_fail"] = "; ".join(fails)
    return res, not fails


# ------------------------------------------------------------------ step 1

# match results and identity survive a re-cut; everything derived from the cut file is rebuilt
RECUT_KEEP = {"date", "part_id", "part_uid", "title", "collection", "position", "media_name", "media_uid",
              "media_path", "part_duration", "full", "full_name", "full_duration", "head_vote", "tail_vote",
              "delta_head", "delta_tail", "xcorr_head", "xcorr_tail", "start", "end", "drift", "t0_head", "t0_tail",
              "status", "reason", "warnings", "out_name", "sid", "registered", "speed", "match"}


def refresh_state(state):
    """Take rows other commands (e.g. the conversion step, a parallel cut) wrote to disk since we loaded them,
    for every row this process has not changed itself."""
    disk = load_state()
    snap = _SNAP.setdefault(id(state), {})
    for uid, d in disk.items():
        if uid not in state or (uid in snap and _dump(state[uid]) == snap[uid]):
            state[uid] = d
            snap[uid] = _dump(d)


OWN_FIRST_PEAK = 0.8        # what search_sources accepts too (find_part); 96k mp3 re-encodes score 0.85-0.88
                            # (2011-01-03 Na42voU2 / IZF02ID0); the converted lesson is matched + verified after


def own_original_first(row, part, date, own_todo):
    """Before the slow search in the converted lessons of +-NEAR_DAYS days: is the part in an unconverted original
    of its own date? (2010-12: every part of every date that needed a conversion was there, peak 1.00, while the
    nearby-day search took 12-18 min per date.) A sure hit -> needs_convert + queued. -> True on a hit.
    `own_todo` is a list shared over the date's parts: [] = not looked up yet, [None] = none on the date."""
    if not own_todo:
        own_todo.extend(sources.originals(date)[0] or [None])
    todo = [p for p in own_todo if p]
    if not todo:
        return False
    try:
        if not row.get("media_path"):
            media = mdb.pick_media(part)
            if not media:
                return False                 # search_sources marks it no_media, as before
            ext = os.path.splitext(media["name"])[1].lower()
            os.makedirs(os.path.join(config.CACHE, "parts"), exist_ok=True)
            row["media_path"] = mdb.download(media["uid"], os.path.join(config.CACHE, "parts", media["uid"] + ext))
            row["media_name"] = media["name"]
        hit = sources.find_part(row["media_path"], row.get("t0_head", 5.0), todo)
    except Exception as e:
        log.warning("  %s: own-original check failed (%s) - searching as before", part["uid"], str(e)[:200])
        return False
    if not hit or hit[2] < OWN_FIRST_PEAK:
        return False
    path, t, peak = hit
    for k in ("full", "full_name", "full_duration", "start", "end", "delta_head", "delta_tail",
              "xcorr_head", "xcorr_tail", "drift", "match", "speed", "warnings"):
        row.pop(k, None)
    row.update(status="needs_convert", original=path, original_peak=peak,
               reason="part found in unconverted %s at %s (peak %.2f)" % (os.path.basename(path), hms(t), peak))
    queue_add(path, row["part_uid"], date)
    log.info("  %s -> needs_convert (own date first) %s", row["part_uid"], row["reason"])
    return True


def process_date(date, state, build=True):
    """Match (and queue missing conversions) for the parts of `date`; with build=False stop there (the run scans
    the next date this way while the current date's lesson converts in the background)."""
    refresh_state(state)
    log.info("=== %s", date)
    y, m, d = date.split("-")
    parts = mdb.list_parts(date)
    fulls = [Full(p) for p in full_lessons(date, state)]
    log.info("%d full lesson(s): %s; %d part unit(s)", len(fulls), [f.name for f in fulls], len(parts))
    rows, used = [], set()
    secure = {p["uid"] for p in parts if p.get("secure")}    # marked sensitive: hold no span of a recording
    near_fulls = None
    own_todo = []           # filled on first need: the date's own unconverted originals
    for part in parts:
        row = {"date": date, "part_id": part["id"], "part_uid": part["uid"], "title": part["title"],
               "collection": part["collection"], "position": part["position"], "verified": False}
        rows.append(row)
        prev = state.get(part["uid"])
        if prev and prev.get("censored"):       # user-confirmed censorship: cut like the published part (splice)
            row["censored"] = True
        if prev and prev.get("follow_full"):    # the full was censored, the old part not: cut by the full
            row["follow_full"] = True
        if prev and prev.get("stitch"):         # content the recording lacks: stitched in from the MDB files
            row["stitch"] = True
        if prev and prev.get("auto_edit"):      # marked by auto_edits(), not by the user
            row["auto_edit"] = prev["auto_edit"]
            row["auto_edit_version"] = prev.get("auto_edit_version")
        for k in ("edit_head", "edit_speed"):   # from the whole-part map (auto_edits): start, speed
            if prev and prev.get(k) is not None:
                row[k] = prev[k]
        if prev and prev.get("recut") and prev.get("start") is not None and prev.get("full"):
            # re-cut with the existing match (in/out unchanged); keep registration info
            keep = {k: v for k, v in prev.items() if k in RECUT_KEEP}
            row.update(keep)
            row.pop("reason", None)            # the new cut is judged afresh
            row["recut_done"] = True
            if row.get("out_name"):
                used.add(row["out_name"])
            continue
        if prev and prev.get("registered") and not prev.get("recut"):
            # already published: never re-cut here (its staging is cleaned after publishing); fixes go through
            # recut + register --replace-o/--replace-both
            row.update(prev)
            used.add(prev.get("out_name"))
            continue
        def _full_replaced(p):
            # the full's mtime when this cut was made (full_mtime), else the time the cut was checked
            # (the staging file's own mtime changes when register remuxes it)
            mt = os.path.getmtime(p["full"])
            if p.get("full_mtime") is not None:
                return abs(mt - p["full_mtime"]) > 1
            try:
                return mt > datetime.datetime.strptime(p.get("last_checked") or "", "%Y-%m-%d %H:%M:%S").timestamp()
            except ValueError:
                return False
        if prev and not prev.get("registered") and prev.get("full") and os.path.exists(prev.get("staging", "")) \
                and os.path.exists(prev["full"]) and _full_replaced(prev):
            # the full lesson file was replaced after this cut (2012-08-16 n0, new picture): match and cut afresh
            log.info("part %s: %s is newer than its cut - cutting again", part["uid"], os.path.basename(prev["full"]))
            for k in ("staging", "o_staging"):
                if prev.get(k) and os.path.exists(prev[k]):
                    os.remove(prev[k])
            prev = None
        if prev and prev.get("verified") and os.path.exists(prev.get("staging", "")):
            row.update(prev)
            row["status"] = prev.get("status", "ok")
            if row.get("full_mtime") is None and os.path.exists(row.get("full") or ""):
                row["full_mtime"] = os.path.getmtime(row["full"])
            used.add(prev["out_name"])
            if "end_edge_offset" not in prev:
                res, ok = verify(row)
                row.update(res)
                row["verified"] = ok and row["status"] == "ok"
                state[part["uid"]] = row
                save_state(state)
                log.info("re-verified %s with edge check: verified=%s start_edge=%s/%s end_edge=%s/%s %s",
                         part["uid"], row["verified"], res["start_edge_offset"], res["start_edge_peak"],
                         res["end_edge_offset"], res["end_edge_peak"], res["verify_fail"])
            else:
                log.info("part %s already cut+verified -> %s", part["uid"], prev["staging"])
            if not build:
                continue
            try:
                if "added_langs" not in row:
                    langs.add_missing(row, part)
                if not row.get("outputs_built"):
                    outputs.build(row, part)
            except Exception as e:
                log.exception("langs/outputs %s failed", part["uid"])
                row.update(verified=False, status="error", reason=str(e)[:300])
            state[part["uid"]] = row
            save_state(state)
            continue
        if prev and prev.get("status") == "no_recording":      # confirmed by the user: no recording exists
            row.update(prev)
            continue
        if mdb.is_nonlesson(part):
            row.update(status="skip_nonlesson", reason="not a lesson (promo/clip/report/story) - out of scope")
            continue
        if mdb.is_norav(part):
            row.update(status="skip_norav", reason="part without the Rav - out of scope")
            continue
        if part.get("secure"):
            # user 2026-12-10: duplicate iWwJRpLR marked sensitive -> "make only the other one"
            row.update(status="skip_secure", reason="marked sensitive (secure) in MDB - not published")
            continue
        if mdb.has_hq_file(part):
            row.update(status="skip_has_hq")
            continue
        if prev and prev.get("status") == "needs_convert" and prev.get("original") \
                and (prev.get("original_peak") or 0) >= 0.9 and not sources.is_converted(prev["original"]):
            # already found in an original that is still waiting for its conversion: the converted recordings
            # cannot hold it (2012-08-17: 12 parts x 5 min of speed/edit searches after every conversion)
            row.update({k: prev[k] for k in ("status", "reason", "original", "original_peak", "media_path",
                                             "media_name", "media_uid", "part_duration", "t0_head") if k in prev})
            continue
        try:
            if fulls:
                locate_part(row, part, fulls)
            if (not fulls or row.get("status") == "no_match") and own_original_first(row, part, date, own_todo):
                pass        # found in the date's own unconverted original: queued, no nearby-day search needed
            elif not fulls or row.get("status") == "no_match":
                # Shabbat/holiday lessons: kabbalahmedia may date them on another day than the recording
                if near_fulls is None:
                    near_fulls = [Full(p) for nd in near_dates(date) for p in full_lessons(nd, state)]
                if near_fulls:
                    row.pop("status", None); row.pop("reason", None)
                    locate_part(row, part, near_fulls)
                    if row.get("full") and row.get("status") != "no_match":
                        # another day's recording: strong evidence only (seen: a shared opening melody matched
                        # 0.58/0.00 at the start of the next day's lesson, where that day's own part is)
                        ph = (row.get("xcorr_head") or [0])[0] or 0
                        pt = (row.get("xcorr_tail") or [0])[0] or 0
                        taken = [r2 for r2 in state.values() if r2.get("full") == row["full"] and
                                 r2.get("part_uid") != row["part_uid"] and r2.get("start") is not None and
                                 r2.get("part_uid") not in secure and r2.get("status") != "skip_secure" and
                                 r2["start"] < row["end"] - 5 and row["start"] < r2["end"] - 5 and
                                 not mdb.fine_overlap(row, r2)]     # a duplicate is fine
                        # an end lying at the very edge of the recording (part starts/ends a few s outside
                        # it, as seen 2010-08-14) has no real peak: the other end must then be certain
                        edge_h = -config.PREROLL_MAX <= row["start"] <= 0.5
                        edge_t = row["end"] >= row["full_duration"] - 0.5
                        weak = [x for x, e in ((ph, edge_h), (pt, edge_t)) if x < NEAR_MIN_PEAK and not e]
                        # one end certain and the span free: an edited part (cut-out at the other end) - the
                        # verification / auto_edits() decide on it (2010-09-25 9yYrT99q: peaks 0.00/1.00)
                        one_sure = max(ph, pt) >= 0.98 and not taken
                        if sources.other_feed(row["full"]):     # envelope peaks (Berlin): both ends found
                            one_sure = min(ph, pt) >= amatch.ENV_MIN_PEAK and not taken
                        if (not one_sure and (weak or max(ph, pt) < NEAR_EDGE_PEAK
                                              or min(ph, pt) < NEAR_MIN_PEAK and edge_h and edge_t) or taken):
                            log.info("  %s: nearby-day candidate in %s rejected (peaks %.2f/%.2f%s)", part["uid"],
                                     row["full_name"], ph, pt,
                                     "; overlaps %s" % [t["part_uid"] for t in taken] if taken else "")
                            for k in ("full", "full_name", "full_duration", "start", "end", "delta_head", "delta_tail",
                                      "xcorr_head", "xcorr_tail", "drift", "match", "speed"):
                                row.pop(k, None)
                            row["status"] = "no_match"
                    if row.get("full") and row.get("status") != "no_match":
                        rec = re.search(r"\d{4}-\d{2}-\d{2}", os.path.basename(row["full"]))
                        row["date_shift"] = {"mdb_date": date, "recording_date": rec.group(0) if rec else None}
                        log.info("  %s: found in %s (date shift %s -> %s)", part["uid"], row["full_name"], date,
                                 row["date_shift"]["recording_date"])
                if row.get("status") == "no_match" or not row.get("full"):
                    row.update(status="no_full" if not fulls and not near_fulls else "no_match",
                               reason="not in any converted full lesson of %s +-%d days" % (date, NEAR_DAYS))
        except Exception as e:  # keep going with the other parts
            log.exception("part %s failed", part["uid"])
            row.update(status="error", reason=str(e)[:300])
        src = mdb.name_source(part)
        name = cut.hq_name(src) if src else "mlt_s_rav_%s_part_%s" % (date, part["uid"])
        rd = mdb.real_date(row)            # date-shifted parts: files carry the recording's date
        # the name always carries that date, also when the MDB file it comes from is named with another day
        # (seen 2010-08-29: mp4s named 2010-08-27 / 2010-08-28)
        name = re.sub(r"\d{4}-\d{2}-\d{2}", rd, name, count=1) if re.search(r"\d{4}-\d{2}-\d{2}", name) else name
        ry, rm, rdd = rd.split("-")
        if name in used or os.path.exists(os.path.join(config.SOURCES, ry, rm, rdd, name + ".mp4")):
            name = "%s_%s" % (name, part["uid"])
        used.add(name)
        row["out_name"] = name

    parts_by_uid = {p["uid"]: p for p in parts}
    timelines = check_sequence(rows)
    search_sources(date, rows, parts_by_uid)
    # every MDB part of the date stays in the state with its status (nothing forgotten); never overwrite
    # a verified/published entry with an unmatched one
    now = time.strftime("%Y-%m-%d %H:%M:%S")
    for r in rows:
        r["last_checked"] = now
        old = state.get(r["part_uid"]) or {}
        if r.get("status") in ("no_source", "no_match", "no_media", "no_full", "needs_convert", "no_speech",
                               "found_in_other", "skip_secure") \
                and not old.get("verified") and not old.get("registered"):
            if r.get("status") != "needs_convert" and r.get("media_path"):
                r.setdefault("part_duration", round(audio.duration(r["media_path"]), 3))
            state[r["part_uid"]] = dict(r)
    save_state(state)
    for tl in timelines.items():
        log.info("timeline %s: %s", *tl)

    # a part already in review with the same match, built by this pipeline version: keep it, don't rebuild
    for r in rows:
        prev = state.get(r["part_uid"]) or {}
        if r.get("status") in ("ok", "review") and not r.get("verified") and prev.get("status") == "review" \
                and not r.get("censored") and not r.get("follow_full") and not r.get("stitch") \
                and prev.get("full") == r.get("full") and prev.get("start") is not None and r.get("start") is not None \
                and abs(prev["start"] - r["start"]) < 0.05 and abs(prev["end"] - r["end"]) < 0.05 \
                and (prev.get("pipeline") or {}).get("version") == config.PIPELINE_VERSION \
                and os.path.exists(prev.get("staging") or "") \
                and not ("overlaps " in (prev.get("reason") or "") and "overlaps " not in (r.get("reason") or "")):
            # (an overlap that is gone - e.g. the other part was marked secure - is judged afresh)
            r.update(prev)
            r["review_kept"] = True
            log.info("  %s: still in review (same match, same pipeline version) - not rebuilt", r["part_uid"])
    todo = [r for r in rows if r.get("status") in ("ok", "review") and not r.get("verified") and not r.get("review_kept")]
    if not build:
        return rows, timelines

    def work(row):
        try:
            finish_part(row, parts_by_uid[row["part_uid"]], y, m, d)
        except Exception as e:
            log.exception("cut/verify %s failed", row["part_uid"])
            row.update(status="error", verified=False, reason=str(e)[:300])
        put_row(state, row["part_uid"], row)
        save_state(state)

    with ThreadPoolExecutor(max_workers=config.ENCODE_WORKERS) as pool:
        list(pool.map(work, todo))
    return rows, timelines


def finish_part(row, part, y, m, d):
    """Cut, verify, add languages, build mlt_s/mlt_o (video from the original), flag."""
    y, m, d = mdb.real_date(row).split("-")       # date-shifted parts are staged under the recording's date
    out = os.path.join(config.STAGING, y, m, d, row["out_name"] + ".mp4")
    splice_fails = []
    if row.get("edit_head") is not None and (row.get("censored") or row.get("stitch")):
        row["delta_head"] = row["edit_head"]      # part time 0 on the recording, from the whole-part map
        if row.get("edit_speed"):
            row["speed"] = row["edit_speed"]
    if row.get("censored") and not row.get("stitch"):
        # a censored part that also reaches outside the recording: stitch path (cut-outs + MDB edge)
        from . import splice
        try:
            splice.segments(row, splice.splices(row))
        except splice.NeedsStitch as e:
            log.info("  %s: censored part %s - stitched (cut-outs kept, the edge from the MDB file)", row["part_uid"], e)
            row.pop("censored", None)
            row["stitch"] = True
            if row.get("auto_edit") == "censored":
                row["auto_edit"] = "stitch"
    if sources.other_feed(row.get("full")) and not row.get("stitch") and not row.get("censored"):
        from . import feed
        if feed.needs_stitch(row):            # camera recording lacks the part's head/tail: from MDB (user 2026-12-11)
            row["stitch"] = True
    if row.get("stitch"):
        from . import patch
        if sources.other_feed(row.get("full")):   # the picture from the original-language mp4 (the part's audio's timeline)
            row["mdb_video"], row["mdb_video_name"] = patch.heb_video(row["part_uid"], "ru")
        else:
            row["mdb_video"], row["mdb_video_name"] = patch.heb_video(row["part_uid"])
        try:
            segs = patch.plan(row)
        except patch.NothingMissing:              # only cut-outs after all: cut like a censored part
            log.info("  %s: nothing missing from the recording - cut-outs only, cut as censored", row["part_uid"])
            row.pop("stitch", None)
            row["censored"] = True
            if row.get("auto_edit") == "stitch":
                row["auto_edit"] = "censored"
    if row.get("censored"):
        # user-confirmed censorship: the part = the recording minus the spans cut out of it (exactly as published)
        from . import splice
        spl = splice.splices(row)
        segs = splice.segments(row, spl)
        k = splice.cut_spliced(row["full"], segs, out)
        row.update(splices=spl, segments=segs, status="ok",
                   reason="", start=round(k, 3))
        row["warnings"] = [w for w in row.get("warnings") or [] if "not_continuous" not in w] + \
            ["censored part: %d cut-out(s) %s s removed, spliced like the published part"
             % (len(spl), [s["removed"] for s in spl])]
    elif row.get("stitch"):
        # user (2026-11-30): spans the recording lacks are taken from the MDB part's own files (low quality)
        from . import patch
        k = patch.cut_mixed(row, part, segs, out)
        added = sum(s["b"] - s["a"] for s in segs if s["src"] == "mdb") / 25.0
        row.update(segments=segs, status="ok", reason="", start=round(k, 3))
        row["warnings"] = [w for w in row.get("warnings") or [] if not w.startswith("only ")] + \
            ["stitched: %.1f s the recording lacks taken from MDB %s (%s)"
             % (added, row["mdb_video_name"], ", ".join(patch.describe(segs)))]
    else:
        k = cut.cut(row["full"], row["start"], row["end"], out)
    row.update(staging=out, cut_start=round(k, 3), lead=round(row["start"] - k, 3),
               cut_duration=round(audio.duration(out), 3), size=os.path.getsize(out), sha1=cut.sha1(out))
    if sources.other_feed(row.get("full")):
        from . import feed
        feed.fill_silent(row, part)           # camera silent, MDB has sound: original language from MDB there
    if row.get("censored") or row.get("stitch"):
        from . import splice
        splice_fails = splice.check(row)
    res, ok = verify(row)
    if row.get("follow_full"):
        # user (2026-11-28): the FULL lesson was censored, the old part not - the HQ part follows the full.
        # Start must match the published part; the end matches it shifted by what the full lacks (drift).
        dr, lead = row.get("drift") or 0.0, row.get("lead") or 0.0
        fails = []
        for side in ("head", "start_edge"):
            o = res.get(side + "_offset")
            if o != "silent" and (o is None or abs(o - lead) > 0.5 or (res.get(side + "_peak") or 0) < config.XCORR_MIN_PEAK):
                fails.append("%s offset %s" % (side, o))
        for side in ("tail", "end_edge"):
            o = res.get(side + "_offset")
            if o != "silent" and (o is None or abs(o - lead - dr) > 0.5 or (res.get(side + "_peak") or 0) < config.XCORR_MIN_PEAK):
                fails.append("%s offset %s (expected %.1f)" % (side, o, lead + dr))
        if abs(res["dur_diff"] - dr) > 0.5:
            fails.append("duration diff %.2f (expected %.2f)" % (res["dur_diff"], dr))
        res["verify_fail"] = "; ".join(fails)
        ok = not fails
        if ok:
            row.update(status="ok", reason="")
            row["warnings"] = (row.get("warnings") or []) + [
                "follows the censored full lesson: %.1f s of the published part are not in the full" % -dr]
    if splice_fails:
        res["verify_fail"] = "; ".join(filter(None, [res.get("verify_fail"), "; ".join(splice_fails)]))
        ok = False
    row.update(res)
    row["verified"] = ok and row["status"] == "ok"
    if sources.other_feed(row.get("full")):
        # camera sound much quieter than the MDB part: raised. After verify(): the changing gain alters the loudness
        # envelope it compares (2012-05-05 n3: 0.90 -> 0.75, in sync); before the translations (filled from it)
        feed.raise_level(row)
    langs.add_missing(row, part)
    if row.get("lang_check") not in (None, "ok"):
        row["verified"] = False
        row["reason"] = ("added language not where intended: " + row["lang_check"])[:300]
    outputs.build(row, part)
    row["pipeline"] = {"version": config.PIPELINE_VERSION, "rules": pipeline_flags(row)}
    log.info("cut %s %s-%s -> %s verified=%s edges=%s/%s %s", row["part_uid"], hms(row["start"]), hms(row["end"]),
             row["out_name"], row["verified"], res["start_edge_peak"], res["end_edge_peak"],
             res["verify_fail"] or row.get("reason", ""))


def pipeline_flags(row):
    """What this part went through - lets a later fix find exactly the affected parts."""
    f = ["audio-match"]
    if row.get("speed", 1.0) != 1.0:
        f.append("speed-corrected:%.5f" % row["speed"])
    if (row.get("lead") or 0) < -0.5:
        f.append("preroll-cut:%.1fs" % -row["lead"])
    for w in row.get("warnings") or []:
        if w.startswith("only "):
            f.append("one-anchor-match")
    for a in row.get("added_langs") or []:
        how = a.get("how", "")
        kind = "picture" if "aligned by picture" in how else "assumed" if "ASSUMED" in how else \
               "hebrew-offset" if "(offset from heb)" in how else "shared-offset"
        f.append("lang-%s:%s" % (kind, a["lang"]))
    for l, dct in (row.get("track_decisions") or {}).items():
        if dct["action"] != "keep":
            f.append("track-%s:%s" % (dct["action"], l))
        elif dct["why"].startswith("LISTEN"):
            f.append("listen:%s" % l)
    if row.get("date_shift"):
        f.append("date-shift:%s->%s" % (row["date_shift"]["mdb_date"], row["date_shift"]["recording_date"]))
    if row.get("full"):
        for idx, lang in cut.label_fixes(row["full"]).items():
            f.append("label-fix:ger->%s" % lang)
    if row.get("o_video") == "original":
        f.append("video-from-original")
    if row.get("calibration_note"):
        f.append("video-calibration-1-frame")
    if row.get("lang_check") not in (None, "ok"):
        f.append("lang-check-failed")
    return f


CSV_COLS = ["date", "part_uid", "part_id", "position", "title", "status", "verified", "reason", "verify_fail",
            "media_name", "part_duration", "original", "full_name", "start", "end", "drift", "cut_duration", "dur_diff",
            "head_offset", "tail_offset", "head_peak", "tail_peak", "head_text", "tail_text", "start_edge_offset", "start_edge_peak", "end_edge_offset", "end_edge_peak", "lead", "added_langs", "lang_ref", "warnings", "languages", "langs_dropped_silent", "langs_not_on_unit", "langs_unit_missing", "out_name", "o_name", "o_staging", "staging"]


def dates_for(args):
    if args.dates:
        return [d.strip() for d in args.dates.split(",") if d.strip()]
        dates = [d.strip() for d in args.dates.split(",") if d.strip()]
    else:
        # dates with a converted full lesson OR an original in ShiurBoker/Special (not converted yet)
        dirs = glob.glob(os.path.join(config.SOURCES, str(args.year), "[0-9][0-9]", "[0-9][0-9]"))
        dates = {"-".join(p.split("/")[-3:]) for p in dirs if glob.glob(os.path.join(p, "mlt_s_*.mp4"))}
        for folder in sources.FOLDERS:
            for p in glob.glob(os.path.join(sources.ORIGINAL_ROOT, folder, str(args.year), "*")):
                m = re.search(r"(%d-\d{2}-\d{2})" % args.year, os.path.basename(p))
                if m:
                    dates.add(m.group(1))
        # and every date with lesson parts in MDB, recording or not (parts dated off their recording's day)
        m = getattr(args, "month", None)
        if m:
            import calendar
            dates |= mdb.part_dates("%d-%02d-01" % (args.year, m),
                                    "%d-%02d-%02d" % (args.year, m, calendar.monthrange(args.year, m)[1]))
        else:
            dates |= mdb.part_dates("%d-01-01" % args.year, "%d-12-31" % args.year)
        dates = sorted(dates)
        if getattr(args, "month", None):
            dates = [x for x in dates if x[5:7] == "%02d" % args.month]
        dates = dates[: args.limit] if args.limit else dates
    return dates


def cmd_cut(args, run):
    dates = dates_for(args)
    state = load_state()
    rows, timelines = [], {}
    for date in dates:
        r, t = process_date(date, state)
        rows += r
        timelines.update(t)
    write_report(run, dates, rows, timelines)
    # which parts belong to which recording, vs their MDB daily-lesson collections
    lm = lessons.build(state, set(dates))
    save_state(state)
    base = lessons.write(lm, os.path.join(config.REPORTS, "lesson_map_%s" % run))
    log.info("lesson map %s.json/.csv: %d recording(s), %d split across collections, %d with wrong order",
             base, len(lm), sum(L["split"] for L in lm), sum(L["bad_order"] for L in lm))


def cmd_lesson_map(args, run):
    """Read-only: build the lesson map from the current state (does not modify state)."""
    state = load_state()
    dates = set(d.strip() for d in args.dates.split(",")) if args.dates else None
    lm = lessons.build(state, dates)
    base = lessons.write(lm, os.path.join(config.REPORTS, "lesson_map_%s" % run))
    for L in lm:
        flags = " ".join(f for f in ("SPLIT" if L["split"] else "", "UNORDERED" if L.get("unordered") else "", "BAD_ORDER" if L["bad_order"] else "") if f)
        log.info("%s %s  %s  collections=%s", L["date"], L["recording"], flags or "ok", L["daily_collections"])
        for p in L["parts"]:
            log.info("    %d. %s %-55s %s-%s  in %s pos %s", p["order"], p["part_uid"], (p["file"] or "")[:55],
                     hms(p["start"]), hms(p["end"]), p["daily_collection"], p["daily_position"])
    log.info("lesson map: %s.json/.csv", base)


ANOMALY_SHARE = 0.5


def cmd_run(args, run):
    """Yearly/monthly runner: for each date match+cut+verify+build; optionally convert missing full lessons
    first (mpg.sh, waits for batch.sh); stops on an anomalous date. Never publishes."""
    if getattr(args, "units", None):
        mdb.EXTRA_UIDS.update(u.strip() for u in args.units.split(",") if u.strip())
    dates = dates_for(args)
    state = load_state()
    log.info("run over %d date(s): %s .. %s", len(dates), dates[0] if dates else "-", dates[-1] if dates else "-")
    all_rows, timelines = [], {}
    anomaly = None
    conv = Converter()
    on_date_done = getattr(args, "on_date_done", None)

    def scan(d):
        """match-only pass, only where the date has an unconverted original of its own (nothing to convert
        otherwise - and a date-shifted part waiting for another day's original still gets it below)"""
        if sources.originals(d)[0]:
            process_date(d, state, build=False)
        return pending_for(d)

    if args.convert and dates:
        conv.start(scan(dates[0]))
    for i, date in enumerate(dates):
        if args.convert:
            nxt = dates[i + 1] if i + 1 < len(dates) else None
            nxt_todo = scan(nxt) if nxt else []      # while `date`'s lesson converts in the background
            conv.wait()
            for p in pending_for(date):              # queued meanwhile (e.g. a part of the next date found here)
                convert_one(p)
            conv.start([p for p in nxt_todo if p in pending_for(nxt)])   # converts while `date` is built
        rows, t = process_date(date, state)
        if args.convert and pending_for(date):       # found only now (e.g. in another day's original)
            conv.wait()
            for p in pending_for(date):
                convert_one(p)
            rows, t = process_date(date, state)
        # after the conversions: parts found in a just-converted lesson need it too (2012-08: none was tried)
        if auto_edits(rows, state):                   # edited published parts: cut/stitch like them, once
            rows, t = process_date(date, state)
        all_rows += rows
        timelines.update(t)
        matched = [r for r in rows if r.get("full") and r.get("status") in ("ok", "review", "error")]
        bad = [r for r in matched if not r.get("verified")]
        if len(matched) >= 3 and len(bad) / len(matched) > ANOMALY_SHARE:
            log.error("ANOMALY on %s: %d of %d matched parts failed verification - stopping the run here",
                      date, len(bad), len(matched))
            for r in bad:
                log.error("   %s %s", r["part_uid"], (r.get("verify_fail") or r.get("reason") or "")[:200])
            anomaly = date
            break
        if on_date_done:
            on_date_done(date)
    conv.wait()
    if getattr(args, "on_finish", None):
        args.on_finish()                 # background registrations done before the rows are touched again
    refresh_state(state)                 # take what they wrote (registered, HLS check, staging cleanup)
    write_report(run, dates, all_rows, timelines)
    lm = lessons.build(state, set(dates))
    save_state(state)
    lessons.write(lm, os.path.join(config.REPORTS, "lesson_map_%s" % run))
    return anomaly


def auto_edits(rows, state):
    """Parts whose start matches but whose end does not, because the published part was edited in MDB
    (user decisions 2026-11-30, now a rule): drift > 0 -> cut-outs, cut like the published part (censored);
    drift < 0 -> the published part has content the recording lacks, stitched from the MDB file. Tried once
    per part; the splice/sync checks decide whether the result is published. -> True if any part was marked."""
    marked = dirty = False
    for r in rows:
        u = r.get("part_uid")
        row = state.get(u)
        # a failed attempt ("none") is retried once per pipeline version (new map code may succeed)
        tried = row and (row.get("auto_edit") if row.get("auto_edit") != "none" \
            or row.get("auto_edit_version") == config.PIPELINE_VERSION else None)
        if not row or row.get("verified") or tried or row.get("registered") \
                or row.get("censored") or row.get("stitch") or row.get("follow_full"):
            continue
        if row.get("status") not in ("ok", "review") or row.get("start") is None:
            continue
        start_sure = min(row.get("head_peak") or 0, row.get("start_edge_peak") or 0) >= 0.95
        end_sure = min(row.get("tail_peak") or 0, row.get("end_edge_peak") or 0) >= 0.95
        dr, pdur = row.get("drift"), row.get("part_duration") or 0
        if dr is None:
            continue
        kind = None
        if start_sure or end_sure:
            if dr > 0.3:
                kind = "censored"
            elif -0.5 * pdur < dr < -0.3:
                kind = "stitch"
        if kind is None:
            # start and end agree (or neither is sure) but the check failed: map the whole part against the
            # recording and decide from the map (head/tail outside the recording, spans missing, cut-outs)
            from . import splice
            try:
                kind, o0, why = splice.classify(row)
            except Exception as e:
                kind, why = None, "map failed: %s" % e
            log.info("%s: check failed, offsets agree -> map: %s (%s)", u, kind, why)
            if kind is None:
                row["auto_edit"] = "none"             # tried once (per pipeline version)
                row["auto_edit_version"] = config.PIPELINE_VERSION
                dirty = True
                continue
            row["edit_head"] = round(o0, 3)
            if row.get("speed", 1.0) != 1.0:
                row["edit_speed"] = row["speed"]
        row[kind] = True
        row["auto_edit"] = kind
        row.pop("review_kept", None)
        marked = True
        log.info("%s: end %.1f s off -> auto %s (cut like the published part)", u, dr, kind)
    if marked or dirty:
        save_state(state)
    return marked


def write_report(run, dates, rows, timelines):
    os.makedirs(config.REPORTS, exist_ok=True)
    base = os.path.join(config.REPORTS, run)
    with open(base + ".json", "w") as f:
        json.dump({"run": run, "dates": dates, "timelines": timelines, "rows": rows}, f, ensure_ascii=False, indent=1)
    with open(base + ".csv", "w", newline="") as f:
        w = csv.DictWriter(f, CSV_COLS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    n = {}
    for r in rows:
        k = "verified" if r.get("verified") else r.get("status", "?")
        n[k] = n.get(k, 0) + 1
    log.info("report %s.json/.csv  summary %s", base, n)
    write_summary(base + ".summary.txt", rows, n)


FLAG_PREFIXES = ("speed-corrected", "preroll-cut", "one-anchor-match", "lang-assumed", "lang-hebrew-offset",
                 "lang-picture", "track-replace", "listen", "lang-check-failed")


def write_summary(path, rows, counts):
    import random
    lines = ["partcut summary %s" % time.strftime("%Y-%m-%d %H:%M"), "", "COUNTS: %s" % counts, ""]
    flagged = [r for r in rows if r.get("verified") and any(
        f.startswith(FLAG_PREFIXES) for f in (r.get("pipeline") or {}).get("rules", []))]
    lines.append("== VERIFIED WITH FLAGS - check these first (%d)" % len(flagged))
    for r in flagged:
        fl = [f for f in r["pipeline"]["rules"] if f.startswith(FLAG_PREFIXES)]
        lines.append("  %s %s %-55s %s" % (r["date"], r["part_uid"], (r.get("out_name") or "")[:55], " ".join(fl)))
    lines += ["", "== NOT PUBLISHABLE (by status)"]
    for st in ("review", "error", "needs_convert", "found_in_other", "no_match", "no_source", "no_media", "no_full"):
        rs = [r for r in rows if r.get("status") == st and not r.get("verified")]
        if rs:
            lines.append("  -- %s (%d)" % (st, len(rs)))
            for r in rs:
                lines.append("     %s %s %-45s %s" % (r["date"], r["part_uid"], (r.get("media_name") or "")[:45],
                                                     (r.get("verify_fail") or r.get("reason") or "")[:150]))
    clean = [r for r in rows if r.get("verified") and r not in flagged]
    sample = random.Random(len(rows)).sample(clean, max(1, len(clean) // 50)) if clean else []
    lines += ["", "== RANDOM SAMPLE of clean verified parts for spot checks (%d of %d)" % (len(sample), len(clean))]
    for r in sample:
        lines.append("  %s %s %s" % (r["date"], r["part_uid"], r.get("o_staging") or ""))
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")
    log.info("summary %s", path)


# ------------------------------------------------------------------ step 2

def restore_staging(row):
    """Published part whose staging was cleaned: mlt_o copied back from kmedia, mlt_s linked (never copied/removed)."""
    reg = row["registered"]
    os.makedirs(os.path.dirname(row["o_staging"]), exist_ok=True)
    from . import publish
    publish.fetch_o(reg["mlt_o"]["path"], row["o_staging"])     # local copy or stp
    if not os.path.exists(row["staging"]):
        os.makedirs(os.path.dirname(row["staging"]), exist_ok=True)
        os.symlink(reg["mlt_s"]["path"], row["staging"])
    log.info("%s: staging restored from the published files", row["part_uid"])


def cmd_rebuild_o(args, run):
    state = load_state()
    for uid, row in state.items():
        if args.uids and uid not in args.uids.split(","):
            continue
        if row.get("registered") and args.force and row.get("o_staging") and not os.path.exists(row["o_staging"]):
            restore_staging(row)
        if row.get("outputs_built") and (args.force or row.get("o_video") != "original") and os.path.exists(row.get("o_staging", "")):
            try:
                if args.video_only:
                    from . import original
                    original.rebuild_o_video(row)
                elif args.audio_only:
                    outputs.rebuild_o_audio(row)
                else:
                    outputs.rebuild_o(row)
            except Exception:
                log.exception("%s: rebuild failed", uid)
                continue
            save_state(state)
            log.info("%s: mlt_o rebuilt  languages=%s video=%s", uid, row["languages"], row.get("o_video"))


def cmd_fix_order(args, run):
    """Daily-collection order from the recordings (lesson map). Dry-run unless --execute."""
    from . import order
    state = load_state()
    dates = set(dates_for(args))
    plans = order.plan(state, dates)
    text = order.show(plans)
    out = os.path.join(config.REPORTS, "fix_order_%s.txt" % run)
    with open(out, "w") as f:
        f.write(text + "\n")
    kinds = {k: sum(1 for p in plans if p["kind"] == k) for k in ("change", "ok", "manual", "skip")}
    print(text)
    log.info("fix-order %s: %s collection(s) -> %s", "EXECUTE" if args.execute else "dry-run", kinds, out)
    if args.execute:
        res = order.execute(plans)
        log.info("fix-order written: %d ok, %d with mismatches", sum(1 for r in res if r[1]), sum(1 for r in res if not r[1]))


def cmd_fix_duration(args, run):
    """Unit `duration` of published parts = their HQ file. Dry-run unless --execute."""
    from . import publish
    state = load_state()
    if args.uids:
        want = {u.strip() for u in args.uids.split(",") if u.strip()}
        rows = [r for r in state.values() if r.get("part_uid") in want]
    else:
        dates = set(dates_for(args))
        rows = [r for r in state.values() if r.get("date") in dates]
    rows = sorted((r for r in rows if r.get("registered") and r.get("part_id")), key=lambda r: (r["date"], r["part_uid"]))
    n = 0
    for r in rows:
        try:
            old, new, ch = publish.unit_duration(r, dry_run=not args.execute)
        except Exception as e:
            log.error("%s: %s", r["part_uid"], e)
            continue
        if ch:
            n += 1
            log.info("%s %s unit duration %s -> %s%s", r["date"], r["part_uid"], old, new, "" if args.execute else " (dry-run)")
    log.info("fix-duration %s: %d of %d published part(s) %s", "EXECUTE" if args.execute else "dry-run", n, len(rows),
             "changed" if args.execute else "to change")


def cmd_fix_late(args, run):
    """Published parts with a translation track starting late (fixlate.py): Hebrew filled in front of it in mlt_s
    and mlt_o, both replaced in MDB, HLS checked. One at a time; stops at the first failure. Dry-run unless --execute."""
    from . import fixlate, publish
    uids = [u.strip() for u in ([l.split()[0] for l in open(args.file) if l.strip()] if args.file else args.uids.split(",")) if u.strip()]
    state = load_state()
    fixed = 0
    for n, uid in enumerate(uids, 1):
        row = state.get(uid)
        if not row or not row.get("registered"):
            log.error("%s: not a published part - stopped", uid)
            return False
        reg = row["registered"]
        if row.get("late_fixed"):
            log.info("[%d/%d] %s: already fixed %s", n, len(uids), uid, row["late_fixed"]["at"])
            continue
        s_late = fixlate.late_tracks(reg["mlt_s"]["path"])
        if not args.execute:
            log.info("[%d/%d] %s: would fix mlt_s %s (+ mlt_o)", n, len(uids), uid,
                     [(l, round(o, 2)) for _, l, o, _ in s_late])
            continue
        try:
            for k in ("staging", "o_staging"):
                os.makedirs(os.path.dirname(row[k]), exist_ok=True)
            o_pub = publish.fetch_o(reg["mlt_o"]["path"], row["o_staging"] + ".pub.mp4")
            done_o = fixlate.fix_file(o_pub, row["o_staging"], uid, "o")
            if o_pub.endswith(".pub.mp4"):
                os.remove(o_pub)
            if s_late:
                done_s = fixlate.fix_file(reg["mlt_s"]["path"], row["staging"], uid, "s")
                if not done_o:                  # republishing mlt_o unchanged is refused (same sha1)
                    raise RuntimeError("mlt_o has no late track although mlt_s has %s" % done_s)
                res = publish.replace_both(row, dry_run=False)
            elif done_o:                        # only mlt_o is late (2014-05-13 Q8m2RDuf)
                done_s = []
                res = publish.replace_o(row, dry_run=False)
            else:
                log.info("[%d/%d] %s: no late track in mlt_s or mlt_o - skipped", n, len(uids), uid)
                continue
        except Exception as e:
            log.exception("[%d/%d] %s: fix failed - stopped", n, len(uids), uid)
            row["late_fix_error"] = str(e)[:300]
            save_state(state)
            return False
        row["registered"] = res
        row.pop("late_fix_error", None)
        row["late_fixed"] = {"s": done_s, "o": done_o, "at": time.strftime("%Y-%m-%d %H:%M:%S")}
        save_state(state)
        ok, detail = publish.check_hls(res["publish_url"], len(row.get("languages") or []), row)
        row["hls_check"] = {"ok": ok, "detail": detail, "at": time.strftime("%Y-%m-%d %H:%M:%S")}
        if ok:
            publish.cleanup_staging(row)
        save_state(state)
        log.info("[%d/%d] %s fixed %s | HLS %s %s", n, len(uids), uid, [(l, o) for l, o, _ in done_s],
                 "OK" if ok else "CHECK", detail)
        if not ok:
            log.error("%s: HLS check failed after the fix - stopped", uid)
            return False
        fixed += 1
    log.info("fix-late: %d part(s) fixed", fixed)
    return True


def cmd_rename_date(args, run):
    """Published parts whose file names carry another date than their own: republish under the right name
    (replace-both with restaged copies of the published files). Dry-run unless --execute."""
    from . import publish
    state = load_state()
    for uid in [u.strip() for u in args.uids.split(",") if u.strip()]:
        row = state.get(uid) or next((r for r in state.values() if r.get("part_uid") == uid), None)
        if not row or not row.get("registered"):
            log.error("%s: not a published part", uid)
            continue
        rd = mdb.real_date(row)
        new_s = re.sub(r"\d{4}-\d{2}-\d{2}", rd, row["out_name"], count=1)
        new_o = re.sub(r"\d{4}-\d{2}-\d{2}", rd, row["o_name"], count=1)
        if (new_s, new_o) == (row["out_name"], row["o_name"]):
            log.info("%s: name already carries %s", uid, rd)
            continue
        log.info("%s: %s -> %s", uid, row["o_name"], new_o)
        if not args.execute:
            continue
        reg = row["registered"]
        old = {"o_name": row["o_name"], "s_path": reg["mlt_s"]["path"], "o_path": reg["mlt_o"]["path"]}
        st = dict(staging=os.path.join(os.path.dirname(row["staging"]), new_s + ".mp4"),
                  o_staging=os.path.join(os.path.dirname(row["o_staging"]), new_o + ".mp4"))
        os.makedirs(os.path.dirname(st["staging"]), exist_ok=True)
        shutil.copyfile(old["s_path"], st["staging"])          # real copies: replace-both retags them (new sha1)
        publish.fetch_o(old["o_path"], st["o_staging"])      # local copy or stp
        prev = {k: row[k] for k in ("out_name", "o_name", "staging", "o_staging")}
        row.update(out_name=new_s, o_name=new_o, **st)
        try:
            res = publish.replace_both(row, dry_run=False)
        except Exception:
            log.exception("%s: rename failed - names kept", uid)
            row.update(prev)
            save_state(state)
            continue
        row["registered"] = res
        row.setdefault("renamed", []).append({"from": old["o_name"], "to": new_o, "at": time.strftime("%Y-%m-%d %H:%M:%S")})
        ok, detail = publish.check_hls(res["publish_url"], len(row.get("languages") or []), row)
        row["hls_check"] = {"ok": ok, "detail": detail, "at": time.strftime("%Y-%m-%d %H:%M:%S")}
        # the old names: MDB no longer has them (replaced) - remove the local files and the copy on stp
        for pth in (old["s_path"], old["o_path"]):
            if pth not in (res["mlt_s"]["path"], res["mlt_o"]["path"]) and os.path.exists(pth):
                os.remove(pth)
        subprocess.run(["ssh", "-o", "BatchMode=yes", publish.STP, "rm -f %s" % old["o_path"]], check=False)
        publish.purge_muxed(old["o_name"])
        if ok:
            publish.cleanup_staging(row)
        save_state(state)
        log.info("%s renamed: %s | HLS %s %s", uid, res.get("publish_url"), "OK" if ok else "CHECK", detail)


def cmd_censored(args, run):
    """Mark parts as censored (user-confirmed): the next run cuts them like the published part (splices)."""
    state = load_state()
    for u in [x.strip() for x in args.uids.split(",") if x.strip()]:
        r = state.get(u)
        if not r:
            log.error("%s: not in the state", u)
            continue
        if args.stitch:
            r["stitch"] = True
            r.pop("censored", None)
            r.pop("follow_full", None)
        elif args.follow_full:
            r["follow_full"] = True
            r.pop("censored", None)
            r.pop("stitch", None)
        else:
            r["censored"] = True
            r.pop("follow_full", None)
        r.pop("review_kept", None)
        log.info("%s (%s): marked %s", u, r.get("date"),
                 "stitch" if args.stitch else "follow-full" if args.follow_full else "censored")
    save_state(state)


def cmd_norav_virtual(args, run):
    """Virtual lessons without the Rav out of daily-lesson collections. Dry-run unless --execute."""
    from . import order
    import calendar
    if args.month:
        start = "%d-%02d-01" % (args.year, args.month)
        end = "%d-%02d-%02d" % (args.year, args.month, calendar.monthrange(args.year, args.month)[1])
    else:
        start, end = "%d-01-01" % args.year, "%d-12-31" % args.year
    for line in order.norav_virtual(start, end, execute=args.execute):
        log.info("%s%s", line, "" if args.execute else "  (dry-run)")


def cmd_collections(args, run):
    """Daily-lesson collections of a month built from the recordings; MDB made to match (and checked after)
    with --execute. Virtual lessons without the Rav are removed first. Exceptions are listed, not touched."""
    from . import order, reconcile
    import calendar
    state = load_state()
    months = [args.month] if args.month else list(range(1, 13))
    for m in months:
        if args.execute:
            s, e = "%d-%02d-01" % (args.year, m), "%d-%02d-%02d" % (args.year, m, calendar.monthrange(args.year, m)[1])
            for line in order.norav_virtual(s, e, execute=True):
                log.info("%s", line)
        ok, path, pl = reconcile.run(state, args.year, m, execute_=args.execute)
        with open(path) as f:
            print(f.read())
        log.info("collections %d-%02d %s: %s, %d exception(s) -> %s", args.year, m,
                 "EXECUTE" if args.execute else "dry-run", "OK" if ok else "PROBLEMS", len(pl["exceptions"]), path)
        if args.execute and not ok:
            log.error("collections %d-%02d: check failed - stopping", args.year, m)
            return False
    return True


def cmd_auto(args, run):
    """Unattended, month by month (user OK 2026-11-30: "publish and fix automatically when all checks pass"):
    match + cut + verify + build (converting missing full lessons), publish the parts that passed every check,
    build the month's daily collections from the recordings and check MDB after; one exceptions list per
    month for what no rule covers. Stops at an anomaly or a failed collection check."""
    from . import reconcile
    import queue as _queue
    months = [args.month] if args.month else list(range(1, 13))
    for m in months:
        tag = "%d-%02d" % (args.year, m)
        log.info("===== auto %s", tag)
        # publish each date as soon as it passed (its parts verified, no anomaly on it) - in the background,
        # one date at a time, while the next dates are cut; the month's collections still come after all of them
        regq = _queue.Queue()

        def reg_worker():
            while True:
                d = regq.get()
                if d is None:
                    return
                try:
                    cmd_register(argparse.Namespace(uids=None, year=None, dates=d, execute=True, keep_staging=False,
                                                    replace_o=False, replace_both=False), run + "_" + tag + "_" + d)
                except Exception:
                    log.exception("background registration of %s failed (retried at the end of the month)", d)

        rt = threading.Thread(target=reg_worker, name="register", daemon=True)
        rt.start()
        def reg_finish():
            regq.put(None)
            rt.join()

        anomaly = cmd_run(argparse.Namespace(dates=None, year=args.year, month=m, limit=None, convert=True,
                                             units=None, on_date_done=regq.put, on_finish=reg_finish), run + "_" + tag)
        if rt.is_alive():
            reg_finish()
        if anomaly:
            log.error("auto %s: anomaly on %s - stopped; that date and the rest of the month are not published "
                      "(the dates before it were), no collections changed", tag, anomaly)
            return False
        state = load_state()
        dates = sorted({r["date"] for r in state.values() if (r.get("date") or "")[:7] == tag})
        if dates:
            cmd_register(argparse.Namespace(uids=None, year=None, dates=",".join(dates), execute=True,
                                            keep_staging=False, replace_o=False, replace_both=False), run + "_" + tag)
        if not cmd_collections(argparse.Namespace(year=args.year, month=m, execute=True), run + "_" + tag):
            return False
        write_exceptions(tag)
    return True


GAP_DAYS = 7


def gap_candidates(state, full, gaps):
    """Make sure a span no part covers really has no MDB part (user 2026-12-01: those spans are censored -
    "if you are sure you dont find parts for them in mdb just list them"): every unmatched in-scope part
    dated within +-GAP_DAYS that fits the span is searched for in this recording. -> {(a, e): {checked, hits}}"""
    rd = datetime.date.fromisoformat(re.search(r"\d{4}-\d{2}-\d{2}", os.path.basename(full)).group(0))
    F = Full(full)
    cands = [(F.path, F.stream, F.env)]
    rows = [r for r in state.values() if not r.get("registered") and r.get("media_path")
            and os.path.exists(r["media_path"]) and r.get("part_duration")
            and r.get("status") in ("no_match", "no_source", "no_full", "no_recording", "review", "error")
            and not mdb.row_nonlesson(r)
            and abs((datetime.date.fromisoformat(r["date"]) - rd).days) <= GAP_DAYS
            and (r.get("full") != full)]
    out = {}
    for a, e in gaps:
        res = out.setdefault((a, e), {"checked": 0, "hits": []})
        for r in rows:
            if r["part_duration"] > (e - a) + 60:
                continue
            res["checked"] += 1
            m = None
            try:
                m = amatch.locate(r["media_path"], r["part_duration"], cands) or \
                    amatch.locate_speed(r["media_path"], r["part_duration"], cands)
            except Exception as ex:
                log.info("  gap check %s: %s", r["part_uid"], ex)
            if not m:
                continue
            t = m["delta_head"] if m.get("delta_head") is not None else m.get("delta_tail")
            if t is not None and a - 60 <= t <= e + 60 and max(m.get("peak_head") or 0, m.get("peak_tail") or 0) >= 0.9:
                res["hits"].append((r["part_uid"], t))
                log.info("  gap %s %s-%s: part %s found at %s", os.path.basename(full), hms(a), hms(e), r["part_uid"], hms(t))
    return out


def write_exceptions(tag):
    """What no rule covered in a month: unpublished in-scope parts and collection exceptions -> one list."""
    import glob as _g
    state = load_state()
    lines = ["exceptions %s (%s)" % (tag, time.strftime("%Y-%m-%d %H:%M")), ""]
    rows = sorted((r for r in state.values() if (r.get("date") or "")[:7] == tag and not r.get("registered")
                   and r.get("status") not in mdb.OUT_OF_SCOPE and not mdb.row_nonlesson(r)), key=lambda r: (r["date"], r.get("start") or 0))
    lines.append("== parts not published (%d)" % len(rows))
    for r in rows:
        why = r.get("verify_fail") or r.get("reason") or r.get("register_error") or ""
        fl = [f for f in (r.get("pipeline") or {}).get("rules", []) if f.startswith(("listen", "lang-check-failed"))]
        lines.append("  %s %s %-10s %-45s %s %s" % (r["date"], r["part_uid"], r.get("status"),
                                                   (r.get("title") or r.get("media_name") or "")[:45], why[:160], " ".join(fl)))
    # published, but the HLS check after publishing failed (e.g. an audio rendition whose first segment is empty)
    bad = sorted((r for r in state.values() if (r.get("date") or "")[:7] == tag and r.get("registered")
                  and (r.get("hls_check") or {}).get("ok") is False), key=lambda r: r["date"])
    if bad:
        lines.append("== published, HLS check failed (%d)" % len(bad))
        for r in bad:
            lines.append("  %s %s %s" % (r["date"], r["part_uid"], r["hls_check"].get("detail", "")[:200]))
    short = os.path.join(config.REPORTS, "short_fulls.txt")
    if os.path.exists(short):
        sl = sorted({l.split("\t")[1] for l in open(short) if "_%s-" % tag in l})
        if sl:
            lines.append("== full lessons shorter than their original - not used, reconvert (%d)" % len(sl))
            lines += ["  " + os.path.basename(x) for x in sl]
    # recordings with long spans no MDB part covers (content never published as a part, or a part not found)
    recs = {}
    for r in state.values():
        if r.get("full") and r.get("start") is not None and r.get("status") not in ("no_match", "no_source", "no_full",
                                                                                        "no_recording"):
            b = os.path.basename(r["full"])
            if tag in b:
                recs.setdefault(b, []).append(r)
    # ... and recordings no part matched at all (2010-10-16 erev: whole recording uncovered, never listed)
    paths = {os.path.basename(r["full"]): r["full"] for rs in recs.values() for r in rs}
    y, mo = tag.split("-")
    for dd in sorted(_g.glob(os.path.join(config.SOURCES, y, mo, "[0-3][0-9]"))):
        for p in full_lessons("%s-%s-%s" % (y, mo, os.path.basename(dd)), state):
            b = os.path.basename(p)
            if tag in b and b not in recs:
                recs[b], paths[b] = [], p
    gaps = []
    for b, rs in sorted(recs.items()):
        rs.sort(key=lambda r: r["start"])
        fpath = paths[b]
        edges, prev = [], 0.0
        for r in rs:
            if r["start"] - prev >= 600:
                edges.append((prev, r["start"]))
            # a stitched part keeps start+duration as its end; its last recording segment is the real end
            rec_ends = [x["b"] / 25.0 for x in r.get("segments") or [] if isinstance(x, dict) and x.get("src") == "rec"]
            prev = max([prev, r["end"]] + rec_ends)
        full = (rs[0].get("full_duration") if rs else None) or audio.duration(fpath)
        if full - prev >= 600:
            edges.append((prev, full))
        if edges:
            try:
                from . import original as _o
                tl = _o.timeline(fpath)
                orig, off = tl.get("original"), tl.get("offset") or 0
            except Exception:
                orig, off = None, 0
        found = gap_candidates(state, fpath, edges) if edges else {}
        for a, e in edges:
            hits = found.get((a, e), {}).get("hits", [])
            n = found.get((a, e), {}).get("checked", 0)
            if hits:
                gaps.append("  %-62s %s-%s: MDB part(s) found in it: %s - to process" % (
                    b, hms(a), hms(e), ", ".join("%s at %s" % (u, hms(t)) for u, t in hits)))
                continue
            # for the user to check (2026-12-01: "i should check it, it maybe censored") - never made into units
            gaps.append("  %-62s %s-%s (%d min) no part in MDB (checked %d unmatched part(s) of +-%d days)"
                        "\n      %s\n      %s" % (
                b, hms(a), hms(e), (e - a) / 60, n, GAP_DAYS, fpath,
                "%s  %s-%s" % (orig, hms(a + off), hms(e + off)) if orig else "(no original found)"))
    lines += ["", "== recording spans without a part (%d)" % len(gaps)] + gaps
    ex = sorted(_g.glob(os.path.join(config.REPORTS, "collections_%s_*_exceptions.json" % tag)))
    cx = json.load(open(ex[-1])) if ex else []
    lines += ["", "== collections left as they are (%d)" % len(cx)] + ["  " + e["text"] for e in cx]
    os.makedirs(os.path.join(config.REPORTS, "exceptions"), exist_ok=True)   # one folder for the monthly lists
    out = os.path.join(config.REPORTS, "exceptions", "exceptions_%s.txt" % tag)
    with open(out, "w") as f:
        f.write("\n".join(lines) + "\n")
    log.info("exceptions %s: %d part(s), %d collection(s) -> %s", tag, len(rows), len(cx), out)


def cmd_lesson_collection(args, run):
    """Units (in order) into one daily-lesson collection with film date and number. Dry-run unless --execute."""
    from . import order
    for line in order.regroup([u.strip() for u in args.units.split(",") if u.strip()], args.into, args.film_date,
                              args.number, execute=args.execute, special=args.include_special):
        log.info("%s%s", line, "" if args.execute else "  (dry-run)")


def cmd_register(args, run):
    """Step 2 for explicitly named, verified parts. Dry-run unless --execute."""
    from . import publish
    state = load_state()
    done = []
    if args.uids:
        uids = [u.strip() for u in args.uids.split(",") if u.strip()]
    else:
        want = (lambda d: d[:4] == str(args.year)) if args.year else (lambda d: d in set(args.dates.split(",")))
        uids = sorted((u for u, r in state.items() if r.get("date") and want(r["date"]) and r.get("verified")
                       and r.get("status") == "ok" and not r.get("registered")
                       and "lang-check-failed" not in (r.get("pipeline") or {}).get("rules", [])
                       and not any(f.startswith("listen") for f in (r.get("pipeline") or {}).get("rules", []))),
                      key=lambda u: (state[u]["date"], state[u].get("start") or 0))
        log.info("%d verified, unpublished part(s) selected", len(uids))
    for uid in uids:
        row = state.get(uid)
        if not row or not row.get("verified") or not row.get("outputs_built"):
            log.error("%s: not verified/built in state, skipping", uid)
            continue
        if row.get("registered"):
            if args.replace_both:
                try:
                    res = publish.replace_both(row, dry_run=not args.execute)
                    if args.execute:
                        row["registered"] = res
                        save_state(state)
                        ok, detail = publish.check_hls(res["publish_url"], len(row.get("languages") or []), row)
                        row["hls_check"] = {"ok": ok, "detail": detail}
                        save_state(state)
                        log.info("%s: mlt_s+mlt_o replaced | HLS %s %s", uid, "OK" if ok else "CHECK", detail)
                except Exception:
                    log.exception("%s: replace failed", uid)
            elif args.replace_o:
                try:
                    res = publish.replace_o(row, dry_run=not args.execute)
                    if args.execute:
                        row["registered"] = res
                        save_state(state)
                        log.info("%s: mlt_o replaced %s", uid, res)
                except Exception:
                    log.exception("%s: replace failed", uid)
            else:
                log.info("%s: already registered %s", uid, row["registered"])
            continue
        if not row.get("lesson"):
            lessons.build(state, {row["date"]})        # attach the recording/order info for WFDB
        prev_layout = row.get("o_layout")
        if outputs.FULL_ORI.match(row.get("full_name") or "") and args.execute:
            # cut from a non-Hebrew original: mlt_o must lead with that language (built before 2026-12-05 heb-first)
            want_ori = outputs.FULL_ORI.match(row["full_name"]).group(1)
            if prev_layout != "%s-first" % want_ori:
                try:
                    outputs.rebuild_o_audio(row)
                    row["o_layout"] = outputs.o_layout(row)
                    save_state(state)
                    log.info("%s: mlt_o audio rebuilt %s -> %s %s", uid, prev_layout, row["o_layout"], row["languages"])
                except Exception:
                    log.exception("%s: mlt_o audio rebuild failed, not published", uid)
                    continue
        try:
            res = publish.register(row, dry_run=not args.execute)
        except Exception as e:
            log.exception("%s: register failed", uid)
            row["register_error"] = str(e)[:300]
            save_state(state)
            continue
        if args.execute:
            row["sid"], row["registered"] = res["sid"], res
            row.pop("register_error", None)
            ok, detail = publish.check_hls(res["publish_url"], len(row.get("languages") or []), row)
            row["hls_check"] = {"ok": ok, "detail": detail, "at": time.strftime("%Y-%m-%d %H:%M:%S")}
            if ok and not args.keep_staging:
                publish.cleanup_staging(row)
            try:
                old, new, ch = publish.unit_duration(row, dry_run=False)
                if ch:
                    log.info("%s: unit duration %s -> %s", uid, old, new)
            except Exception:
                log.exception("%s: unit duration not set", uid)
            save_state(state)
            log.info("%s registered: %s | HLS %s %s", uid, res["publish_url"], "OK" if ok else "CHECK", detail)
            done.append(res)
    if args.execute:
        out = os.path.join(config.REPORTS, "registered_%s.json" % run)
        with open(out, "w") as f:
            json.dump(done, f, ensure_ascii=False, indent=1)
        log.info("registered %d part(s); %s", len(done), out)


def cmd_from_mdb(args, run):
    """Parts the user named, with no recording: mlt_s + mlt_o from the part's own MDB files (frommdb.py).
    Only on request - an unmatched part is never built from MDB automatically."""
    from . import frommdb
    state = load_state()
    for uid in [u.strip() for u in args.uids.split(",") if u.strip()]:
        used = {r.get("out_name") for u, r in load_state().items() if u != uid}     # its own old name is free
        row = state.get(uid)
        if not row:
            log.error("%s: not in the state (run its date first)", uid)
            continue
        if row.get("registered") or row.get("verified"):
            log.info("%s: already %s", uid, "published" if row.get("registered") else "built")
            continue
        part = next((p for p in mdb.list_parts(row["date"]) if p["uid"] == uid), None)
        if not part:
            log.error("%s: not among the MDB parts of %s", uid, row["date"])
            continue
        try:
            frommdb.build(row, part, used)
            log.info("%s: built from MDB files -> %s (+ %s) langs=%s", uid, row["out_name"], row["o_name"],
                     row.get("languages"))
        except Exception as e:
            log.exception("%s: build from MDB failed", uid)
            row.update(verified=False, status="error", reason="from MDB: %s" % str(e)[:250])
        st = load_state()
        st[uid] = row
        save_state(st)


def main():
    ap = argparse.ArgumentParser(prog="partcut")
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("cut", help="step 1: locate, cut to staging and verify (no MDB writes)")
    g = c.add_mutually_exclusive_group(required=True)
    g.add_argument("--dates")
    g.add_argument("--year", type=int)
    c.add_argument("--limit", type=int)
    c.add_argument("--month", type=int)
    cv = sub.add_parser("convert", help="convert queued originals with mpg.sh/mp4.sh (waits for batch.sh), then cut")
    cv.add_argument("--dates", help="only originals queued for these dates")
    rn = sub.add_parser("run", help="yearly/monthly runner (match, cut, verify, build; never publishes)")
    g2 = rn.add_mutually_exclusive_group(required=True)
    g2.add_argument("--dates")
    g2.add_argument("--year", type=int)
    rn.add_argument("--month", type=int)
    rn.add_argument("--limit", type=int)
    rn.add_argument("--convert", action="store_true", help="convert missing full lessons (mpg.sh) when parts need them")
    rn.add_argument("--units", help="also process these unit uids (other content types, e.g. a whole lesson unit)")
    r = sub.add_parser("register", help="step 2: move verified files to sources and register in MDB")
    rg = r.add_mutually_exclusive_group(required=True)
    rg.add_argument("--uids", help="comma list of part unit uids")
    rg.add_argument("--year", type=int, help="all verified, unpublished parts of a year")
    rg.add_argument("--dates", help="all verified, unpublished parts of these dates")
    r.add_argument("--keep-staging", action="store_true", help="do not delete staged files after a checked publish")
    r.add_argument("--execute", action="store_true", help="really write (default: print the plan only)")
    r.add_argument("--replace-o", action="store_true", help="registered parts: replace the published mlt_o")
    r.add_argument("--replace-both", action="store_true",
                   help="registered parts re-made (e.g. corrected languages): replace mlt_s and mlt_o")
    lm = sub.add_parser("lesson-map", help="read-only: parts per recording vs MDB daily-lesson collections")
    lm.add_argument("--dates")
    rb = sub.add_parser("rebuild-o", help="rebuild mlt_o (video from original, heb first) for built parts")
    rb.add_argument("--uids", help="comma list (default: all built parts)")
    rb.add_argument("--force", action="store_true", help="rebuild even if already from the original")
    rb.add_argument("--audio-only", action="store_true", help="keep the video, rebuild the audio tracks only")
    rb.add_argument("--video-only", action="store_true", help="keep the audio, re-encode the video from the original")
    fo = sub.add_parser("fix-order", help="daily-collection positions from the recording order (dry-run unless --execute)")
    g = fo.add_mutually_exclusive_group(required=True)
    g.add_argument("--dates")
    g.add_argument("--year", type=int)
    fo.add_argument("--month", type=int)
    fo.add_argument("--limit", type=int)
    fo.add_argument("--execute", action="store_true", help="really write the positions to MDB")
    rn2 = sub.add_parser("rename-date", help="republish parts whose names carry another date (dry-run unless --execute)")
    rn2.add_argument("--uids", required=True)
    rn2.add_argument("--execute", action="store_true")
    ce = sub.add_parser("censored", help="mark parts as censored: cut like the published part (splices)")
    ce.add_argument("--uids", required=True)
    ce.add_argument("--follow-full", action="store_true", help="the full lesson was censored, not the part: cut by the full")
    ce.add_argument("--stitch", action="store_true",
                    help="the part has content the recording lacks: stitch those spans in from the MDB files")
    nv = sub.add_parser("norav-virtual", help="virtual lessons without the Rav out of daily collections (dry-run unless --execute)")
    nv.add_argument("--year", type=int, required=True)
    nv.add_argument("--month", type=int)
    nv.add_argument("--execute", action="store_true")
    sub.add_parser("api", help="on-demand lesson endpoint (POST /lesson, GET /jobs/<id>) next to the month chain")
    fl = sub.add_parser("fix-late", help="published parts with a late-starting translation: Hebrew in front, replace both (dry-run unless --execute)")
    fl.add_argument("--uids")
    fl.add_argument("--file", help="file with part uids (first word of each line)")
    fl.add_argument("--execute", action="store_true")
    au = sub.add_parser("auto", help="unattended month(s): run, publish what passed, collections, exceptions list")
    au.add_argument("--year", type=int, required=True)
    au.add_argument("--month", type=int)
    co = sub.add_parser("collections", help="daily collections of a month from the recordings (dry-run unless --execute)")
    co.add_argument("--year", type=int, required=True)
    co.add_argument("--month", type=int)
    co.add_argument("--execute", action="store_true")
    lc = sub.add_parser("lesson-collection", help="units into one daily-lesson collection (dry-run unless --execute)")
    lc.add_argument("--units", required=True, help="unit uids in lesson order (named/positioned 1..n)")
    lc.add_argument("--into", required=True, help="uid of one of their daily collections, or 'new'")
    lc.add_argument("--film-date", required=True)
    lc.add_argument("--number", type=int, required=True)
    lc.add_argument("--include-special", action="store_true", help="units also leave their SPECIAL_LESSON collections")
    lc.add_argument("--execute", action="store_true")
    fd = sub.add_parser("fix-duration", help="unit duration of published parts = the HQ file (dry-run unless --execute)")
    g = fd.add_mutually_exclusive_group(required=True)
    g.add_argument("--dates")
    g.add_argument("--year", type=int)
    g.add_argument("--uids")
    fd.add_argument("--month", type=int)
    fd.add_argument("--limit", type=int)
    fd.add_argument("--execute", action="store_true")
    fm = sub.add_parser("from-mdb", help="parts with no recording: build mlt_s/mlt_o from their MDB files (user's call)")
    fm.add_argument("--uids", required=True, help="comma-separated part uids")
    args = ap.parse_args()
    run = time.strftime("%Y-%m-%d_%H-%M-%S")
    setup_logging(run)
    log.info("partcut %s run=%s", " ".join(sys.argv[1:]), run)
    if args.cmd == "api":
        from . import api
        return api.serve()
    res = {"cut": cmd_cut, "convert": cmd_convert, "register": cmd_register, "rebuild-o": cmd_rebuild_o, "lesson-map": cmd_lesson_map, "run": cmd_run,
     "fix-order": cmd_fix_order, "fix-duration": cmd_fix_duration, "rename-date": cmd_rename_date, "fix-late": cmd_fix_late, "lesson-collection": cmd_lesson_collection, "censored": cmd_censored, "norav-virtual": cmd_norav_virtual, "collections": cmd_collections, "auto": cmd_auto, "from-mdb": cmd_from_mdb}[args.cmd](args, run)
    if res is False:                    # a command that reports failure (auto, collections) -> non-zero exit
        sys.exit(1)


if __name__ == "__main__":
    main()
