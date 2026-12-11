"""MDB / WFDB access. Read helpers are used by step 1; register() only by step 2."""
import json
import re
import logging
import os
import time

import requests

from . import config

log = logging.getLogger("partcut.mdb")
_s = requests.Session()
_s.headers["Authorization"] = "Bearer " + config.token()

MEDIA_EXT = (".mp3", ".mp4", ".flv", ".wmv", ".mpg", ".m4a")


def real_date(row):
    """Date of the recording the part was cut from (Shabbat/holiday parts may carry another date in MDB)."""
    return (row.get("date_shift") or {}).get("recording_date") or row["date"]


def _get(path, **params):
    r = _s.get(config.MDB + "/rest" + path, params=params, timeout=60)
    r.raise_for_status()
    return r.json()


EXTRA_UIDS = set()   # units of other types to treat like parts (run --units), e.g. a whole weekly-portion lesson


def part_dates(start, end):
    """Dates that have LESSON_PART units in MDB (a part may be dated on a day with no recording of that name,
    e.g. 2010-09-19 parts of the Yom Kippur lesson - those days must be run too)."""
    units, page = [], 1
    while True:
        d = _get("/content_units/", content_type="LESSON_PART", start_date=start, end_date=end,
                 page_size=200, page_no=page)
        units += d.get("data") or []
        if len(units) >= d.get("total", 0) or not d.get("data"):
            break
        page += 1
    return {str((u.get("properties") or {}).get("film_date") or "")[:10] for u in units} - {""}


def list_parts(date):
    """LESSON_PART units filmed on `date` (+ EXTRA_UIDS of that date), with files and collection position."""
    units, page = [], 1
    while True:
        d = _get("/content_units/", content_type="LESSON_PART", start_date=date,
                 end_date=date, page_size=100, page_no=page)
        units += d.get("data") or []
        if len(units) >= d.get("total", 0) or not d.get("data"):
            break
        page += 1
    # weekly-portion lessons kept as program chapters (type 20) in a daily-lesson collection: treated as parts
    # (user, 2026-11-28: g7s88KmM / jYn5cZuL were missed)
    for u in _get("/content_units/", content_type="VIDEO_PROGRAM_CHAPTER", start_date=date, end_date=date,
                  page_size=100).get("data") or []:
        if u["uid"] in {x["uid"] for x in units}:
            continue
        cols = _get("/content_units/%d/collections/" % u["id"]) or []
        if not any(c["collection"]["type_id"] == 1 for c in cols):
            continue
        names = [f["name"].lower() for f in _get("/content_units/%d/files/" % u["id"]) or []]
        if any("parash" in n and "_rav_" in n for n in names):
            units.append(u)
    for uid in sorted(EXTRA_UIDS - {u["uid"] for u in units}):
        for u in _get("/content_units/", query=uid).get("data") or []:
            if u["uid"] == uid and str((u.get("properties") or {}).get("film_date", ""))[:10] == date:
                units.append(u)
    out = []
    for u in units:
        files = _get("/content_units/%d/files/" % u["id"]) or []
        cols = _get("/content_units/%d/collections/" % u["id"]) or []
        daily = [c for c in cols if c["collection"]["type_id"] == 1]
        i18n = u.get("i18n") or {}
        out.append({
            "id": u["id"], "uid": u["uid"],
            "title": (i18n.get("he") or i18n.get("en") or {}).get("name", ""),
            "mdb_duration": (u.get("properties") or {}).get("duration"),
            "secure": u.get("secure") or 0,     # marked sensitive by an editor: not published again (2026-12-10)
            "collection": daily[0]["collection"]["uid"] if daily else None,
            "position": daily[0]["position"] if daily else None,
            "files": files,
        })
    out.sort(key=lambda p: (p["collection"] or "", p["position"] if p["position"] is not None else 1e9, p["id"]))
    return out


CAPTURE_FILE = re.compile(r"_[tc]\d{10,13}[op]\.mp4$")


def is_capture_file(f):
    """a capture-workflow file on the unit (2022: ..._t1641181455o.mp4 / ...p.mp4 / ..._c1641171608128o.mp4, or the
    same without an extension), never an HQ version: our files end in .mp4 and carry a video_size"""
    name = f.get("name") or ""
    return bool(CAPTURE_FILE.search(name)) or \
        ("." not in name and not (f.get("properties") or {}).get("video_size"))


def has_hq_file(part):
    """The unit already has an HLS file: old ones on HLS_BASE, partcut's on files.kab.sh/hls, or our
    mlt_s/mlt_o files (published or not)."""
    for f in part["files"]:
        url = (f.get("properties") or {}).get("url") or ""
        if f.get("removed_at"):
            continue
        # capture-workflow masters/proxies on the unit (2022: mlt_o_..._t1641181455o.mp4 18 GB / ...p.mp4,
        # _c1641171608128o.mp4; unpublished, no url) are not an HQ version (user request 2026-12-11, zNzj94bs)
        if is_capture_file(f):
            continue
        if config.HLS_BASE.split("//")[1] in url or "files.kab.sh/hls/" in url or \
                f["name"].startswith(("mlt_s_", "mlt_o_")) and f["name"].endswith(".mp4") and "_full" not in f["name"]:
            return True
    return False


def media_candidates(part):
    """Original-language media for matching, best first: heb mp3 > heb mp4 > other heb > any *_o_*."""
    files = [f for f in part["files"] if f["name"].lower().endswith(MEDIA_EXT)]
    heb_o = any(f.get("language") == "he" and "_o_" in f["name"].lower() for f in files)

    def rank(f):
        n = f["name"].lower()
        he = f.get("language") == "he"
        # the original first (a congress abroad: rus_o, Hebrew only a translation), then Hebrew
        return (0 if "_o_" in n and (he or not heb_o) else 1 if he else 2,
                {".mp3": 0, ".mp4": 1}.get(os.path.splitext(n)[1], 2),
                -(f.get("size") or 0))
    files = [f for f in files if f.get("language") == "he" or "_o_" in f["name"]]
    return sorted(files, key=rank)


def is_norav(part):
    """Part without the Rav (all its original-language media named *_norav_*): out of scope (user, 2026-11-26)."""
    names = [f["name"].lower() for f in media_candidates(part)]
    return bool(names) and all("_norav_" in n for n in names)


# not lessons (user, 2026-11-30: "add the promo rule, non-lessons out of scope"): promos, clips, trailers,
# radio/TV reports, stories - by the content-type word in the file names (e.g. rus_o_rav_2010-09-07_promo_...,
# heb_o_norav_2010-09-16_radio-103_...), else by the title
NONLESSON_FILE = re.compile(r"_\d{4}-\d{2}-\d{2}_(promo|clip|trailer|radio|tv|story|reportage|kitei)[-_]", re.I)
NONLESSON_TITLE = re.compile(r"^\s*(פרומו|קליפ|טריילר|כתבה|אגדה לילדים|קיצור משיעור)")


# user 2026-12-11: "all the program_lesson-summary should be removed from lesson collections" - an edited summary
# of the lesson (pieces of the whole recording, e.g. PkSqMthW 2011-02-27), not a lesson part
SUMMARY_FILE = re.compile(r"_\d{4}-\d{2}-\d{2}_program_lesson-summary(?![a-z0-9])", re.I)


def is_nonlesson_names(names, title=""):
    names = [n for n in names if n]
    if names and all(NONLESSON_FILE.search(n) for n in names):
        return True
    if any(SUMMARY_FILE.search(n) for n in names):
        return True
    return bool(NONLESSON_TITLE.search(title or ""))


# user 2026-12-03 (eJRGdQr7, a congress booklet): a unit with files but no audio/video (texts, PDFs, images) is
# not a lesson and does not belong in a lesson collection
AV_EXT = (".mp3", ".mp4", ".m4a", ".wav", ".mpg", ".mpeg", ".mov", ".avi", ".wmv", ".flv", ".ogg", ".aac", ".m4v", ".mkv", ".webm")


def is_text_only(files):
    files = [f for f in files or [] if f.get("name")]
    return bool(files) and not any(f.get("type") in ("audio", "video") or f["name"].lower().endswith(AV_EXT)
                                   for f in files)


OUT_OF_SCOPE = ("skip_norav", "skip_nonlesson", "no_media")


def row_nonlesson(row):
    """state row (also ones recorded before the rule existed)"""
    return row.get("status") == "skip_nonlesson" or is_nonlesson_names([row.get("media_name")], row.get("title") or "")


def is_nonlesson(part):
    names = [f["name"] for f in part.get("files") or []]
    return is_text_only(part.get("files")) or is_nonlesson_names(names, part.get("title") or "")


def pick_media(part):
    c = media_candidates(part)
    return c[0] if c else None


def name_source(part):
    """File name the HQ name is derived from: heb video name, else picked media."""
    he = [f for f in part["files"] if f.get("language") == "he"]
    # a standard name (heb_o_rav_..., lang_x_...) first: an odd re-upload such as heb__rav_..._Zenzura.mp4
    # (2010-11-19 XDfwmiYz, censored copy) would name the part mlt__rav_..._Zenzura
    std = re.compile(r"^[a-z]{3}_[a-z]_[a-z]")
    for cand in ([f for f in he if f["name"].lower().endswith(".mp4") and std.match(f["name"].lower())],
                 [f for f in he if std.match(f["name"].lower())],
                 [f for f in he if f["name"].lower().endswith(".mp4")]):
        if cand:
            return cand[0]["name"]
    m = pick_media(part)
    return m["name"] if m else None


def download(file_uid, dest):
    if os.path.exists(dest) and os.path.getsize(dest) > 0:
        return dest
    tmp = dest + ".part"
    with requests.get("%s/%s" % (config.CDN, file_uid), stream=True, timeout=120) as r:
        r.raise_for_status()
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
    os.replace(tmp, dest)
    return dest


# ---------------------------------------------------------------- step 2 only

def register(row):
    """Register a moved HQ part file in MDB and WFDB. Returns {file_id, file_uid}."""
    y, m, d = row["date"].split("-")
    name = row["out_name"]
    src_id = "s%d" % int(time.time())
    url = "%s/%s/%s/%s/%s.mp4/master.m3u8" % (config.HLS_BASE, y, m, d, name)
    upload = {
        "station": config.STATION, "user": "operator@dev.com", "workflow_id": src_id,
        "duration": row["cut_duration"], "video_size": "PAL", "file_name": name,
        "sha1": row["sha1"], "size": row["size"], "created_at": int(time.time()),
        "mime_type": "video/mp4", "type": "video", "sub_type": "", "language": "zz", "url": url,
    }
    r = requests.post(config.MDB + "/operations/upload", json=upload, timeout=60)
    log.info("operations/upload %s -> %s %s", name, r.status_code, r.text[:300])
    r.raise_for_status()

    fd = requests.get(config.WFSRV_MDB + "/files/", params={"sha1": row["sha1"]}, timeout=60).json()
    f = (fd.get("data") or [None])[0]
    if not f:
        raise RuntimeError("file not found in MDB after upload: sha1=%s" % row["sha1"])

    r = _s.put("%s/rest/files/%d/" % (config.MDB, f["id"]), json={"content_unit_id": row["part_id"]}, timeout=60)
    log.info("attach file %s to unit %s -> %s", f["id"], row["part_id"], r.status_code)
    r.raise_for_status()

    src = {
        "sha1": row["sha1"], "source_id": src_id, "file_name": name, "date": row["date"],
        "line": {"lid": src_id, "uid": row["part_uid"], "unit_id": row["part_id"],
                 "content_type": "LESSON_PART", "collection_type": "DAILY_LESSON",
                 "language": "heb", "lecturer": "rav", "final_name": name,
                 "capture_date": row["date"], "require_test": False},
        "parent": {}, "wfstatus": {"converted": True},
        "source": {
            "parent": {"original_name": row["full_name"], "original_sha1": row.get("full_sha1")},
            "inpoints": [row["start"]], "outpoints": [row["end"]],
            "converted": {"file_uid": f["uid"], "file_id": f["id"], "file_name": name,
                          "duration": row["cut_duration"], "size": row["size"], "sha1": row["sha1"]},
        },
    }
    r = requests.put("%s/source/%s" % (config.WFDB, src_id), data=json.dumps(src),
                     headers={"Content-Type": "application/json"}, timeout=60)
    log.info("wfdb source %s -> %s", src_id, r.status_code)
    return {"file_id": f["id"], "file_uid": f["uid"], "url": url, "source_id": src_id}


DUP_PEAK = 0.98


def sure_match(r):
    """Both ends of the part found in its recording without doubt. Two such parts may overlap: the same content
    published twice is fine (user 2026-12-01, 2010-09-08 67nnI8hc / 2010-09-10 PxrpNWWT: "fine as a duplicate")."""
    if r.get("verified") or r.get("registered"):          # cut and checked against the published part
        return True
    ph = (r.get("xcorr_head") or [0])[0] or 0
    pt = (r.get("xcorr_tail") or [0])[0] or 0
    return min(ph, pt) >= DUP_PEAK


def same_content(a, b, tol=0.1, peak=0.95):
    """Two MDB units of the very same span (start, end and length within tol, e.g. 2012-08-31 6R52C37E mp4 /
    zurSKtFI mp3, head peaks 0.984/0.977): the same content published twice, fine like sure_match pairs."""
    def ok(r):
        return min((r.get("xcorr_head") or [0])[0] or 0, (r.get("xcorr_tail") or [0])[0] or 0) >= peak \
            or r.get("verified") or r.get("registered")
    try:
        return abs(a["start"] - b["start"]) <= tol and abs(a["end"] - b["end"]) <= tol \
            and abs((a.get("part_duration") or 0) - (b.get("part_duration") or 0)) <= tol and ok(a) and ok(b)
    except (KeyError, TypeError):
        return False


def fine_overlap(a, b):
    return (sure_match(a) and sure_match(b)) or same_content(a, b)
