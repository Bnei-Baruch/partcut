"""Daily-lesson collections of a month built from the recordings, then MDB made to match (user, 2026-11-30:
"publish and fix automatically when all checks pass").

Target, from LIVE MDB (never the collection lists cached in the state - they go stale after merges):
  - one recording = one lesson = one DAILY_LESSON collection: the recording's matched Rav parts in recording
    order, named/positioned 1..N (0 only for a preparation part), film_date = the recording's date;
  - Rav parts with no recording stay with the lesson of their collection neighbours (the matched part before
    them, else after them); those of a collection with no matched part at all form, per film_date, ONE
    lesson collection (user: "leave them, but organise them as one lesson collection with the correct date");
  - other units (full lesson, weekly portion, parts without the Rav, ...) stay where they are, after the parts;
  - collection "number" = lesson of the day 1..K in recording order (date, morning < plain/portion < evening,
    time in the recording); collections of unrecorded parts after them;
  - matched part units carry their recording's date (film_date);
  - a collection left empty is deleted (read back empty first); a SPECIAL_LESSON collection holding only
    parts of a recording that has a daily collection is emptied into it (user OK 2026-11-28, 9EMZ1chN).
Which existing collection becomes a lesson's collection: the one holding most of its parts (then the one
already dated right, then the oldest); a lesson with none gets a new collection.

Exceptions (a group of collections touched together is then left as it is and listed): two recordings of a
day whose order can't be told, a part with no recording between parts of two different lessons, parts of one
recording overlapping in time.

After writing: MDB is read again and the plan recomputed - it must come out with nothing left to do, every
matched part must sit in exactly one daily collection, one recording per collection, numbers 1..K per day.
A JSON snapshot of every touched collection is written before any change.
"""
import calendar
import datetime
import json
import logging
import os
import re
import time

from . import config, mdb
from .order import LESSON_PART, DAILY_LESSON, SPECIAL_LESSON, PREP, rec_key, _entries

log = logging.getLogger("partcut.reconcile")
OUT_OF_SCOPE = mdb.OUT_OF_SCOPE
UNMATCHED = ("no_match", "no_source", "no_full", "no_recording")
OVERLAP_TOL = 5.0


def _month(year, month):
    s = datetime.date(year, month, 1)
    e = datetime.date(year, month, calendar.monthrange(year, month)[1])
    return s, e


def _list_cols(ctype, start, end):
    out, page = [], 1
    while True:
        d = mdb._get("/collections/", content_type=ctype, start_date=str(start), end_date=str(end),
                     page_size=100, page_no=page)
        out += d.get("data") or []
        if not d.get("data") or len(out) >= d.get("total", 0):
            return out
        page += 1


def _rec_date(rec):
    return (re.search(r"\d{4}-\d{2}-\d{2}", rec) or [None])[0]


def _matched(r):
    return bool(r and r.get("start") is not None and r.get("full") and r.get("status") not in UNMATCHED
                and not mdb.row_nonlesson(r))


def anchor_uid(ents, i, scope):
    return next((x["uid"] for x in reversed(ents[:i]) if scope(x) == "matched"), None)


def _room(g, by_uid, anchor, row, e):
    """Could a part without a recording sit in this recording after `anchor`? Only where the recording has a
    gap at least as long as the part (minus 10%) - a recording fully covered by its parts has no room."""
    dur = (row or {}).get("part_duration") or 0
    if not dur:
        return True                                     # unknown length: neighbours decide
    rs = sorted((by_uid[u] for u in g["parts"]), key=lambda r: r["start"])
    full = rs[0].get("full_duration") or 0
    edges = [0.0] + [x for r in rs for x in (r["start"], r["end"])] + [full]
    gaps = [(edges[k], edges[k + 1]) for k in range(0, len(edges), 2)]
    if anchor in g["parts"]:
        i = [r["part_uid"] for r in rs].index(anchor)
        gaps = [gaps[i + 1]]
    else:
        gaps = [gaps[0]]
    return any(b - a >= 0.9 * dur for a, b in gaps)


def snapshot_cols(cols):
    return [{"id": c["id"], "uid": c["uid"], "type_id": c["type_id"], "properties": c.get("properties"),
             "entries": [(e["uid"], e["cu_id"], e["position"], e["name"]) for e in c["entries"]]} for c in cols]


def plan(state, year, month):
    """-> dict(cols=[target per collection], exceptions=[...], notes=[...])"""
    start, end = _month(year, month)
    win = (start - datetime.timedelta(days=3), end + datetime.timedelta(days=3))
    in_month = lambda d: d and str(start) <= str(d)[:10] <= str(end)
    by_uid = {r.get("part_uid"): r for r in state.values() if r.get("part_uid")}

    # ---- live collections: daily ones of the window + those holding the month's matched parts
    cols = {}
    for c in _list_cols("DAILY_LESSON", *win):
        cols[c["id"]] = c
    # a recording belongs to the month by its own date, or by its parts' MDB date (2012-09-01 Shabbat morning:
    # all three parts dated 2012-08-31 in MDB, one of them filed in the Friday lesson's collection)
    recs_in = {os.path.basename(r["full"]) for r in by_uid.values() if _matched(r) and
               (in_month(_rec_date(os.path.basename(r["full"]))) or in_month(r.get("date")))}
    month_rows = [r for r in by_uid.values() if _matched(r) and os.path.basename(r["full"]) in recs_in]
    other_cols = {}                                     # unit uid -> types of all its collections
    for r in month_rows:
        for x in mdb._get("/content_units/%d/collections/" % r["part_id"]) or []:
            c = x["collection"]
            other_cols.setdefault(r["part_uid"], set()).add(c["type_id"])
            if c["type_id"] in (DAILY_LESSON, SPECIAL_LESSON):
                cols.setdefault(c["id"], c)
    for c in cols.values():
        c["entries"] = _entries(c["id"])
        c["props"] = dict(c.get("properties") or {})
        c["fd"] = str(c["props"].get("film_date") or "")[:10]
    # units never run (not in the state, e.g. a day without a recording): norav / non-lesson by their MDB files
    unknown_out = set()
    for c in cols.values():
        for e in c["entries"]:
            r0 = by_uid.get(e["uid"])
            if e["type_id"] == LESSON_PART and (not r0 or r0.get("status") == "no_media") \
                    and e["uid"] not in unknown_out:
                files = mdb._get("/content_units/%d/files/" % e["cu_id"]) or []
                part = {"uid": e["uid"], "files": files, "title": e["title"]}
                if mdb.is_norav(part) or mdb.is_nonlesson(part):
                    unknown_out.add(e["uid"])
    titles = {e["uid"]: e["title"] for c in cols.values() for e in c["entries"]}
    types = {e["uid"]: e["type_id"] for c in cols.values() for e in c["entries"]}

    # ---- recordings of the month and their parts
    def rec_of(uid):
        r = by_uid.get(uid)
        return os.path.basename(r["full"]) if _matched(r) else None
    groups = {}                                         # recording -> {"parts": [uid...]}
    for r in month_rows:
        groups.setdefault(os.path.basename(r["full"]), {"parts": []})["parts"].append(r["part_uid"])
    exceptions, notes = [], []
    for rec, g in groups.items():
        g["parts"].sort(key=lambda u: by_uid[u]["start"])
        rs = [by_uid[u] for u in g["parts"]]
        for a, b in zip(rs, rs[1:]):
            if b["start"] < a["end"] - OVERLAP_TOL and mdb.fine_overlap(a, b):
                notes.append("%s: parts %s and %s overlap %.0f s - the same content published twice (fine)" % (
                    rec, a["part_uid"], b["part_uid"], a["end"] - b["start"]))
            elif b["start"] < a["end"] - OVERLAP_TOL:
                # verified parts may overlap (user 2026-12-25, fine_overlap above); an unsure one is maybe not from
                # this recording at all (2012-01-12 o1NvdIlj: only the opening jingle matched) - never moved into it
                exceptions.append({"kind": "overlap", "recording": rec, "parts": [a["part_uid"], b["part_uid"]],
                                   "text": "parts %s and %s of %s overlap in time (%.0f s)" % (
                                       a["part_uid"], b["part_uid"], rec, a["end"] - b["start"])})

    # a recording filed only in other collections (special lesson, holiday, ...) is not a daily lesson in MDB:
    # left as it is (a daily collection is created only for parts that are in no collection at all)
    for rec in list(groups):
        ts = set().union(*[other_cols.get(u, set()) for u in groups[rec]["parts"]])
        if ts and DAILY_LESSON not in ts:
            notes.append("%s: only in collection types %s, no daily collection - left as it is" % (rec, sorted(ts)))
            del groups[rec]

    # ---- every Rav lesson part in a daily collection: which lesson it belongs to
    def nonlesson(e):
        r = by_uid.get(e["uid"])
        if e["uid"] in unknown_out and not (r and mdb.row_nonlesson(r)):
            files = mdb._get("/content_units/%d/files/" % e["cu_id"]) or []
            return mdb.is_nonlesson({"files": files, "title": e.get("title") or ""})
        return (r and mdb.row_nonlesson(r)) or mdb.is_nonlesson_names([], e.get("title") or "")
    def scope(e):
        if e["type_id"] != LESSON_PART:                 # e.g. a whole weekly-portion unit cut from its recording
            return "matched" if rec_of(e["uid"]) else "other"
        r = by_uid.get(e["uid"])
        if (r and (r.get("status") in OUT_OF_SCOPE or mdb.row_nonlesson(r))) or e["uid"] in unknown_out or \
                mdb.is_nonlesson_names([], e.get("title") or ""):
            return "other"
        return "matched" if rec_of(e["uid"]) else "unmatched"
    owner_of = {}                                       # unit uid -> recording (or None)
    orphans = {}                                        # film_date -> [(collection, entry)]
    for c in cols.values():
        if c["type_id"] != DAILY_LESSON:
            continue
        ents = sorted(c["entries"], key=lambda e: (e["position"] if e["position"] is not None else 10 ** 6, str(e["name"])))
        for i, e in enumerate(ents):
            if scope(e) != "unmatched":
                continue
            prev = next((rec_of(x["uid"]) for x in reversed(ents[:i]) if scope(x) == "matched"), None)
            nxt = next((rec_of(x["uid"]) for x in ents[i + 1:] if scope(x) == "matched"), None)
            if prev and nxt and prev != nxt:
                exceptions.append({"kind": "unplaced", "parts": [e["uid"]], "collections": [c["uid"]],
                                   "text": "part %s (%s) has no recording and sits between lessons %s and %s in %s" % (
                                       e["uid"], e["title"][:40], prev, nxt, c["uid"])})
                owner_of[e["uid"]] = None
                continue
            rec = prev or nxt
            if rec and rec in groups and not _room(groups[rec], by_uid, anchor_uid(ents, i, scope), by_uid.get(e["uid"]), e):
                # probably not of this lesson, but where it belongs is not known: left in place, listed
                exceptions.append({"kind": "foreign", "parts": [e["uid"]], "collections": [c["uid"]], "noblock": True,
                                   "text": "part %s (%s) has no recording and does not fit in lesson %s (no gap that "
                                           "long) - probably another lesson, left in %s" % (
                                               e["uid"], e["title"][:40], rec, c["uid"])})
                owner_of[e["uid"]] = None
                continue
            if rec and rec in groups:
                owner_of[e["uid"]] = rec
                g = groups[rec]
                anchor = next((x["uid"] for x in reversed(ents[:i]) if scope(x) == "matched"), None)
                g.setdefault("extra", []).append((e["uid"], anchor))
            # parts of a collection with no recorded part: the collection stays as it is (user 2026-12-01:
            # separate collections of unrecorded parts can be separate lessons, e.g. 2010-08-28 morning/evening)

    # ---- which collection becomes each lesson's collection
    holding = {}                                        # recording -> {col id: count}
    for c in cols.values():
        for e in c["entries"]:
            rec = rec_of(e["uid"]) if scope(e) == "matched" else owner_of.get(e["uid"])
            if rec in groups and c["type_id"] == DAILY_LESSON:
                holding.setdefault(rec, {}).setdefault(c["id"], 0)
                holding[rec][c["id"]] += 1
    cand = sorted(((n, cid, rec) for rec, h in holding.items() for cid, n in h.items()),
                  key=lambda x: (-x[0], cols[x[1]]["fd"] != _rec_date(x[2]), x[1]))
    owner, taken = {}, set()
    for n, cid, rec in cand:
        if rec in owner or cid in taken:
            continue
        owner[rec], taken = cid, taken | {cid}
    # unrecorded parts: one collection per film_date (the one holding most of them, then the oldest)
    orphan_owner = {}
    for fd, lst in orphans.items():
        cnt = {}
        for c, e in lst:
            if c["id"] not in taken:
                cnt[c["id"]] = cnt.get(c["id"], 0) + 1
        if cnt:
            cid = sorted(cnt, key=lambda k: (-cnt[k], k))[0]
            orphan_owner[fd] = cid
            taken.add(cid)
        else:
            orphan_owner[fd] = "new:orphans:%s" % fd

    # ---- target content per collection
    target = {}                                         # col id or "new:..." -> list of unit uids in order
    for rec, g in sorted(groups.items(), key=lambda kv: rec_key(kv[0])):
        cid = owner.get(rec) or "new:%s" % rec
        rows = list(g["parts"])
        last = {}                                       # anchor -> last part put after it (keeps their order)
        extra = sorted(g.get("extra", []), key=lambda ua: ua[1] is not None or not PREP.search(titles.get(ua[0], "")))
        for uid, anchor in extra:                       # unrecorded parts right after the part before them (prep first)
            after = last.get(anchor, anchor)
            rows.insert(rows.index(after) + 1 if after in rows else 0, uid)
            last[anchor] = uid
        target[cid] = {"units": rows, "recording": rec, "film_date": _rec_date(rec),
                       "first": by_uid[g["parts"][0]]["start"]}
    for fd, cid in orphan_owner.items():
        lst = sorted(orphans[fd], key=lambda ce: (not PREP.search(ce[1]["title"] or ""), ce[0]["props"].get("number") or 99, ce[0]["id"],
                                                  ce[1]["position"] if ce[1]["position"] is not None else 10 ** 6))
        target[cid] = {"units": [e["uid"] for c, e in lst], "recording": None, "film_date": fd}
        if len({c["id"] for c, e in lst}) > 1:
            notes.append("%s: parts without a recording from %d collections -> one lesson collection" % (
                fd, len({c["id"] for c, e in lst})))
    placed = {u for t in target.values() for u in t["units"]}
    # what stays: other units of each collection (and parts we do not move)
    for cid, c in cols.items():
        keep = [e["uid"] for e in sorted(c["entries"], key=lambda e: (e["position"] if e["position"] is not None else 10 ** 6, str(e["name"])))
                if e["uid"] not in placed]
        if c["type_id"] == SPECIAL_LESSON or (not in_month(c["fd"]) and not any(e["uid"] in placed for e in c["entries"])):
            if c["type_id"] != SPECIAL_LESSON:          # another month's collection: not ours to reorder
                target.setdefault(cid, {"units": keep, "recording": None, "film_date": c["fd"], "keep_all": True})
                continue
            target.setdefault(cid, {"units": [], "recording": None, "film_date": c["fd"], "special": True})
            moved = [e["uid"] for e in c["entries"] if e["uid"] in placed]
            # emptied into the daily lesson only when it holds nothing but parts of lessons placed here
            if keep:
                target[cid]["units"] = keep + moved
                target[cid]["keep_all"] = True
            continue
        if c["type_id"] == DAILY_LESSON and in_month(c["fd"]):
            gone = [u for u in keep if nonlesson(next(e for e in c["entries"] if e["uid"] == u))]
            # user 2026-12-03 (aH9KN0Rs, 0HpPULzd): out even when it is the unit's only collection (empties deleted)
            if gone:
                notes.append("%s: not lessons, out of the daily collection: %s" % (c["uid"], gone))
                keep = [u for u in keep if u not in gone]
        if cid in target:
            target[cid]["units"] += keep
        else:
            # nothing of ours in it (e.g. only parts without the Rav): left exactly as it is
            untouched = c["type_id"] == DAILY_LESSON and len(keep) == len(c["entries"])
            target[cid] = {"units": keep, "recording": None, "film_date": c["fd"], "keep_all": untouched}

    # ---- numbers per day
    def first(cid):
        t = target[cid]
        if t.get("recording"):
            # recordings the name can't order (e.g. a holiday lesson next to the daily one): MDB's current order
            c = cols.get(cid)
            return (0, rec_key(t["recording"]), (c["props"].get("number") or 99) if c else 99, t["first"])
        c = cols.get(cid)
        return (1, (c["props"].get("number") or 99) if c else 99, cid if isinstance(cid, int) else 10 ** 9)
    def is_lesson(cid):
        t = target[cid]
        return not t.get("special") and any(
            types.get(u, LESSON_PART) == LESSON_PART and scope_u(u) in ("matched", "unmatched") or
            u in placed and scope_u(u) == "matched" for u in t["units"])
    def scope_u(u):
        if types.get(u, LESSON_PART) != LESSON_PART:
            return "matched" if rec_of(u) else "other"
        r = by_uid.get(u)
        if (r and (r.get("status") in OUT_OF_SCOPE or mdb.row_nonlesson(r))) or u in unknown_out or \
                mdb.is_nonlesson_names([], titles.get(u, "")):
            return "other"
        return "matched" if rec_of(u) else "unmatched"
    days = {}
    for cid, t in target.items():
        if is_lesson(cid) and in_month(t["film_date"]):
            days.setdefault(t["film_date"], []).append(cid)
    for fd, cids in days.items():
        recs = [target[c]["recording"] for c in cids if target[c]["recording"]]
        keys = [rec_key(r) for r in recs]
        tied = [c for c in cids if target[c]["recording"] and keys.count(rec_key(target[c]["recording"])) > 1]
        nums = [(cols[c]["props"].get("number") if c in cols else None) for c in tied]
        if tied and (None in nums or len(set(nums)) < len(nums)):
            exceptions.append({"kind": "order", "collections": [c for c in cids], "date": fd,
                               "text": "%s: order of the recordings %s can't be told" % (fd, recs)})
        order = sorted(cids, key=first)
        # a collection holding only parts out of scope (norav) is not ours, but it keeps its place in the day
        held = sorted(((cols[c]["props"].get("number"), c) for c in cols
                       if cols[c]["type_id"] == DAILY_LESSON and cols[c]["fd"] == fd and c not in cids
                       and cols[c]["props"].get("number") and any(e["type_id"] == LESSON_PART for e in cols[c]["entries"])
                       and all(scope_u(e["uid"]) == "other" for e in cols[c]["entries"] if e["type_id"] == LESSON_PART)))
        for num, c in held:
            order.insert(min(num - 1, len(order)), ("held", c))
        for n, cid in enumerate(order, start=1):
            if isinstance(cid, tuple):
                if cols[cid[1]]["props"].get("number") != n:
                    notes.append("%s (parts without the Rav) keeps number %s; the day's numbering moves around it" % (
                        cols[cid[1]]["uid"], cols[cid[1]]["props"].get("number")))
                continue
            target[cid]["number"] = n

    # ---- the plan: per collection what changes
    unit_ids = {e["uid"]: e["cu_id"] for c in cols.values() for e in c["entries"]}
    for u in by_uid:
        if by_uid[u].get("part_id"):
            unit_ids.setdefault(u, by_uid[u]["part_id"])
    unit_fd = {e["uid"]: str(e.get("film_date") or "")[:10] for c in cols.values() for e in c["entries"]}
    for u in {u for t in target.values() if t.get("recording") for u in t["units"]}:
        if u not in unit_fd and unit_ids.get(u):    # in no collection yet (2012-11-17 HzdU1XR5): the date is the unit's own
            cu = mdb._get("/content_units/%d/" % unit_ids[u]) or {}
            unit_fd[u] = str((cu.get("properties") or {}).get("film_date") or "")[:10]
    res = []
    for cid, t in target.items():
        c = cols.get(cid)
        now = {e["uid"]: (e["position"], e["name"]) for e in (c["entries"] if c else [])}
        parts = [u for u in t["units"] if scope_u(u) != "other"]
        rest = [u for u in t["units"] if u not in parts]
        k = 0 if parts and PREP.search(titles.get(parts[0], "")) else 1
        rows = []
        for u in parts + rest:
            if t.get("keep_all"):
                pos, name = now[u]
            else:
                pos, name = k, (str(k) if u in parts else (now.get(u) or (k, ""))[1])
                k += 1
            rows.append({"uid": u, "cu_id": unit_ids.get(u), "title": titles.get(u, ""), "position": pos, "name": name,
                         "now": now.get(u), "from": None if u in now else next(
                             (x["uid"] for x in cols.values() if any(e["uid"] == u for e in x["entries"])), None)})
        p = {"col": cid if isinstance(cid, int) else None, "key": cid, "uid": c["uid"] if c else None,
             "type_id": c["type_id"] if c else DAILY_LESSON, "recording": t.get("recording"), "rows": rows,
             "film_date_now": c["fd"] if c else None, "number_now": c["props"].get("number") if c else None,
             "film_date": t["film_date"] if t.get("recording") or t.get("film_date") else None,
             "number": t.get("number"), "special": bool(t.get("special"))}
        removed = [u for u in now if u not in t["units"]]
        p["remove"] = [(u, now[u]) for u in removed]
        p["delete"] = bool(c) and not t["units"]
        p["create"] = not c and bool(t["units"])
        p["unit_dates"] = [(u, unit_ids[u], unit_fd.get(u), t["film_date"]) for u in parts
                           if t.get("recording") and rec_of(u) and unit_fd.get(u) and unit_fd.get(u) != t["film_date"]]
        changes = []
        if p["create"]:
            changes.append("new collection")
        if p["delete"]:
            changes.append("delete (empty)")
        if not p["special"] and not p["delete"]:
            if t.get("recording") and p["film_date"] != p["film_date_now"]:
                changes.append("film_date %s -> %s" % (p["film_date_now"], p["film_date"]))
            if p["number"] is not None and p["number"] != p["number_now"]:
                changes.append("number %s -> %s" % (p["number_now"], p["number"]))
        for x in rows:
            if x["now"] != (x["position"], x["name"]):
                changes.append("%s %s" % (x["uid"], "in from %s" % x["from"] if x["now"] is None else
                                          "pos/name %s -> %s" % (x["now"], (x["position"], x["name"]))))
        for u, pn in p["remove"]:
            changes.append("%s out" % u)
        for u, _, a, b in p["unit_dates"]:
            changes.append("%s film_date %s -> %s" % (u, a, b))
        p["changes"] = changes
        res.append(p)

    # ---- connected groups (collections exchanging parts) - an exception blocks its whole group
    link = {}
    def find(x):
        while link.get(x, x) != x:
            x = link[x]
        return x
    for p in res:
        for x in p["rows"]:
            if x["from"]:
                src = next(q["key"] for q in res if q["uid"] == x["from"])
                link[find(src)] = find(p["key"])
    for ex in exceptions:
        keys = set()
        for u in ex.get("parts", []):
            keys |= {q["key"] for q in res if any(x["uid"] == u for x in q["rows"]) or any(r[0] == u for r in q["remove"])}
        for cu in ex.get("collections", []):
            keys |= {q["key"] for q in res if q["key"] == cu or q["uid"] == cu}
        ex["blocked"] = set() if ex.get("noblock") else {find(k) for k in keys}
    blocked = set().union(*[ex["blocked"] for ex in exceptions]) if exceptions else set()
    for p in res:
        p["blocked"] = find(p["key"]) in blocked
        p["group"] = find(p["key"])
    res.sort(key=lambda p: (p["film_date"] or p["film_date_now"] or "", p["number"] or 99, str(p["key"])))
    return {"cols": res, "exceptions": exceptions, "notes": notes, "snapshot": snapshot_cols(list(cols.values())),
            "month": "%d-%02d" % (year, month)}


def show(pl):
    out = ["collections %s: %d, to change %d, blocked by exceptions %d" % (
        pl["month"], len(pl["cols"]), sum(1 for p in pl["cols"] if p["changes"] and not p["blocked"]),
        sum(1 for p in pl["cols"] if p["changes"] and p["blocked"]))]
    for p in pl["cols"]:
        if not p["rows"] and not p["changes"]:
            continue
        head = "%s %s #%s %s%s" % (p["uid"] or "NEW", p["film_date"] or p["film_date_now"], p["number"] or "-",
                                   p["recording"] or ("special" if p["special"] else "(no recording)"),
                                   "  BLOCKED" if p["blocked"] and p["changes"] else "")
        out.append(("* " if p["changes"] else "  ") + head)
        for c in p["changes"]:
            out.append("      ~ " + c)
        for x in p["rows"]:
            out.append("      %s %-4s %s" % (x["uid"], x["name"], x["title"][:60]))
    if pl["notes"]:
        out += ["", "notes:"] + ["  " + n for n in pl["notes"]]
    if pl["exceptions"]:
        out += ["", "EXCEPTIONS (left as they are):"] + ["  - " + e["text"] for e in pl["exceptions"]]
    return "\n".join(out)


def _post(path, payload):
    r = mdb._s.post("%s/rest%s" % (config.MDB, path), json=payload, timeout=60)
    r.raise_for_status()
    return r.json() if r.content else None


def _put(path, payload):
    mdb._s.put("%s/rest%s" % (config.MDB, path), json=payload, timeout=60).raise_for_status()


def _delete(path):
    mdb._s.delete("%s/rest%s" % (config.MDB, path), timeout=60).raise_for_status()


def _ori_lang(recording):
    """MDB original_language of a lesson by its recording: mltrus_s_... (a congress taught in Russian) -> ru"""
    import re
    from . import tracks
    m = re.match(r"^mlt([a-z]{3})_s_", os.path.basename(recording or ""))
    return next((k for k, v in tracks.ISO.items() if m and v == m.group(1)), "he")


def execute(pl):
    """Write the unblocked changes: create, add, then remove from the sources, then positions, properties,
    unit dates, then delete emptied collections. -> list of lines"""
    out = []
    todo = [p for p in pl["cols"] if p["changes"] and not p["blocked"]]
    for p in todo:                                       # 1. new collections
        if p["create"]:
            props = {"film_date": p["film_date"], "original_language": _ori_lang(p.get("recording"))}
            if p["number"]:
                props["number"] = p["number"]
            c = _post("/collections/", {"type_id": DAILY_LESSON, "properties": props})
            p["col"], p["uid"] = c["id"], c["uid"]
            out.append("created %s %s" % (c["uid"], props))
    for p in todo:                                       # 2. parts in (moved ones)
        add = [x for x in p["rows"] if x["now"] is None]
        if any(not x["cu_id"] for x in add):
            raise RuntimeError("%s: unit id unknown for %s" % (p["uid"], [x["uid"] for x in add if not x["cu_id"]]))
        if add and p["col"]:
            _post("/collections/%d/content_units/" % p["col"],
                  [{"content_unit_id": x["cu_id"], "name": x["name"], "position": x["position"]} for x in add])
            here = {e["uid"] for e in _entries(p["col"])}
            miss = [x["uid"] for x in add if x["uid"] not in here]
            if miss:
                raise RuntimeError("%s: %s missing after adding them - stopped before removing anything" % (p["uid"], miss))
    cu_of = {e[0]: e[1] for c in pl["snapshot"] for e in c["entries"]}   # uid -> unit id (also units leaving)
    for p in todo:                                       # 3. out of their old collections
        for u, _ in p["remove"]:
            cu = cu_of[u]
            _delete("/collections/%d/content_units/%d" % (p["col"], cu))
    for p in todo:                                       # 4. positions, names, properties, unit dates
        if p["delete"]:
            continue
        for x in p["rows"]:
            if x["now"] is not None and x["now"] != (x["position"], x["name"]):
                _put("/collections/%d/content_units/%d" % (p["col"], x["cu_id"]), {"name": x["name"], "position": x["position"]})
        props = {}
        if not p["special"] and p["recording"] and p["film_date"] != p["film_date_now"]:
            props["film_date"] = p["film_date"]
        if not p["special"] and p["number"] is not None and p["number"] != p["number_now"]:
            props["number"] = p["number"]
        if props and not p["create"]:
            _put("/collections/%d/" % p["col"], {"properties": props})
        for u, cu, a, b in p["unit_dates"]:
            _put("/content_units/%d/" % cu, {"properties": {"film_date": b}})
    for p in todo:                                       # 5. emptied collections
        if p["delete"]:
            left = _entries(p["col"])
            if left:
                raise RuntimeError("%s not empty (%s) - not deleted" % (p["uid"], [e["uid"] for e in left]))
            _delete("/collections/%d/" % p["col"])
            out.append("deleted %s (empty)" % p["uid"])
    for p in todo:
        out.append("%s: %s" % (p["uid"], "; ".join(p["changes"])))
    return out


def check(state, year, month):
    """MDB as it is now against the rules -> list of problems (empty = all good)"""
    pl = plan(state, year, month)
    probs = ["still to change: %s %s" % (p["uid"], p["changes"]) for p in pl["cols"] if p["changes"] and not p["blocked"]]
    by_uid = {r.get("part_uid"): r for r in state.values() if r.get("part_uid")}
    seen = {}
    month = pl["month"]
    for p in pl["cols"]:
        if p["special"] or p["delete"] or (p["film_date"] or p["film_date_now"] or "")[:7] != month:
            continue                                    # other months' collections are checked with their month
        recs = {os.path.basename(by_uid[x["uid"]]["full"]) for x in p["rows"] if _matched(by_uid.get(x["uid"]))}
        if len(recs) > 1:
            probs.append("%s holds %d recordings %s" % (p["uid"], len(recs), sorted(recs)))
        for x in p["rows"]:
            if _matched(by_uid.get(x["uid"])):
                seen.setdefault(x["uid"], []).append(p["uid"])
    probs += ["%s in %d daily collections %s" % (u, len(c), c) for u, c in seen.items() if len(c) > 1]
    days = {}
    for p in pl["cols"]:
        if p["number"] is not None:
            days.setdefault(p["film_date"], []).append(p["number"])
    probs += ["%s numbers %s" % (d, sorted(n)) for d, n in days.items() if sorted(n) != list(range(1, len(n) + 1))]
    return probs, pl


def run(state, year, month, execute_=False, reports=None):
    """plan -> (execute -> check). -> (ok, report path)"""
    reports = reports or config.REPORTS
    stamp = time.strftime("%Y-%m-%d_%H-%M-%S")
    base = os.path.join(reports, "collections_%d-%02d_%s" % (year, month, stamp))
    pl = plan(state, year, month)
    text = show(pl)
    with open(base + "_snapshot.json", "w") as f:
        json.dump(pl["snapshot"], f, ensure_ascii=False, indent=1)
    lines = [text]
    ok = True
    if execute_:
        try:
            lines += ["", "WRITTEN:"] + execute(pl)
        except Exception as e:
            log.exception("collections %d-%02d: write failed", year, month)
            lines += ["", "WRITE FAILED: %s (snapshot %s_snapshot.json)" % (e, base)]
            ok = False
        # a unit whose MDB date changed is processed under its new date from now on (2010-09: hpZQdFls,
        # 9yYrT99q, IjfdD5Ze were left out of reruns of their old dates)
        from .cli import save_state
        moved = {u: b for p in pl["cols"] if p["changes"] and not p["blocked"] for u, cu, a, b in p["unit_dates"]}
        for u, b in moved.items():
            k = next((k for k, r in state.items() if r.get("part_uid") == u), None)
            if k and state[k].get("date") != b:
                state[k]["date"] = b
        if moved:
            save_state(state)
        probs, _ = check(state, year, month)
        lines += ["", "CHECK after writing: %s" % ("OK" if not probs else "%d problem(s)" % len(probs))] + \
                 ["  ! " + x for x in probs]
        ok = ok and not probs
    with open(base + ".txt", "w") as f:
        f.write("\n".join(lines) + "\n")
    with open(base + "_exceptions.json", "w") as f:
        json.dump([{k: v for k, v in e.items() if k != "blocked"} for e in pl["exceptions"]], f, ensure_ascii=False, indent=1)
    return ok, base + ".txt", pl
