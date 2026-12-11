"""On-demand lesson endpoint (user 2026-12-11: "one lesson that we need for playout from time to time ... some
endpoint for this to run in parallel with our main process").

    POST /lesson   {"ref": "<kabbalahmedia link or uid>"}   header  Authorization: Bearer <token>
                   -> 202 {"job": id, "parts": [...], "dates": [...]}
    GET  /jobs/<id>   job status + per-part result          (token)
    GET  /jobs        recent jobs                           (token)
    GET  /health      no token

A ref is a lesson part (content unit) or a collection (all its LESSON_PART units). The job runs the same pipeline as
the month chain for the parts' dates (convert if needed, cut, verify, build) and publishes the requested parts that
verified. One job at a time. A month the chain is processing right now: the job waits until the chain finished it
(the same dates are never run twice at once). A month the chain already finished: that month's collections are
fixed after publishing; a later month's collections are left to the chain.

Token: file config.API_TOKEN_FILE (created on first start, mode 600), never logged.
Run:   ./parts.sh api            (port PARTCUT_API_PORT, default 8091)
"""
import datetime
import hmac
import json
import logging
import os
import re
import secrets
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from . import config, mdb

log = logging.getLogger("partcut.api")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
JOBS = os.path.join(config.CACHE, "api_jobs.json")
LOGS = os.path.join(config.REPORTS, "api")
STATE = os.path.join(config.CACHE, "state.json")
CHAIN_LOG = os.path.join(config.REPORTS, "pilot_auto.out")
TOKEN_FILE = os.environ.get("PARTCUT_API_TOKEN_FILE", os.path.join(ROOT, ".api_token"))
MAX_PARTS = 20
UID = re.compile(r"^[A-Za-z0-9]{8}$")
_lock = threading.Lock()
_wake = threading.Event()


# ---------------------------------------------------------------- jobs file
def _load():
    try:
        with open(JOBS) as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def _save(jobs):
    tmp = JOBS + ".tmp"
    with open(tmp, "w") as f:
        json.dump(jobs, f, ensure_ascii=False, indent=1)
    os.replace(tmp, JOBS)


def _update(jid, **kw):
    with _lock:
        jobs = _load()
        jobs[jid].update(kw)
        _save(jobs)
        return jobs[jid]


def _now():
    return datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


# ---------------------------------------------------------------- resolve a ref
def ref_uid(ref):
    """uid from a kabbalahmedia link (.../cu/<uid>, .../c/<uid>, ?c=..) or a bare uid"""
    ref = (ref or "").strip()
    if UID.match(ref):
        return ref
    parts = [p for p in re.split(r"[/?&=#]", ref) if p]
    for p in reversed(parts):
        if UID.match(p):
            return p
    raise ValueError("no 8-character uid in %r" % ref[:200])


def _unit_part(u):
    return {"uid": u["uid"], "date": str((u.get("properties") or {}).get("film_date") or "")[:10],
            "type_id": u.get("type_id")}


def resolve(ref):
    """-> {"kind": "part"|"collection", "uid", "parts": [{uid, date}]}"""
    uid = ref_uid(ref)
    for u in mdb._get("/content_units/", query=uid).get("data") or []:
        if u["uid"] == uid:
            if u.get("type_id") not in (11, 20):
                raise ValueError("%s is a content unit of type %s, not a lesson part" % (uid, u.get("type_id")))
            return {"kind": "part", "uid": uid, "parts": [_unit_part(u)]}
    for c in mdb._get("/collections/", query=uid).get("data") or []:
        if c["uid"] == uid:
            units = [x["content_unit"] for x in mdb._get("/collections/%d/content_units/" % c["id"]) or []
                     if (x.get("content_unit") or {}).get("type_id") == 11]
            if not units:
                raise ValueError("collection %s has no lesson parts" % uid)
            if len(units) > MAX_PARTS:
                raise ValueError("collection %s has %d lesson parts (max %d per request - ask for a lesson, "
                                 "not a whole series)" % (uid, len(units), MAX_PARTS))
            return {"kind": "collection", "uid": uid, "parts": [_unit_part(u) for u in units]}
    raise ValueError("%s: no content unit or collection with this uid in MDB" % uid)


# ---------------------------------------------------------------- the chain
def _chain_lines():
    """the chain's own '=== <date> auto YYYY-MM [done|STOPPED]' lines (the log also has register '=== ' lines)"""
    try:
        out = subprocess.run(["grep", "-E", r"^=== .* auto [0-9]{4}-[0-9]{2}", CHAIN_LOG],
                             capture_output=True, text=True).stdout
    except OSError:
        return []
    return out.splitlines()


def chain_month():
    """'YYYY-MM' the month chain is processing now, or None"""
    for l in reversed(_chain_lines()[-5:]):
        m = re.search(r" auto (\d{4}-\d{2})( (done|STOPPED.*))?$", l.strip())
        if m:
            return None if m.group(2) else m.group(1)
    return None


def chain_done_months():
    return {m.group(1) for m in (re.search(r" auto (\d{4}-\d{2}) done$", l.strip()) for l in _chain_lines()) if m}


# ---------------------------------------------------------------- the worker
def _state_rows(uids):
    try:
        with open(STATE) as f:
            s = json.load(f)
    except (OSError, ValueError):
        s = {}
    out = {}
    for u in uids:
        r = s.get(u) or {}
        out[u] = {"status": r.get("status"), "verified": bool(r.get("verified")),
                  "published": bool(r.get("registered")), "hq_name": r.get("o_name"),
                  "reason": (r.get("verify_fail") or r.get("reason") or "")[:300],
                  "warnings": r.get("warnings") or []}
    return out


def _step(jid, logf, args):
    _update(jid, step=" ".join(args[:2]))
    with open(logf, "a") as f:
        f.write("=== %s ./parts.sh %s\n" % (_now(), " ".join(args)))
        f.flush()
        rc = subprocess.run(["./parts.sh"] + args, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT).returncode
        f.write("=== %s exit %d\n" % (_now(), rc))
    return rc


def run_job(jid):
    job = _load()[jid]
    uids = [p["uid"] for p in job["parts"]]
    dates = sorted({p["date"] for p in job["parts"] if p["date"]})
    logf = os.path.join(LOGS, "%s.log" % jid)
    rows = _state_rows(uids)
    if all(r["published"] for r in rows.values()):
        _update(jid, status="done", finished=_now(), result=rows, note="already published")
        return
    months = sorted({d[:7] for d in dates})
    while chain_month() in months:                     # the chain is on these dates right now: never twice at once
        _update(jid, status="waiting", step="the month chain is processing %s - waiting for it" % chain_month())
        time.sleep(120)
        rows = _state_rows(uids)
        if all(r["published"] for r in rows.values()):
            _update(jid, status="done", finished=_now(), result=rows, note="published by the month chain")
            return
    _update(jid, status="running", started=_now())
    _step(jid, logf, ["run", "--dates", ",".join(dates), "--convert"])
    todo = [u for u, r in _state_rows(uids).items() if r["verified"] and not r["published"]]
    if todo:
        _step(jid, logf, ["register", "--uids", ",".join(todo), "--execute"])
    done = chain_done_months()
    for ym in months:
        if ym in done:                                 # the chain already did this month: its collections now
            y, m = ym.split("-")
            _step(jid, logf, ["collections", "--year", y, "--month", str(int(m)), "--execute"])
    rows = _state_rows(uids)
    # parts the run does not keep in the state (skip_has_hq, skip_norav, ...): their status from the run's report
    try:
        rep = re.findall(r"report (\S+)\.json", open(logf, errors="replace").read())
        if rep:
            for r in json.load(open(rep[-1] + ".json")).get("rows") or []:
                u = r.get("part_uid")
                if u in rows and rows[u]["status"] is None:
                    rows[u].update(status=r.get("status"), reason=(r.get("reason") or "")[:300])
    except (OSError, ValueError):
        pass
    ok = all(r["published"] for r in rows.values())
    _update(jid, status="done" if ok else "done_with_exceptions", finished=_now(), step=None, result=rows)


def worker():
    while True:
        with _lock:
            jobs = _load()
            nxt = sorted((j for j in jobs.values() if j["status"] in ("queued", "waiting")),
                         key=lambda j: j["created"])
        if not nxt:
            _wake.wait(60)
            _wake.clear()
            continue
        jid = nxt[0]["id"]
        try:
            run_job(jid)
        except Exception as e:                         # keep serving
            log.exception("job %s failed", jid)
            _update(jid, status="failed", finished=_now(), error=str(e)[:500])



# ---------------------------------------------------------------- /health: what the machine is doing
_HZ = os.sysconf("SC_CLK_TCK")
CONVERT_SCRIPTS = ("mpg.sh", "mp4.sh", "mpg_ori.sh", "batch.sh")


def _procs():
    """[(pid, argv, nice, elapsed_s)] of all processes, from /proc (no ps)"""
    with open("/proc/uptime") as f:
        up = float(f.read().split()[0])
    out = []
    for d in os.listdir("/proc"):
        if not d.isdigit():
            continue
        try:
            with open("/proc/%s/cmdline" % d, "rb") as f:
                argv = [a.decode(errors="replace") for a in f.read().split(b"\0") if a]
            with open("/proc/%s/stat" % d) as f:
                st = f.read().rsplit(")", 1)[1].split()
        except OSError:
            continue
        if argv:
            out.append((int(d), argv, int(st[16]), round(up - int(st[19]) / _HZ)))
    return out


def _hms(sec):
    sec = int(sec or 0)
    return "%d:%02d:%02d" % (sec // 3600, sec % 3600 // 60, sec % 60) if sec < 86400 else \
        "%dd %d:%02d" % (sec // 86400, sec % 86400 // 3600, sec % 3600 // 60)


def _cpu_busy():
    def snap():
        with open("/proc/stat") as f:
            v = [int(x) for x in f.readline().split()[1:]]
        return sum(v), v[3] + v[4]
    t1, i1 = snap()
    time.sleep(0.5)
    t2, i2 = snap()
    return round(100.0 * (1 - (i2 - i1) / max(1, t2 - t1)))


def _disk(path):
    try:
        st = os.statvfs(path)
    except OSError:
        return None
    total, free = st.f_blocks * st.f_frsize, st.f_bavail * st.f_frsize
    return {"free_tb": round(free / 1e12, 1), "used_pct": round(100 * (1 - free / total))}


def _arg(argv, flag):
    return argv[argv.index(flag) + 1] if flag in argv and argv.index(flag) + 1 < len(argv) else None


def _chain_now():
    lines = _chain_lines()
    month = chain_month()
    info = {"month": month, "state": "running" if month else "idle"}
    if lines:
        last = lines[-1].strip()
        if "STOPPED" in last:
            info["state"] = "STOPPED"
        info["last_event"] = re.sub(r"^=== ", "", last)
    if month:
        try:
            out = subprocess.run(["tail", "-c", "3000000", CHAIN_LOG], capture_output=True).stdout.decode(errors="replace")
            dates = re.findall(r"^(\S+ \S+),\d+ INFO partcut: === (%s-\d{2})$" % month, out, re.M)
            if dates:
                info["date"], info["date_started"] = dates[-1][1], dates[-1][0]
        except OSError:
            pass
    return info


def status():
    procs = _procs()
    jobs = _load()
    running = [j for j in jobs.values() if j["status"] in ("running", "waiting")]
    queued = sorted((j for j in jobs.values() if j["status"] == "queued"), key=lambda j: j["created"])
    finished = sorted((j for j in jobs.values() if j.get("finished")), key=lambda j: j["finished"])
    api_dates = {",".join(j.get("dates") or []) for j in running}
    partcut = []
    for pid, argv, ni, el in procs:
        if "partcut.cli" not in argv or "-m" not in argv:
            continue
        cmd = argv[argv.index("partcut.cli") + 1] if argv.index("partcut.cli") + 1 < len(argv) else "?"
        if cmd == "api":
            continue
        what = {"cmd": cmd, "elapsed": _hms(el), "priority_nice": ni, "pid": pid}
        for flag in ("--year", "--month", "--dates", "--uids"):
            if _arg(argv, flag):
                what[flag[2:]] = _arg(argv, flag)
        what["by"] = "chain" if cmd == "auto" else "endpoint" if what.get("dates") in api_dates or \
            any(u in (what.get("uids") or "") for j in running for u in [p["uid"] for p in j["parts"]]) else "manual"
        partcut.append(what)
    conversions = []
    for pid, argv, ni, el in procs:
        script = next((os.path.basename(a) for a in argv[:2] if os.path.basename(a) in CONVERT_SCRIPTS), None)
        if script:
            src = next((os.path.basename(a) for a in argv[1:] if a.lower().endswith((".mpg", ".mp4", ".mov"))), None)
            conversions.append({"script": script, "file": src, "elapsed": _hms(el), "pid": pid})
    encodes = sum(1 for _, argv, _, _ in procs if argv and os.path.basename(argv[0]) == "ffmpeg" and
                  any("qsv" in a for a in argv))
    ffmpegs = sum(1 for _, argv, _, _ in procs if argv and os.path.basename(argv[0]) == "ffmpeg")
    with open("/proc/loadavg") as f:
        load = [float(x) for x in f.read().split()[:3]]
    mem = {}
    with open("/proc/meminfo") as f:
        for l in f:
            k, v = l.split(":")
            mem[k] = int(v.split()[0])
    now = datetime.datetime.now()

    def since(t):
        try:
            return _hms((now - datetime.datetime.strptime(t, "%Y-%m-%d %H:%M:%S")).total_seconds())
        except (TypeError, ValueError):
            return None
    return {
        "ok": True,
        "time": now.strftime("%Y-%m-%d %H:%M:%S"),
        "upload_pause": config.UPLOAD_PAUSE,
        "machine": {"cores": os.cpu_count(), "cpu_busy_pct": _cpu_busy(), "load": load,
                    "mem_available_gb": round(mem.get("MemAvailable", 0) / 1e6, 1),
                    "mem_total_gb": round(mem.get("MemTotal", 0) / 1e6, 1),
                    "gpu_encodes": encodes, "gpu_encodes_saturate_at": config.ENCODE_WORKERS,
                    "ffmpeg_processes": ffmpegs,
                    "disk": {"backup": _disk("/backup"), "original": _disk("/mnt/filer")}},
        "chain": _chain_now(),
        "chain_month": chain_month(),
        "endpoint": {
            "current": [{"job": j["id"], "ref": j.get("ref"), "parts": [p["uid"] for p in j["parts"]],
                         "status": j["status"], "step": j.get("step"),
                         "running_for": since(j.get("started") or j.get("created"))} for j in running],
            "queued": [{"job": j["id"], "ref": j.get("ref"), "waiting_for": since(j["created"])} for j in queued],
            "last_finished": [{"job": j["id"], "ref": j.get("ref"), "status": j["status"],
                               "took": _hms((datetime.datetime.strptime(j["finished"], "%Y-%m-%d %H:%M:%S") -
                                             datetime.datetime.strptime(j.get("started") or j["created"],
                                                                        "%Y-%m-%d %H:%M:%S")).total_seconds()),
                               "finished": j["finished"]} for j in finished[-3:]][::-1],
        },
        "partcut_processes": partcut,
        "conversions": conversions,
    }


# ---------------------------------------------------------------- HTTP
def _token():
    if not os.path.exists(TOKEN_FILE):
        fd = os.open(TOKEN_FILE, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "w") as f:
            f.write(secrets.token_urlsafe(32) + "\n")
    with open(TOKEN_FILE) as f:
        return f.read().strip()


class Handler(BaseHTTPRequestHandler):
    server_version = "partcut-api"

    def log_message(self, fmt, *args):               # no headers (token) in the log
        log.info("%s %s", self.address_string(), fmt % args)

    def _send(self, code, obj):
        body = json.dumps(obj, ensure_ascii=False, indent=1).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _auth(self):
        h = self.headers.get("Authorization") or ""
        tok = h[7:].strip() if h.lower().startswith("bearer ") else ""
        if tok and hmac.compare_digest(tok, self.server.token):
            return True
        self._send(401, {"error": "missing or wrong token (Authorization: Bearer <token>)"})
        return False

    def do_GET(self):
        path = self.path.split("?")[0].rstrip("/")
        if path == "/health":
            try:
                return self._send(200, status())
            except Exception as e:                     # the status page must never take the service down
                return self._send(200, {"ok": True, "chain_month": chain_month(), "status_error": str(e)[:200]})
        if not self._auth():
            return
        jobs = _load()
        if path == "/jobs":
            recent = sorted(jobs.values(), key=lambda j: j["created"], reverse=True)[:50]
            return self._send(200, [{k: j.get(k) for k in ("id", "ref", "status", "step", "created", "finished")}
                                    for j in recent])
        m = re.match(r"^/jobs/([\w-]+)$", path)
        if m and m.group(1) in jobs:
            j = dict(jobs[m.group(1)])
            if j["status"] in ("queued", "waiting", "running"):
                j["result"] = _state_rows([p["uid"] for p in j["parts"]])
            return self._send(200, j)
        self._send(404, {"error": "not found"})

    def do_POST(self):
        if self.path.split("?")[0].rstrip("/") != "/lesson":
            return self._send(404, {"error": "not found"})
        if not self._auth():
            return
        try:
            n = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(min(n, 10000)) or b"{}")
            info = resolve(body.get("ref"))
        except (ValueError, json.JSONDecodeError) as e:
            return self._send(400, {"error": str(e)})
        except Exception as e:
            return self._send(502, {"error": "MDB lookup failed: %s" % str(e)[:200]})
        jid = datetime.datetime.now().strftime("%Y%m%d-%H%M%S-") + secrets.token_hex(2)
        job = {"id": jid, "ref": body.get("ref"), "kind": info["kind"], "uid": info["uid"], "parts": info["parts"],
               "dates": sorted({p["date"] for p in info["parts"]}), "status": "queued", "created": _now()}
        with _lock:
            jobs = _load()
            jobs[jid] = job
            _save(jobs)
        _wake.set()
        self._send(202, {"job": jid, "parts": [p["uid"] for p in info["parts"]], "dates": job["dates"],
                         "status_url": "/jobs/%s" % jid})


def serve():
    os.makedirs(LOGS, exist_ok=True)
    with _lock:                                        # a restart: interrupted jobs run again
        jobs = _load()
        for j in jobs.values():
            if j["status"] == "running":
                j["status"] = "queued"
                j["note"] = "restarted after an interruption"
        _save(jobs)
    port = int(os.environ.get("PARTCUT_API_PORT", "8091"))
    bind = os.environ.get("PARTCUT_API_BIND", "0.0.0.0")
    srv = ThreadingHTTPServer((bind, port), Handler)
    srv.token = _token()
    threading.Thread(target=worker, name="api-worker", daemon=True).start()
    log.info("partcut api on port %d (token in %s)", port, TOKEN_FILE)
    srv.serve_forever()
