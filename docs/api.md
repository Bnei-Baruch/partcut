# partcut lesson endpoint

An HTTP service on the conversion station that makes the HQ version of **one lesson on demand** — for example a
lesson needed for playout — while the month-by-month main process (the "chain") keeps running. It does the same
work as the main process for that lesson only and publishes the result in MDB, where playout and kabbalahmedia
pick it up like any other published part.

- One request = one lesson part, or one collection (all its lesson parts, up to 20).
- Jobs run one at a time, in the order they were sent.
- Only parts that pass verification are published; for the others the job says why.

## Quick start

```bash
TOKEN=$(cat /opt/filer/parts/.api_token)        # on the server; ask the maintainer if you call from elsewhere

# send a lesson (a kabbalahmedia link or a bare uid)
curl -s -X POST http://<server>:8091/lesson \
     -H "Authorization: Bearer $TOKEN" \
     -H "Content-Type: application/json" \
     -d '{"ref": "https://kabbalahmedia.info/he/lessons/cu/zNzj94bs"}'

# follow the job (id from the answer above)
curl -s http://<server>:8091/jobs/20261211-035028-5f78 -H "Authorization: Bearer $TOKEN"
```

On the server itself use `localhost` for `<server>`.

## Authentication

Every endpoint except `/health` needs the header

```
Authorization: Bearer <token>
```

The token is in `/opt/filer/parts/.api_token` (created on the first start, readable by root only, never logged,
excluded from git). A missing or wrong token gives `401`. To change the token, replace the file's content and
restart the service.

## Endpoints

### `POST /lesson` — send a lesson

Body (JSON):

| Field | Required | Value |
|---|---|---|
| `ref` | yes | A kabbalahmedia link or an 8-character uid, of a lesson part (`…/lessons/cu/<uid>`) or a collection (`…/c/<uid>`) |

Answer `202`:

```json
{
 "job": "20261211-035028-5f78",
 "parts": ["zNzj94bs"],
 "dates": ["2022-01-03"],
 "status_url": "/jobs/20261211-035028-5f78"
}
```

| Code | When |
|---|---|
| `202` | job queued |
| `400` | no uid in `ref`; the uid is neither a content unit nor a collection in MDB; the unit is not a lesson part; the collection has no lesson parts or more than 20 (send a lesson, not a whole series) |
| `401` | token missing or wrong |
| `502` | MDB could not be reached |

A part link processes that part only. To get every part of a day's lesson, send the lesson's collection link.

### `GET /jobs/<id>` — job status and result

```json
{
 "id": "20261211-035028-5f78",
 "ref": "https://kabbalahmedia.info/he/lessons/cu/zNzj94bs",
 "kind": "part",
 "parts": [{"uid": "zNzj94bs", "date": "2022-01-03", "type_id": 11}],
 "dates": ["2022-01-03"],
 "status": "done",
 "step": null,
 "created": "2026-12-11 03:50:28",
 "started": "2026-12-11 03:50:28",
 "finished": "2026-12-11 04:41:10",
 "result": {
  "zNzj94bs": {
   "status": "ok",
   "verified": true,
   "published": true,
   "hq_name": "mlt_o_rav_2022-01-03_lesson_mevakshim-mi-habore_n1_p1",
   "reason": "",
   "warnings": []
  }
 }
}
```

While a job is queued or running, `result` shows each part's current state.

**Job `status`**

| Status | Meaning |
|---|---|
| `queued` | waiting for the jobs before it |
| `waiting` | the chain is processing this lesson's month right now; the job waits for it (see below) |
| `running` | working; `step` shows `run --dates` (convert, cut, verify, build), `register --uids` (publish) or `collections --year` |
| `done` | every part is published |
| `done_with_exceptions` | finished, but at least one part is not published — see its `status` and `reason` |
| `failed` | the job itself crashed — see `error`, and the job log |

**Per-part `result` fields**

| Field | Meaning |
|---|---|
| `published` | the HQ version is in MDB (HLS) |
| `verified` | the cut passed all checks |
| `status` | the pipeline's status for the part (table below) |
| `hq_name` | name of the HQ file |
| `reason` | why it did not pass, if it did not |
| `warnings` | notes on a published part, e.g. spans taken from the MDB files |

**Part `status` values you may see**

| Status | Meaning | What to do |
|---|---|---|
| `ok` | cut and checked | — |
| `review` | cut, but a check failed (edited part, timing mismatch) | maintainer |
| `skip_has_hq` | the part already has an HQ version | nothing — it exists |
| `skip_norav` | a part without the Rav — out of scope | — |
| `skip_secure` | marked sensitive in MDB — never published | — |
| `no_source`, `no_match`, `found_in_other` | no recording found that contains the part | maintainer |
| `error` | the part failed while processing | maintainer (`reason`, job log) |

### `GET /jobs` — recent jobs

The last 50 jobs: `id`, `ref`, `status`, `step`, `created`, `finished`.

### `GET /health` — what the machine is doing (no token)

```json
{
 "ok": true,
 "time": "2026-12-11 04:16:35",
 "upload_pause": "05:00-08:00",
 "machine": {"cores": 24, "cpu_busy_pct": 36, "load": [8.1, 21.4, 33.4],
             "mem_available_gb": 25.5, "mem_total_gb": 31.8,
             "gpu_encodes": 4, "gpu_encodes_saturate_at": 3, "ffmpeg_processes": 5,
             "disk": {"backup": {"free_tb": 9.2, "used_pct": 94}, "original": {"free_tb": 12.9, "used_pct": 93}}},
 "chain": {"month": "2011-02", "state": "running", "date": "2011-02-27", "date_started": "2026-12-11 03:37:05",
           "last_event": "Thu Dec 10 12:13:11 AM IST 2026 auto 2011-02"},
 "chain_month": "2011-02",
 "endpoint": {
  "current": [{"job": "20261211-035028-5f78", "ref": "…/lessons/cu/zNzj94bs", "parts": ["zNzj94bs"],
               "status": "running", "step": "run --dates", "running_for": "0:26:07"}],
  "queued": [],
  "last_finished": [{"job": "20261211-034150-96be", "ref": "…/lessons/cu/irnCcpcK", "status": "done",
                     "took": "0:00:00", "finished": "2026-12-11 03:41:50"}]
 },
 "partcut_processes": [
  {"cmd": "auto", "year": "2011", "month": "2", "by": "chain", "elapsed": "1d 4:03", "priority_nice": 19, "pid": 4157633},
  {"cmd": "run", "dates": "2022-01-03", "by": "endpoint", "elapsed": "0:26:07", "priority_nice": 19, "pid": 3132888}
 ],
 "conversions": [{"script": "mpg.sh", "file": "mlt_o_rav_2011-02-28_lesson_full.mpg", "elapsed": "0:21:40", "pid": 3117000}]
}
```

| Section | Meaning |
|---|---|
| `machine` | CPU use (measured over 0.5 s), load average (1/5/15 min), memory, HQ encodes on the GPU (it is saturated at about 3; more run, but each slower), free space on the archive (`/backup`) and the originals (`/mnt/filer`) |
| `chain` | the month chain: month and date it is on, since when; `state` `running`, `idle` (between months / finished) or `STOPPED` (a month stopped and waits for a decision) |
| `endpoint` | the job running now with its step and duration, jobs waiting, the last 3 finished jobs and how long they took |
| `partcut_processes` | every partcut command running: what (`auto` = a chain month, `run`, `register`, `collections`, …), its dates, who started it (`chain`, `endpoint`, `manual`), how long it runs, its priority (19 = lowest) |
| `conversions` | full-lesson conversions running (`mpg.sh`, `mp4.sh`, `mpg_ori.sh`, `batch.sh`) and the recording each converts — only one runs at a time |

## What a job does

1. Finds the lesson parts of `ref` in MDB and their dates. If all of them are already published, the job ends at
   once (`note: "already published"`).
2. Runs the main pipeline for those dates: `./parts.sh run --dates <dates> --convert`, which converts the full
   lesson from the original recording if that was never done (about 20 minutes per lesson), matches, cuts, verifies
   and builds the HQ files. It processes every part of those dates; only the requested parts are published.
3. Publishes the requested parts that verified: `./parts.sh register --uids <parts> --execute`. Uploads wait out
   the daily upload pause (05:00–08:00).
4. If the chain has already finished that month, fixes the month's daily collections
   (`./parts.sh collections --execute`). A later month is left to the chain, which fixes its collections when it
   gets there.

A typical lesson takes 30–90 minutes, more if the full lesson must be converted first. A job shares the GPU with
the chain, so both run a little slower while it works.

## Running next to the chain

- **The lesson's month is the one the chain is processing now:** the job waits (`status: waiting`) until the chain
  has finished that month, so the same dates are never processed twice at once. If the chain publishes the parts
  in the meantime, the job ends with `note: "published by the month chain"`.
- **A month the chain finished:** the job runs, publishes and fixes that month's collections.
- **A month the chain has not reached:** the job runs and publishes now; the chain later finds the parts published
  and leaves them alone.

## Operating the service

Start (from `/opt/filer/parts`):

```bash
setsid nohup ./parts.sh api >> reports/api/server.out 2>&1 < /dev/null &
```

Stop: find the process by its port and stop it.

```bash
ss -ltnp | grep ':8091 '          # -> pid=NNNN
kill NNNN
```

Restart when no job is running (a job that was running is queued again on the next start and runs from the
beginning).

The service is not started automatically after a reboot.

| Setting (environment) | Default | |
|---|---|---|
| `PARTCUT_API_PORT` | `8091` | port |
| `PARTCUT_API_BIND` | `0.0.0.0` | address to listen on; the token is the only protection, so keep the port reachable from the internal network only |
| `PARTCUT_API_TOKEN_FILE` | `/opt/filer/parts/.api_token` | token file |

**Files**

| Path | Content |
|---|---|
| `cache/api_jobs.json` | all jobs and their results |
| `reports/api/<job id>.log` | everything the job ran, with the pipeline's output |
| `reports/api/server.out` | the service's own output (start, errors) |
| `reports/<run>.summary.txt` | the pipeline's report for the job's run (the job log names it) |

## Troubleshooting

| Symptom | Check |
|---|---|
| `curl` cannot connect | is it running: `ss -ltnp \| grep ':8091 '`; the end of `reports/api/server.out` |
| `Address already in use` in `server.out` | an old instance still holds the port: stop it by its pid, then start again |
| job `done_with_exceptions` | the part's `status` / `reason`; the job log `reports/api/<id>.log` |
| job stays `waiting` | the chain is on that month (`/health` shows it); it continues when the month is done |
| job `failed` | `error` in the job, the end of the job log |

Code: `partcut/api.py`; the pipeline it runs is `partcut/cli.py` (`run`, `register`, `collections`).
