"""Parts with no recording, built from their own MDB files.

User 2026-12-06 (2012-08-02: the day's original is really 2012-09-02, so its 5 parts have no recording): "i need the
2-8 parts so lets create them from the mdb files. no need full but need mlt_s files".

mlt_s: the part's Hebrew MDB video (heb_o_..mp4, the largest) re-encoded to the mpg.sh format (1920x1080 interlaced
tff libx264, 4:3 pillarboxed, aac), tracks heb + src; translations are then added from the MDB files by
langs.add_missing like for every part, and copies of the Hebrew dropped by tracks.classify (outputs.build).
mlt_o: the same MDB video through the usual HQ profile (original.rebuild_o_video_from), sync-checked against mlt_s.
"""
import logging
import os
import subprocess

from . import audio, config, cut, mdb

log = logging.getLogger("partcut.frommdb")


def heb_video(part):
    """the part's Hebrew original video file in MDB (largest heb_o_ .mp4), or None"""
    vids = [f for f in part["files"] if f.get("language") == "he" and f["name"].lower().endswith(".mp4")
            and "_o_" in f["name"].lower()]
    return max(vids, key=lambda f: f.get("size") or 0) if vids else None


def build(row, part, used=()):
    """row: the part's state row (date, part_id, part_uid, ...). Builds staging mlt_s + mlt_o; updates row."""
    from . import langs, outputs
    f = heb_video(part)
    if not f:
        raise RuntimeError("no Hebrew video file in MDB")
    src = mdb.download(f["uid"], os.path.join(config.CACHE, "parts", f["uid"] + ".mp4"))
    dur = audio.duration(src)
    name = cut.hq_name(mdb.name_source(part))
    rd = mdb.real_date(row)
    y, m, d = rd.split("-")
    if name in used or os.path.exists(os.path.join(config.SOURCES, y, m, d, name + ".mp4")):
        name = "%s_%s" % (name, row["part_uid"])
    staging = os.path.join(config.STAGING, y, m, d, name + ".mp4")
    os.makedirs(os.path.dirname(staging), exist_ok=True)
    import json
    v = json.loads(subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                                   "stream=width,height,display_aspect_ratio", "-of", "json", src],
                                  capture_output=True, text=True, check=True).stdout)["streams"][0]
    if v.get("display_aspect_ratio") in (None, "0:1", "N/A"):
        v.pop("display_aspect_ratio", None)
    dar = v.get("display_aspect_ratio") or "%d:%d" % (v["width"], v["height"])
    w, h = (int(x) for x in dar.split(":"))
    vf = "scale=1920:1080:flags=lanczos,setsar=1" if abs(w / h - 16 / 9) < 0.05 else \
        "scale=1440:1080:flags=lanczos,pad=1920:1080:(ow-iw)/2:(oh-ih)/2,setsar=1"
    tmp = staging + ".tmp.mp4"
    # mpg.sh's mlt_s format; the source is progressive, so no interlaced scaling - only coded as tff
    subprocess.run(["nice", "-n", "10", "ffmpeg", "-nostdin", "-v", "error", "-y", "-i", src,
                    "-filter_complex", "[0:v:0]%s[vout]" % vf, "-map", "[vout]", "-map", "0:a:0", "-map", "0:a:0",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-flags", "+ildct+ilme", "-top", "1",
                    "-x264-params", "tff=1", "-r", "25", "-g", "25",
                    "-c:a", "aac", "-b:a", "128k", "-ac", "2",
                    "-metadata", "network=mltcap", "-metadata", "comment=" + config.CUT_MARKER,
                    "-metadata:s:a:0", "language=heb", "-metadata:s:a:1", "language=src",
                    "-map_metadata", "-1", "-movflags", "+faststart", tmp], check=True)
    os.replace(tmp, staging)
    sd = audio.duration(staging)
    if abs(sd - dur) > 0.5:
        raise RuntimeError("mlt_s %.2f s vs MDB video %.2f s" % (sd, dur))
    mdur = (f.get("properties") or {}).get("duration")
    row.update(status="ok", reason="", match="mdb", source="mdb", media_name=f["name"], media_uid=f["uid"],
               media_path=src, part_duration=round(dur, 3), full=None, full_name=f["name"], full_duration=round(dur, 3),
               start=0.0, end=round(sd, 3), cut_start=0.0, lead=0.0, head_offset=0.0, speed=1.0,
               cut_duration=round(sd, 3), out_name=name, staging=staging, o_video_source=src,
               lesson={"source": "mdb files (no recording)"}, warnings=[], verify_fail="",
               # the recording checks do not apply (the cut is the MDB file itself); set so that a later run of the
               # date keeps the row instead of re-verifying it against a recording
               head_offset_check=None, start_edge_offset=0.0, start_edge_peak=1.0, end_edge_offset=0.0,
               end_edge_peak=1.0, dur_diff=0.0)
    log.info("  %s: mlt_s from %s (%.1f s, MDB says %s s) -> %s", row["part_uid"], f["name"], dur, mdur, name)
    langs.add_missing(row, part)
    outputs.build(row, part)
    row.update(size=os.path.getsize(staging), sha1=cut.sha1(staging), cut_duration=round(audio.duration(staging), 3))
    bad = [c for c in row.get("o_video_sync") or [] if abs(c[0]) > 1 or c[1] < 0.6]
    if bad or abs(row["o_duration"] - row["cut_duration"]) > 0.5:
        raise RuntimeError("mlt_o check failed: sync %s, durations %s/%s" % (row.get("o_video_sync"),
                                                                            row["o_duration"], row["cut_duration"]))
    row.update(verified=True, last_checked=__import__("time").strftime("%Y-%m-%d %H:%M:%S"))
    return row
