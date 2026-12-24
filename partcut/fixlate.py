"""Published parts whose added translation track only starts late (placed with -itsoffset before 2026-12-12).

A track starting >= one HLS segment (~8 s) after the video gives an empty first segment (0 channels) and the
player stops on that language (U66B8yoE French, 15.9 s; 158 parts found 2026-12-20). Fix, per file (mlt_s
and mlt_o each on its own timeline): the late track = that file's Hebrew from 0 up to where the translation
starts, then the translation unchanged (user 2026-12-20: Hebrew synced to the video, not silence). Every other
stream is copied, all tags kept. Then publish.replace_both swaps both files in MDB.
"""
import json
import logging
import os
import subprocess

from . import audio, config, langs

log = logging.getLogger("partcut.fixlate")

LATE = 0.02


def _streams(path):
    return json.loads(subprocess.run(["ffprobe", "-v", "error", "-show_entries",
                                      "stream=index,codec_type,start_time,channels,bit_rate:stream_tags=language",
                                      "-of", "json", path], capture_output=True, text=True, check=True).stdout)["streams"]


def late_tracks(path):
    st = _streams(path)
    v0 = next(float(x.get("start_time") or 0) for x in st if x["codec_type"] == "video")
    return [(x["index"], (x.get("tags") or {}).get("language"), float(x.get("start_time") or 0) - v0,
             x.get("channels") or 1) for x in st
            if x["codec_type"] == "audio" and float(x.get("start_time") or 0) - v0 > LATE]


def fix_file(src, dst, uid, tag):
    """write dst = src with every late audio track Hebrew-filled at its head. -> [(lang, late s, filled spans)]"""
    late = late_tracks(src)
    if not late:
        return []
    fill = langs.heb_fill(src)
    if fill is None:
        raise RuntimeError("%s: no Hebrew/src track to fill with" % os.path.basename(src))
    dur = audio.duration(src)
    row = {"part_uid": "%s_%s" % (uid, tag), "cut_duration": dur}
    tmpdir = os.path.join(config.CACHE, "langs")
    os.makedirs(tmpdir, exist_ok=True)
    rendered, done = {}, []
    for idx, lang, off, ch in late:
        raw = os.path.join(tmpdir, "late_%s_%s_%d.flac" % (uid, tag, idx))
        # the track's own content from its first sample (its timestamps start at `off`)
        subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", src, "-map", "0:%d" % idx,
                        "-af", "asetpts=PTS-STARTPTS", "-c:a", "flac", raw], check=True)
        out = os.path.join(tmpdir, "lateon_%s_%s_%d.flac" % (uid, tag, idx))
        _, gaps = langs.render_track(row, raw, [(0.0, langs.audio_end(raw), off)], fill, out)
        os.remove(raw)
        rendered[idx] = (out, ch)
        done.append((lang, round(off, 3), [(round(a, 2), round(b, 2)) for a, b in gaps]))
    # rebuild: every stream in order, late ones from their rendered file
    st = _streams(src)
    cmd = ["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", src]
    for idx in rendered:
        cmd += ["-i", rendered[idx][0]]
    inp = {idx: k + 1 for k, idx in enumerate(rendered)}
    maps, codecs = [], ["-c", "copy"]
    for o, x in enumerate(st):
        if x["index"] in rendered:
            maps += ["-map", "%d:a:0" % inp[x["index"]]]
            ch = rendered[x["index"]][1]
            codecs += ["-c:%d" % o, "aac", "-b:%d" % o, "128k" if ch == 1 else "192k", "-ac:%d" % o, str(ch),
                       "-ar:%d" % o, "48000", "-map_metadata:s:%d" % o, "0:s:%d" % x["index"]]
        else:
            maps += ["-map", "0:%d" % x["index"]]
            codecs += ["-map_metadata:s:%d" % o, "0:s:%d" % x["index"]]   # one explicit stream map disables the default
    tmp = dst + ".tmp.mp4"
    subprocess.run(cmd + maps + codecs + ["-map_metadata", "0", "-t", "%.3f" % dur, "-movflags", "+faststart", tmp],
                   check=True)
    for out, _ in rendered.values():
        os.remove(out)
    # same streams, same languages, nothing late any more
    a_src = [(x["codec_type"], (x.get("tags") or {}).get("language")) for x in st]
    a_new = [(x["codec_type"], (x.get("tags") or {}).get("language")) for x in _streams(tmp)]
    if a_src != a_new:
        os.remove(tmp)
        raise RuntimeError("stream layout changed: %s -> %s" % (a_src, a_new))
    still = late_tracks(tmp)
    if still:
        os.remove(tmp)
        raise RuntimeError("still late after the fix: %s" % still)
    os.replace(tmp, dst)
    return done
