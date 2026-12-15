# -*- coding: utf-8 -*-
"""Post-run validation: the invariants a finished run must satisfy.

    python validate.py <run>

PASS/FAIL per check, numbers for the report. Read-only.
"""
import json
import re
import subprocess
import sys

import numpy as np

from common import ROOT, Run, log, probe, read_wav, rms_db

run = Run(sys.argv[1], "")
takes = {t["id"]: t for t in run.read_json("takes.json")}
rt = run.read_json("retime.json")
lines = run.read_json("translated.json")
state = run.read_json("tts_state.json")
final = ROOT / "out" / f"{run.name}.mp4"
fails = 0


def check(name, ok, detail=""):
    global fails
    fails += not ok
    log(f"  {'PASS' if ok else 'FAIL'}  {name}  {detail}")


log(f"[validate] {run.name}: {len(lines)} lines, {len(takes)} takes")

# 1. voice inviolable: every take fits its segment, takes do not overlap
segs = {s["id"]: s for s in rt["segments"] if s["kind"] == "line"}
short = [i for i, t in takes.items() if segs[i]["out_len"] + 1e-3 < t["dur"]]
check("every line segment >= its take", not short, f"{len(short)} violations")
starts = rt["line_start"]
overlap = [i for i in takes if str(i + 1) in starts and starts[str(i)] + takes[i]["dur"] > starts[str(i + 1)] + 1e-3]
check("takes never overlap the next line", not overlap, f"{len(overlap)} overlaps")
durs = [takes[t["id"]]["dur"] for t in lines]
file_durs = [read_wav(run.path("takes", f"{t['id']:05d}.wav"))[0].shape[0] / 24000 for t in lines]
check("takes.json durations match the wav files", all(abs(a - b) < 0.01 for a, b in zip(durs, file_durs)))

# 2. read-back gate
notok = [k for k, u in state.items() if not u["ok"]]
check("all TTS units passed read-back", not notok, f"{len(notok)} not ok")

# 3. retime
bad_ratio = [s for s in rt["segments"] if s["out_len"] < 0 or (s["kind"] == "pause" and s["ratio"] < 1 / 4.0 - 1e-6)]
check("no negative segments, pauses within max_speed", not bad_ratio, f"{len(bad_ratio)}")
info = probe(run.path("video_retimed.mp4"))
planned = sum(s["out_len"] for s in rt["segments"])
check("video length = planned timeline", abs(info["duration"] - planned) < 0.1,
      f"video {info['duration']:.2f}s vs plan {planned:.2f}s")
ln = [s for s in rt["segments"] if s["kind"] == "line"]
slow = sorted(ln, key=lambda s: -s["ratio"])[:5]
log(f"  info  picture under lines: {sum(s['ratio'] > 1 for s in ln)}/{len(ln)} slowed; worst "
    + ", ".join(f"{s['ratio']:.2f}x@{s['out_a'] / 60:.1f}m" for s in slow))
log(f"  info  time slower than 2x: {sum(s['out_len'] for s in ln if s['ratio'] > 2) / 60:.1f} min of {planned / 60:.1f}")

# 4. mix
r = subprocess.run(["ffmpeg", "-nostats", "-i", str(final), "-af", "ebur128=peak=true", "-f", "null", "-"],
                   capture_output=True, text=True, encoding="utf-8", errors="replace")
I = re.findall(r"I:\s+(-?\d+\.\d) LUFS", r.stderr)
TP = re.findall(r"Peak:\s+(-?\d+\.\d) dBFS", r.stderr)
lufs, tp = float(I[-1]) if I else None, float(TP[-1]) if TP else None
check("final loudness near target", lufs is not None and abs(lufs - run.cfg["mix"]["target_lufs"]) < 2.5, f"{lufs} LUFS")
check("true peak under ceiling", tp is not None and tp <= run.cfg["mix"]["true_peak_db"] + 0.5, f"{tp} dBTP")
mixed, sr = read_wav(run.path("mixed.wav"), mono=True)
m = mixed[:, 0]
win = sr
quiet = [i for i in range(0, len(m) - win, win) if rms_db(m[i:i + win]) < -50]
check("no silent seconds in the mix (bed continuous)", not quiet, f"{len(quiet)} silent seconds")
fi = probe(final)
check("final mp4 has the planned length", abs(fi["duration"] - planned) < 0.5, f"{fi['duration'] / 60:.1f} min")

log(f"[validate] {'ALL PASS' if not fails else f'{fails} FAILED'}")
