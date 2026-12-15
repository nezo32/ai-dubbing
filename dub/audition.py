# -*- coding: utf-8 -*-
"""Voice audition: the same lines through several voices for a human to compare.

    python audition.py <run> <line_id,...> <variant,...>

A variant is `<ref_stem>` (F5 with input/<stem>.wav+.txt), `omni` or
`omni@0.85` (OmniVoice at that speed, current reference). Writes
runs/<run>/samples/<variant>__<id>.wav. Nothing here is read back or shipped;
it is only for choosing tts.engine / tts.ref_wav in config.yaml.
"""
import json
import subprocess
import sys
from pathlib import Path

from common import ROOT, Run, log
from s4_tts import worker_job

run = Run(sys.argv[1], "")
ids = [int(x) for x in sys.argv[2].split(",")]
lines = {l["id"]: l for l in run.read_json("translated.json")}
out = run.path("samples")
out.mkdir(exist_ok=True)
for variant in sys.argv[3].split(","):
    tag = variant.replace("@", "_")
    units = [{"key": f"{tag}__{i:05d}", "text": lines[i]["ru"], "seed": run.cfg["tts"]["seed"]} for i in ids]
    if variant.startswith("omni"):
        speed = float(variant.split("@")[1]) if "@" in variant else None
        job, cmd = worker_job(run.cfg, units, out, engine="omni", speed=speed)
    else:
        job, cmd = worker_job(run.cfg, units, out, engine="f5")
        job["ref_wav"] = str(ROOT / "input" / f"{variant}.wav")
        job["ref_text"] = str(ROOT / "input" / f"{variant}.txt")
    jp = out / f"job_{tag}.json"
    json.dump(job, open(jp, "w", encoding="utf-8"), ensure_ascii=False)
    log(f"[audition] {variant}: {len(ids)} lines")
    r = subprocess.run(cmd + [str(jp)], text=True, encoding="utf-8", errors="replace",
                       capture_output=True)
    if r.returncode:
        log(r.stderr[-2000:])
        raise SystemExit(f"[audition] {variant} failed")
log(f"[audition] samples in {out}")
