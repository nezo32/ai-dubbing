# -*- coding: utf-8 -*-
"""ru-dub v2 orchestrator.

    python run.py --name ep5 --source input/ep5.mp4
    python run.py --name ep5_5min --source input/ep5.mp4 --preview 300 600
    python run.py --name ep5 --source input/ep5.mp4 --from 4

Each stage runs in its own process so VRAM is returned between them, and
each stage skips itself when its inputs, config and outputs are unchanged.
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "dub"))
from common import ROOT, Run, load_config, log, sh  # noqa: E402

STAGES = ["s1_separate", "s2_asr", "s3_translate", "s4_tts", "s5_retime", "s6_mix"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--source", required=True)
    ap.add_argument("--preview", nargs=2, type=float, metavar=("START", "END"))
    ap.add_argument("--from", dest="from_", type=int, default=1)
    ap.add_argument("--to", type=int, default=6)
    a = ap.parse_args()

    cfg = load_config()
    src = Path(a.source)
    if not src.is_absolute():
        src = ROOT / src
    run = Run(a.name, src)
    if a.preview:
        clip = run.path("source.mp4")
        if not clip.exists():
            s, e = a.preview
            log(f"[run] cutting preview {s:.0f}-{e:.0f}s")
            sh(["ffmpeg", "-y", "-v", "error", "-ss", f"{s}", "-to", f"{e}", "-i", str(src),
                "-c:v", "h264_nvenc", "-cq", "18", "-c:a", "aac", "-b:a", "192k", str(clip)])
        src = clip
    report = {"name": a.name, "source": str(src), "stages": {}}
    for i, st in enumerate(STAGES, 1):
        if i < a.from_ or i > a.to:
            continue
        t0 = time.time()
        log(f"\n===== stage {i}: {st} =====")
        r = subprocess.run([cfg["python"]["pipeline"], str(ROOT / "dub" / f"{st}.py"), a.name, str(src)],
                           cwd=str(ROOT / "dub"))
        report["stages"][st] = {"sec": round(time.time() - t0), "ok": r.returncode == 0}
        if r.returncode:
            log(f"[run] stage {st} failed")
            break
    with open(run.path("report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=1)
    log(f"[run] {json.dumps(report['stages'])}")


if __name__ == "__main__":
    main()
