# -*- coding: utf-8 -*-
"""Stage 1: source.mp4 -> audio44k.wav, audio16k.wav, vocals.wav, bed.wav.

htdemucs two-stem split, done in pieces so a two-hour programme fits a
12 GB card. Pieces overlap by chunk_pad_sec and are joined with a linear
crossfade. The bed is music + SFX: everything that is not the narrator.
"""
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

from common import (Run, extract_audio, log, read_wav, stage_done, stage_fresh,
                    write_wav)

SR = 44100
OUT = ["audio44k.wav", "audio16k.wav", "vocals.wav", "bed.wav"]


def demucs_piece(py, model, wav_path, out_dir):
    cmd = [py, "-m", "demucs", "--two-stems=vocals", "-n", model, "--device", "cuda",
           "--float32", "--clip-mode", "none", "-o", str(out_dir), str(wav_path)]
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if r.returncode:
        raise RuntimeError("demucs failed:\n" + r.stderr[-3000:])
    stem_dir = Path(out_dir) / model / Path(wav_path).stem
    v, _ = read_wav(stem_dir / "vocals.wav")
    b, _ = read_wav(stem_dir / "no_vocals.wav")
    return v, b


def run(run: Run):
    cfg = run.cfg["separate"]
    inputs = [run.source, cfg]
    if stage_fresh(run, "s1", inputs, OUT):
        log("[s1] fresh, skipping")
        return
    log("[s1] extracting audio")
    extract_audio(run.source, run.path("audio44k.wav"), SR, 2)
    extract_audio(run.source, run.path("audio16k.wav"), 16000, 1)

    mix, _ = read_wav(run.path("audio44k.wav"))
    n = len(mix)
    chunk = int(cfg["chunk_sec"] * SR)
    pad = int(cfg["chunk_pad_sec"] * SR)
    xf = int(cfg["crossfade_sec"] * SR)
    vocals = np.zeros_like(mix)
    bed = np.zeros_like(mix)
    weight = np.zeros(n, dtype=np.float32)
    starts = list(range(0, n, chunk)) if chunk > 0 else [0]
    tmp = Path(tempfile.mkdtemp(prefix="demucs_"))
    try:
        for k, s in enumerate(starts):
            e = min(n, s + chunk) if chunk > 0 else n
            a, b = max(0, s - pad), min(n, e + pad)
            piece = tmp / f"piece{k:03d}.wav"
            write_wav(piece, mix[a:b], SR)
            log(f"[s1] demucs piece {k + 1}/{len(starts)} ({(b - a) / SR:.0f}s)")
            v, bd = demucs_piece(run.cfg["python"]["pipeline"], cfg["model"], piece, tmp)
            v, bd = v[: b - a], bd[: b - a]
            # keep the padded context only as crossfade material at the joins
            lo = s if s == 0 else max(s - xf, a)
            hi = e if e == n else min(e + xf, b)
            w = np.ones(hi - lo, dtype=np.float32)
            if lo < s:
                w[: s - lo] = np.linspace(0, 1, s - lo, dtype=np.float32)
            if hi > e:
                w[-(hi - e):] = np.linspace(1, 0, hi - e, dtype=np.float32)
            vocals[lo:hi] += v[lo - a: hi - a] * w[:, None]
            bed[lo:hi] += bd[lo - a: hi - a] * w[:, None]
            weight[lo:hi] += w
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    weight[weight == 0] = 1
    vocals /= weight[:, None]
    bed /= weight[:, None]
    peak = max(np.abs(vocals).max(), np.abs(bed).max(), 1e-6)
    if peak > 0.99:
        vocals *= 0.99 / peak
        bed *= 0.99 / peak
    write_wav(run.path("vocals.wav"), vocals, SR)
    write_wav(run.path("bed.wav"), bed, SR)
    stage_done(run, "s1", inputs)
    log("[s1] done")


if __name__ == "__main__":
    run(Run(sys.argv[1], sys.argv[2]))
