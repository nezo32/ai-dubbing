# -*- coding: utf-8 -*-
"""Stage 6: takes + bed_warped + video_retimed -> out/<name>.mp4.

The voice/bed balance is MEASURED from the source: how far below the
narrator the bed sat in the original is how far below the Russian voice it
sits in the dub (plus mix.bed_offset_db). Then a gentle duck under speech, a
true-peak limiter, and the mux.
"""
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

from common import ROOT, Run, log, probe, read_wav, rms_db, sh, stage_done, stage_fresh, write_wav

SR = 44100


def lufs(path):
    r = subprocess.run(["ffmpeg", "-nostats", "-i", str(path), "-af", "ebur128=framelog=quiet",
                        "-f", "null", "-"], capture_output=True, text=True, encoding="utf-8",
                       errors="replace")
    m = re.findall(r"I:\s+(-?\d+\.\d) LUFS", r.stderr)
    return float(m[-1]) if m else -23.0


def spans_mask(n, spans):
    m = np.zeros(n, dtype=bool)
    for a, b in spans:
        m[max(0, int(a * SR)):min(n, int(b * SR))] = True
    return m


def envelope(mask, attack=0.04, release=0.30):
    """Smooth 0..1 gate from a boolean speech mask."""
    env = mask.astype(np.float32)
    k_a, k_r = int(attack * SR), int(release * SR)
    out = np.empty_like(env)
    g = 0.0
    ca, cr = 1.0 / max(1, k_a), 1.0 / max(1, k_r)
    for i in range(len(env)):
        g = min(1.0, g + ca) if env[i] > g else max(0.0, g - cr)
        out[i] = g
    return out


def music_bed(n, m):
    """Tracks from music_dir, looped end to end with equal-power crossfades."""
    import tempfile
    tracks = sorted(p for p in (ROOT / m["music_dir"]).iterdir()
                    if p.suffix.lower() in (".mp3", ".wav", ".flac", ".m4a", ".ogg"))
    if not tracks:
        raise SystemExit(f"[s6] mix.bed is music but {m['music_dir']} has no tracks")
    xf = int(m["music_crossfade_sec"] * SR)
    out = np.zeros((n, 2), dtype=np.float32)
    pos, k = 0, 0
    while pos < n:
        t = tracks[k % len(tracks)]
        k += 1
        fd, tmp = tempfile.mkstemp(suffix=".wav")
        os.close(fd)  # Windows: ffmpeg cannot write a file we still hold open
        tmp = Path(tmp)
        sh(["ffmpeg", "-y", "-v", "error", "-i", str(t), "-ac", "2", "-ar", str(SR), str(tmp)])
        y, _ = read_wav(tmp)
        tmp.unlink()
        y = y[:, :2] if y.shape[1] >= 2 else np.repeat(y, 2, axis=1)
        # drop the quiet run-in/run-out, or every loop join dips to silence
        env = np.abs(y).max(axis=1)
        loud = np.nonzero(env > env.max() * 10 ** (-40 / 20))[0]
        if loud.size:
            y = y[loud[0]: loud[-1] + 1]
        y[:xf] *= np.sqrt(np.linspace(0, 1, xf, dtype=np.float32))[:, None]
        y[-xf:] *= np.sqrt(np.linspace(1, 0, xf, dtype=np.float32))[:, None]
        a = max(0, pos - xf) if pos else 0
        b = min(n, a + len(y))
        out[a:b] += y[: b - a]
        pos = a + len(y)
    log(f"[s6] music bed: {len(tracks)} track(s), looped {k}x")
    return out


def run(run: Run):
    m = run.cfg["mix"]
    original = m["bed"] == "original"
    inputs = [run.path("takes.json"), run.path("retime.json"), run.path("video_retimed.mp4"), m] \
        + ([run.path("bed_warped.wav")] if original else [ROOT / m["music_dir"]])
    final = ROOT / "out" / f"{run.name}.mp4"
    if stage_fresh(run, "s6", inputs, ["mixed.wav"]) and final.exists():
        log("[s6] fresh, skipping")
        return
    rt = run.read_json("retime.json")
    takes = run.read_json("takes.json")
    lines = run.read_json("translated.json")
    n = int(round(rt["out_duration"] * SR))
    bed, _ = read_wav(run.path("bed_warped.wav")) if original else (music_bed(n, m), SR)
    n = len(bed)

    # voice track on the output clock
    voice = np.zeros(n, dtype=np.float32)
    out_spans = []
    for t in takes:
        y, _ = read_wav(run.path("takes", f"{t['id']:05d}.wav"), sr=SR, mono=True)
        a = int(rt["line_start"][str(t["id"])] * SR)
        b = min(n, a + len(y))
        voice[a:b] += y[: b - a, 0]
        out_spans.append((a / SR, b / SR))

    out_mask = spans_mask(n, out_spans)
    voice_db = rms_db(voice[out_mask])
    bed_db = rms_db(bed.mean(axis=1)[out_mask])
    if original:
        # balance in the source: narrator vs bed, both measured under speech
        src_vox, _ = read_wav(run.path("vocals.wav"), mono=True)
        src_bed, _ = read_wav(run.path("bed.wav"), mono=True)
        src_mask = spans_mask(len(src_vox), [(l["start"], l["end"]) for l in lines])
        offset = rms_db(src_vox[src_mask]) - rms_db(src_bed[src_mask]) - m["bed_offset_db"]
        log(f"[s6] source: bed {offset:.1f} dB under narrator")
    else:
        offset = m["music_under_voice_db"]
    bed_gain = voice_db - offset - bed_db
    log(f"[s6] bed {offset:.1f} dB under the voice; bed gain {bed_gain:+.1f} dB")
    bed = bed * 10 ** (bed_gain / 20)
    if m["duck_db"]:
        env = envelope(out_mask)
        bed *= (1 - env * (1 - 10 ** (m["duck_db"] / 20)))[:, None]

    mix = bed + voice[:, None]
    write_wav(run.path("mix_raw.wav"), mix, SR)
    gain = m["target_lufs"] - lufs(run.path("mix_raw.wav"))
    log(f"[s6] master gain {gain:+.1f} dB, limiter at {m['true_peak_db']} dBTP")
    # level=false: alimiter otherwise re-normalises to its ceiling and undoes
    # the gain just computed (+1.4 dB on pangzi). 1 dB under the true-peak
    # target because AAC adds inter-sample overshoot (+0.3 dBTP measured).
    ceiling = 10 ** ((m["true_peak_db"] - 1.0) / 20)
    sh(["ffmpeg", "-y", "-v", "error", "-i", str(run.path("mix_raw.wav")), "-af",
        f"volume={gain:.2f}dB,alimiter=limit={ceiling:.4f}:attack=5:release=50:level=false",
        "-c:a", "pcm_s16le", str(run.path("mixed.wav"))])

    final.parent.mkdir(exist_ok=True)
    sh(["ffmpeg", "-y", "-v", "error", "-i", str(run.path("video_retimed.mp4")), "-i",
        str(run.path("mixed.wav")), "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", "aac",
        "-b:a", "192k", "-shortest", str(final)])
    info = probe(final)
    log(f"[s6] {final} ({info['duration'] / 60:.1f} min, {lufs(final):.1f} LUFS)")
    stage_done(run, "s6", inputs)


if __name__ == "__main__":
    run(Run(sys.argv[1], sys.argv[2]))
