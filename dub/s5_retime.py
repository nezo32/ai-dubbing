# -*- coding: utf-8 -*-
"""Stage 5: lines + takes -> retime.json, bed_warped.wav, video_retimed.mp4.

The dub is the master clock. Every take plays in full, starting where its
source line started. Under a line the picture runs at T_ru / T_zh -- slower
when the Russian is longer, faster when shorter (never faster than max_speed;
past that the voice simply ends early and the picture catches up). Between
lines the source pause is compressed into [pause_min, pause_max].

The bed (music + SFX) is warped with the same per-segment ratios as the
picture, so it stays glued to what is on screen.
"""
import subprocess
import sys

import numpy as np

from common import Run, log, probe, read_wav, stage_done, stage_fresh, write_wav

SR = 44100


def borrow_pauses(lines, dur, vdur, max_slow, share=0.34):
    """Widen a line's footage into the neighbouring pauses instead of freezing.

    A 0.2 s exclamation under a 1.6 s take would play 6 frames at 8x slow
    motion -- a freeze frame. The voice is untouchable, so the picture under
    it is widened into the silence before and after the line (never into
    another line): the same shot, real motion, and no other line moves.
    Returns new (start, end) per line.
    """
    spans = [[l["start"], l["end"]] for l in lines]
    for i, l in enumerate(lines):
        a, b = spans[i]
        need = dur[l["id"]] / max_slow - (b - a)
        if need <= 0:
            continue
        # first the silence around the line, then -- the source narrator
        # almost never pauses -- up to a third of each neighbour's own footage
        lo = spans[i - 1][1] if i else 0.0
        hi = spans[i + 1][0] if i + 1 < len(lines) else vdur
        if i:
            lo -= share * (spans[i - 1][1] - spans[i - 1][0])
        if i + 1 < len(lines):
            hi += share * (spans[i + 1][1] - spans[i + 1][0])
        before, after = a - lo, hi - b
        take_before = min(before, need / 2)
        take_after = min(after, need - take_before)
        take_before = min(before, need - take_after)
        a, b = a - take_before, b + take_after
        if i and a < spans[i - 1][1]:
            spans[i - 1][1] = a
        if i + 1 < len(lines) and b > spans[i + 1][0]:
            spans[i + 1][0] = b
        spans[i] = [a, b]
    return spans


def plan(lines, takes, vdur, r):
    """Return segments [{src_a, src_b, out_len, kind}] and per-line out_start."""
    dur = {t["id"]: t["dur"] for t in takes}
    if r.get("max_slow", 0):
        for l, (a, b) in zip(lines, borrow_pauses(lines, dur, vdur, r["max_slow"])):
            l["start"], l["end"] = a, b
    segs, starts = [], {}
    prev = 0.0
    for i, l in enumerate(lines):
        gap = max(0.0, l["start"] - prev)
        if i == 0:
            out_gap = min(gap, r["head_max_sec"])
        else:
            prev_text = lines[i - 1].get("zh", lines[i - 1]["text"]).rstrip()
            want = r["pause_sentence_sec"] if prev_text and prev_text[-1] in "。！？!?…" \
                else r["pause_clause_sec"]
            out_gap = min(max(gap, want), r["pause_max_sec"])
        out_gap = max(out_gap, gap / r["max_speed"])
        if gap > 0:
            segs.append({"src_a": prev, "src_b": l["start"], "out_len": out_gap, "kind": "pause"})
        else:
            segs.append({"src_a": prev, "src_b": prev, "out_len": out_gap, "kind": "pause"})
        starts[l["id"]] = sum(s["out_len"] for s in segs)
        src_len = max(0.04, l["end"] - l["start"])
        out_len = max(dur[l["id"]], src_len / r["max_speed"])
        segs.append({"src_a": l["start"], "src_b": l["end"], "out_len": out_len, "kind": "line",
                     "id": l["id"]})
        prev = l["end"]
    tail = max(0.0, vdur - prev)
    out_tail = max(min(tail, r["tail_max_sec"]), tail / r["max_speed"])
    segs.append({"src_a": prev, "src_b": vdur, "out_len": out_tail, "kind": "pause"})
    # frame-exact cumulative boundaries
    t = 0.0
    for s in segs:
        s["out_a"] = t
        t += s["out_len"]
        s["out_b"] = t
        src = s["src_b"] - s["src_a"]
        s["ratio"] = (s["out_len"] / src) if src > 1e-6 else 1.0
    return segs, starts


def warp_bed(bed, segs, r):
    import librosa
    lo, hi = r["stretch_band"]
    total = int(round(segs[-1]["out_b"] * SR))
    out = np.zeros((total, bed.shape[1]), dtype=np.float32)
    fade = int(0.005 * SR)
    for s in segs:
        oa, ob = int(round(s["out_a"] * SR)), int(round(s["out_b"] * SR))
        n = ob - oa
        if n <= 0:
            continue
        a, b = int(s["src_a"] * SR), int(s["src_b"] * SR)
        piece = bed[a:b]
        if len(piece) == 0:
            continue
        ratio = n / len(piece)
        if ratio >= lo and len(piece) >= 4096 and abs(ratio - 1) > 0.02:
            y = librosa.effects.time_stretch(piece.T, rate=1.0 / ratio).T
        elif ratio < lo:
            y = piece[:n]  # heavy speed-up: keep the opening of the pause
        else:
            y = piece
        if len(y) < n:
            y = np.concatenate([y, np.zeros((n - len(y), y.shape[1]), dtype=np.float32)])
        y = y[:n].copy()
        f = min(fade, n // 2)
        if f:
            y[:f] *= np.linspace(0, 1, f, dtype=np.float32)[:, None]
            y[-f:] *= np.linspace(1, 0, f, dtype=np.float32)[:, None]
        out[oa:ob] = y
    return out


def frame_map(segs, fps, n_src):
    """Source frame index for every output frame."""
    idx = []
    for s in segs:
        fa, fb = int(round(s["out_a"] * fps)), int(round(s["out_b"] * fps))
        n = fb - fa
        if n <= 0:
            continue
        src = s["src_b"] - s["src_a"]
        for j in range(n):
            t = s["src_a"] + (j + 0.5) / n * src
            idx.append(min(n_src - 1, max(0, int(t * fps))))
    return np.asarray(idx, dtype=np.int64)


def render_video(src, dst, idx, info, r):
    w, h, fps = info["width"], info["height"], info["fps"]
    fsize = w * h * 3 // 2
    dec = subprocess.Popen(
        ["ffmpeg", "-v", "error", "-nostats", "-i", str(src), "-an", "-sn", "-f", "rawvideo",
         "-pix_fmt", "yuv420p", "-"], stdout=subprocess.PIPE, bufsize=fsize * 4)
    enc = subprocess.Popen(
        ["ffmpeg", "-y", "-v", "error", "-nostats", "-f", "rawvideo", "-pix_fmt", "yuv420p",
         "-s", f"{w}x{h}", "-r", f"{fps:.6f}", "-i", "-", "-an",
         "-c:v", r["encoder"], "-preset", "p5", "-rc", "vbr", "-cq", str(r["cq"]), "-b:v", "0",
         "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(dst)], stdin=subprocess.PIPE)
    cur, frame = -1, None
    try:
        for k, want in enumerate(idx):
            while cur < want:
                buf = dec.stdout.read(fsize)
                if len(buf) < fsize:
                    break  # source shorter than probed: hold the last frame
                frame, cur = buf, cur + 1
            if frame is None:
                raise RuntimeError("no frame decoded")
            enc.stdin.write(frame)
            if k % 5000 == 0 and k:
                log(f"[s5] {k}/{len(idx)} frames")
    finally:
        enc.stdin.close()
        dec.stdout.close()
        dec.wait()
        enc.wait()
    if enc.returncode:
        raise RuntimeError("encoder failed")


def run(run: Run):
    r = run.cfg["retime"]
    warp = run.cfg["mix"]["bed"] == "original"
    inputs = [run.path("takes.json"), run.path("translated.json"), run.source, r, warp]
    outs = ["retime.json", "video_retimed.mp4"] + (["bed_warped.wav"] if warp else [])
    if stage_fresh(run, "s5", inputs, outs):
        log("[s5] fresh, skipping")
        return
    # translated.json, not lines.json: stage 3 may have cut lines at speaker changes
    lines = run.read_json("translated.json")
    takes = run.read_json("takes.json")
    info = probe(run.source)
    segs, starts = plan(lines, takes, info["duration"], r)
    total = segs[-1]["out_b"]
    run.write_json("retime.json", {"segments": segs, "line_start": starts, "out_duration": total,
                                   "fps": info["fps"]})
    ln = [s for s in segs if s["kind"] == "line"]
    slow = [s for s in ln if s["ratio"] > 1.0]
    log(f"[s5] source {info['duration'] / 60:.1f} min -> dub {total / 60:.1f} min; "
        f"under lines: {len(slow)}/{len(ln)} slowed, worst {max(s['ratio'] for s in ln):.2f}x slow, "
        f"{min(s['ratio'] for s in ln):.2f}x fast; "
        f"time >2x slow: {sum(s['out_len'] for s in ln if s['ratio'] > 2) / 60:.1f} min")

    if warp:
        log("[s5] warping bed")
        bed, _ = read_wav(run.path("bed.wav"))
        write_wav(run.path("bed_warped.wav"), warp_bed(bed, segs, r), SR)

    n_src = info["frames"] or int(info["duration"] * info["fps"])
    idx = frame_map(segs, info["fps"], n_src)
    log(f"[s5] rendering {len(idx)} frames")
    render_video(run.source, run.path("video_retimed.mp4"), idx, info, r)
    stage_done(run, "s5", inputs)
    log("[s5] done")


if __name__ == "__main__":
    run(Run(sys.argv[1], sys.argv[2]))
