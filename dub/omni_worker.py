# -*- coding: utf-8 -*-
"""OmniVoice (k2-fsa) worker. Same job file as f5_worker.py, so stage 4 can
switch engines with one config line (tts.engine). Runs in its own venv:
config.yaml python.omni.

Why it exists: v1 measured OmniVoice at F5's speed with 0 reference leaks in
88 takes, exact duration control and a `speed=` knob that slows the read
without raising WER -- the three things F5 cannot do. Unverified by ear on
Russian stress; that is what the audition is for.
"""
import json
import os
import re
import sys

os.environ.setdefault("HF_HOME", "F:/hf_cache")
import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
import torch  # noqa: E402

SR = 24000


def speech_span(wav, sr, thresh_db):
    win = max(1, int(0.010 * sr))
    n = len(wav) // win * win
    if n < win:
        return 0, len(wav)
    env = np.sqrt((wav[:n].reshape(-1, win) ** 2).mean(axis=1))
    peak = env.max()
    if peak <= 0:
        return 0, len(wav)
    keep = np.nonzero(env > peak * 10 ** (thresh_db / 20))[0]
    if keep.size == 0:
        return 0, len(wav)
    return int(keep[0]) * win, min(len(wav), int(keep[-1] + 1) * win)


def plain(text):
    """OmniVoice has never seen RUAccent '+' marks or F5's typography tricks."""
    text = text.replace("+", "")
    text = re.sub(r"[«»\"“”„‟‹›]", "", text)
    text = re.sub(r"\s*(?:\.\s*){2,}|\s*…", " — ", text)
    text = re.sub(r"\s+([.,!?;:])", r"\1", text)
    text = re.sub(r"\s{2,}", " ", text).strip()
    text = re.sub(r"(\s*—\s*)+$", "", text).strip()
    if text and text[-1] not in ".!?":
        text += "."
    return text


def main():
    job = json.load(open(sys.argv[1], encoding="utf-8"))
    out = job["out_dir"]
    os.makedirs(out, exist_ok=True)
    from omnivoice import OmniVoice
    model = OmniVoice.from_pretrained("k2-fsa/OmniVoice", device_map="cuda:0", dtype=torch.float16)
    ref_text = plain(open(job["ref_text"], encoding="utf-8").read())
    prompt = model.create_voice_clone_prompt(ref_audio=job["ref_wav"], ref_text=ref_text)
    trim_db, tail_pad = float(job["trim_db"]), float(job["tail_pad_sec"])
    speed = float(job.get("speed", 1.0))
    suffix = job.get("text_suffix", "")
    extra = float(job.get("duration_extra_sec", 0.0))
    steps = int(job.get("num_step", 32))
    print(f"[tts] OmniVoice ready, {len(job['units'])} units, speed {speed}", flush=True)
    for i, u in enumerate(job["units"]):
        text = plain(u["text"]) + suffix
        torch.manual_seed(int(u["seed"]))
        audio = model.generate(text=text, speed=speed, num_step=steps, voice_clone_prompt=prompt)
        w = np.asarray(audio[0], dtype=np.float32).reshape(-1)
        if extra > 0:
            # second pass at the measured length plus a little room, so the
            # last syllable is not squeezed against the end of the take
            torch.manual_seed(int(u["seed"]))
            audio = model.generate(text=text, speed=speed, num_step=steps, voice_clone_prompt=prompt,
                                   duration=len(w) / SR + extra, postprocess_output=False)
            w = np.asarray(audio[0], dtype=np.float32).reshape(-1)
        a, b = speech_span(w, SR, trim_db)
        a = max(0, a - int(0.03 * SR))
        b = min(len(w), b + int(0.02 * SR))
        w = w[a:b]
        n_f = min(len(w), int(0.010 * SR))
        if n_f:
            w[-n_f:] *= np.linspace(1, 0, n_f, dtype=np.float32)
        w = np.concatenate([w, np.zeros(int(tail_pad * SR), dtype=np.float32)])
        sf.write(os.path.join(out, u["key"] + ".wav"), w, SR)
        json.dump({"key": u["key"], "text": text, "seed": u["seed"], "dur": round(len(w) / SR, 4)},
                  open(os.path.join(out, u["key"] + ".json"), "w", encoding="utf-8"), ensure_ascii=False)
        if (i + 1) % 20 == 0:
            print(f"[tts] {i + 1}/{len(job['units'])}", flush=True)
    print(f"[tts] DONE peak VRAM {torch.cuda.max_memory_reserved() / 2**20:.0f} MiB", flush=True)


if __name__ == "__main__":
    main()
