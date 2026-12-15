# -*- coding: utf-8 -*-
"""F5-TTS worker. Runs in the `f5tts` env (transformers 5.x), never in the
pipeline env. Loads the checkpoint once and synthesises every unit in the job
at its NATURAL length -- no fix_duration, no speed games -- then trims the
edges and appends a little real silence after the last sound.

    python f5_worker.py job.json

job.json: {"out_dir", "ref_wav", "ref_text", "repo", "ckpt", "vocab_repo",
           "vocab_file", "nfe", "cfg_strength", "sway", "speed", "trim_db",
           "tail_pad_sec", "ref_tail_sec", "units": [{"key", "text", "seed"}]}
Writes out_dir/<key>.wav and out_dir/<key>.json for every unit.
"""
import json
import os
import re
import sys
import tempfile

os.environ.setdefault("HF_HOME", "F:/hf_cache")
import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
import torch  # noqa: E402
from huggingface_hub import hf_hub_download  # noqa: E402
from f5_tts.infer.utils_infer import infer_process, load_model, load_vocoder  # noqa: E402
from f5_tts.model import DiT  # noqa: E402

CFG_V1 = dict(dim=1024, depth=22, heads=16, ff_mult=2, text_dim=512, conv_layers=4)


class _SessionShim:
    """ruaccent's ONNX graphs still want token_type_ids; transformers 5 stopped emitting them."""

    def __init__(self, sess):
        self._s = sess
        self._required = {i.name for i in sess.get_inputs()}

    def __getattr__(self, k):
        return getattr(self._s, k)

    def run(self, out_names, feed, *a, **kw):
        if feed:
            ref = next(iter(feed.values()))
            for name in self._required:
                if name not in feed:
                    feed[name] = np.zeros_like(np.asarray(ref), dtype=np.int64)
        return self._s.run(out_names, feed, *a, **kw)


def load_accentizer():
    from ruaccent import RUAccent
    a = RUAccent()
    a.load(omograph_model_size="turbo3.1", use_dictionary=True, tiny_mode=False,
           workdir=os.environ.get("RUACCENT_DIR", "F:/hf_cache/ruaccent"))
    for holder in (a.accent_model, a.omograph_model, a.stress_usage_predictor, a.yo_homograph_model):
        s = getattr(holder, "session", None)
        if s is not None and not isinstance(s, _SessionShim):
            holder.session = _SessionShim(s)
    return a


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


def prepare_ref(wav_path, text, tail_sec, trim_db):
    """Reference prompt that ends on a real pause, not f5-tts's 50 ms stub."""
    w, sr = sf.read(wav_path, dtype="float32")
    if w.ndim > 1:
        w = w.mean(axis=1)
    a, b = speech_span(w, sr, trim_db)
    w = np.concatenate([w[a:b], np.zeros(int(tail_sec * sr), dtype=np.float32)])
    fd, path = tempfile.mkstemp(suffix=".wav")
    os.close(fd)
    sf.write(path, w, sr)
    text = text.strip()
    text = text + " " if text.endswith(".") else text + ". "
    return path, text


def tts_text(text):
    """What the model is asked to say.

    F5 drops a quoted fragment after a sentence end ('голос. «Фамилия Чжао...».'
    came back as 'голос.' every draw), so quotes and ellipses are taken out:
    the words are what matters, the typography is not spoken anyway.
    """
    text = re.sub(r"[«»\"“”„‟‹›]", "", text)
    # an ellipsis is a hesitation, not a sentence end: as a full stop it left a
    # one-word "sentence" behind it ('ради. меня?') that the model dropped
    text = re.sub(r"\s*(?:\.\s*){2,}|\s*…", " — ", text)
    text = re.sub(r"\s+([.,!?;:])", r"\1", text)
    text = re.sub(r"([.,!?;:])(?=[.,!?;:])", "", text)
    text = re.sub(r"\s{2,}", " ", text).strip()
    text = re.sub(r"(\s*—\s*)+$", "", text).strip()  # a dangling pause at the end says nothing
    return text


def main():
    job = json.load(open(sys.argv[1], encoding="utf-8"))
    out = job["out_dir"]
    os.makedirs(out, exist_ok=True)
    ckpt = hf_hub_download(repo_id=job["repo"], filename=job["ckpt"])
    vocab = hf_hub_download(repo_id=job["vocab_repo"], filename=job["vocab_file"])
    vocoder = load_vocoder(vocoder_name="vocos")
    model = load_model(DiT, CFG_V1, ckpt, vocab_file=vocab, mel_spec_type="vocos")
    acc = load_accentizer()
    ref_audio, ref_text = prepare_ref(job["ref_wav"], open(job["ref_text"], encoding="utf-8").read(),
                                      float(job["ref_tail_sec"]), float(job["trim_db"]))
    trim_db = float(job["trim_db"])
    tail_pad = float(job["tail_pad_sec"])
    print(f"[tts] model ready, {len(job['units'])} units", flush=True)

    for i, u in enumerate(job["units"]):
        text = tts_text(u["text"])
        try:
            text = acc.process_all(text)
        except Exception as e:
            print(f"  !! accent failed on {u['key']}: {type(e).__name__}", flush=True)
        if text and text[-1] not in ".!?…,:;":
            text += "."
        # A pause dash and a closing full stop after the final mark: the model
        # releases the last phoneme and goes quiet instead of stopping
        # mid-syllable. Measured on 7 chopped lines x 2 seeds: 12/14 abrupt
        # endings without it, 0/14 with exactly this "… —." ending; a dash
        # alone (no final stop) left 8/22 abrupt; spaces or dots do nothing.
        text += " —."
        torch.manual_seed(int(u["seed"]))
        w, sr, _ = infer_process(
            ref_audio, ref_text, text, model, vocoder, mel_spec_type="vocos",
            nfe_step=int(u.get("nfe", job["nfe"])),
            cfg_strength=float(u.get("cfg_strength", job["cfg_strength"])),
            sway_sampling_coef=float(job["sway"]), speed=float(job["speed"]),
            cross_fade_duration=0.15, fix_duration=None, device="cuda")
        w = np.asarray(w, dtype=np.float32)
        a, b = speech_span(w, sr, trim_db)
        a = max(0, a - int(0.03 * sr))
        b = min(len(w), b + int(0.02 * sr))
        w = w[a:b]
        # fade the last 10 ms (already inside near-silence) and append real silence
        n_f = min(len(w), int(0.010 * sr))
        if n_f:
            w[-n_f:] *= np.linspace(1, 0, n_f, dtype=np.float32)
        w = np.concatenate([w, np.zeros(int(tail_pad * sr), dtype=np.float32)])
        path = os.path.join(out, u["key"] + ".wav")
        sf.write(path, w, sr)
        rec = {"key": u["key"], "text": text, "seed": u["seed"], "dur": round(len(w) / sr, 4)}
        json.dump(rec, open(os.path.join(out, u["key"] + ".json"), "w", encoding="utf-8"),
                  ensure_ascii=False)
        if (i + 1) % 20 == 0:
            print(f"[tts] {i + 1}/{len(job['units'])}", flush=True)
    print(f"[tts] DONE peak VRAM {torch.cuda.max_memory_reserved() / 2**20:.0f} MiB", flush=True)


if __name__ == "__main__":
    main()
