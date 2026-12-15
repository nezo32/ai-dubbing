# -*- coding: utf-8 -*-
"""Shared helpers: config, paths, stage manifests, ffmpeg, audio IO."""
import hashlib
import io
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import yaml

os.environ.setdefault("HF_HOME", "F:/hf_cache")
os.environ.setdefault("PYTHONIOENCODING", "utf-8")
if hasattr(sys.stdout, "buffer"):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parent.parent


def load_config():
    with open(ROOT / "config.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_secrets():
    p = ROOT / "secrets.env"
    if p.exists():
        for line in p.read_text(encoding="utf-8").splitlines():
            if "=" in line and not line.startswith("#"):
                k, v = line.split("=", 1)
                if k.strip() == "DEEPSEEK_API_KEY":
                    os.environ.setdefault("DEEPSEEK_API_KEY", v.strip())


class Run:
    """One working tree under runs/<name>/."""

    def __init__(self, name, source):
        self.name = name
        self.dir = ROOT / "runs" / name
        self.dir.mkdir(parents=True, exist_ok=True)
        self.source = Path(source)
        self.cfg = load_config()

    def path(self, *parts):
        return self.dir.joinpath(*parts)

    def read_json(self, name):
        with open(self.path(name), encoding="utf-8") as f:
            return json.load(f)

    def write_json(self, name, obj):
        with open(self.path(name), "w", encoding="utf-8") as f:
            json.dump(obj, f, ensure_ascii=False, indent=1)


# ------------------------------------------------------------- manifests ---
def sha1_of(*items):
    h = hashlib.sha1()
    for it in items:
        if isinstance(it, Path):
            if it.exists():
                st = it.stat()
                h.update(f"{it.name}:{st.st_size}:{int(st.st_mtime)}".encode())
            else:
                h.update(f"{it.name}:missing".encode())
        else:
            h.update(json.dumps(it, sort_keys=True, ensure_ascii=False).encode())
    return h.hexdigest()


def stage_fresh(run, stage, inputs, outputs):
    """True if every output exists and the manifest matches the inputs."""
    man = run.path(f"{stage}.manifest.json")
    if not man.exists() or not all(run.path(o).exists() for o in outputs):
        return False
    with open(man, encoding="utf-8") as f:
        return json.load(f).get("key") == sha1_of(*inputs)


def stage_done(run, stage, inputs):
    run.write_json(f"{stage}.manifest.json", {"key": sha1_of(*inputs), "at": time.time()})


# ---------------------------------------------------------------- ffmpeg ---
def sh(cmd, **kw):
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8",
                       errors="replace", **kw)
    if r.returncode:
        raise RuntimeError(f"{cmd[0]} failed ({r.returncode}):\n{r.stderr[-2000:]}")
    return r.stdout


def probe(path):
    out = sh(["ffprobe", "-v", "error", "-print_format", "json", "-show_streams",
              "-show_format", str(path)])
    j = json.loads(out)
    v = next((s for s in j["streams"] if s["codec_type"] == "video"), None)
    a = next((s for s in j["streams"] if s["codec_type"] == "audio"), None)
    num, den = v["r_frame_rate"].split("/")
    return {"fps": int(num) / int(den), "width": v["width"], "height": v["height"],
            "duration": float(j["format"]["duration"]),
            "frames": int(v.get("nb_frames") or 0),
            "audio_rate": int(a["sample_rate"]) if a else 0}


def extract_audio(src, dst, sr, channels):
    sh(["ffmpeg", "-y", "-v", "error", "-i", str(src), "-vn", "-ac", str(channels),
        "-ar", str(sr), "-c:a", "pcm_s16le", str(dst)])


def read_wav(path, sr=None, mono=False):
    y, r = sf.read(str(path), dtype="float32", always_2d=True)
    if mono and y.shape[1] > 1:
        y = y.mean(axis=1, keepdims=True)
    if sr and r != sr:
        import librosa
        y = librosa.resample(y.T, orig_sr=r, target_sr=sr).T
        r = sr
    return np.ascontiguousarray(y), r


def write_wav(path, y, sr):
    sf.write(str(path), y, sr, subtype="PCM_16")


def rms_db(y):
    y = np.asarray(y, dtype=np.float32)
    if y.size == 0:
        return -120.0
    return float(20 * np.log10(np.sqrt(np.mean(y ** 2)) + 1e-9))


def log(msg):
    print(msg, flush=True)
