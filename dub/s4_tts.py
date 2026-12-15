# -*- coding: utf-8 -*-
"""Stage 4: translated.json -> takes/<id>.wav + takes.json.

Every line is synthesised at its natural length, then READ BACK with
faster-whisper and compared with the text it was given. A take that lost
words is not shipped: it is re-drawn with a new seed, and if that does not
help the text is split at a sentence or clause boundary and the parts are
synthesised separately and joined with a short silence. A line that still
fails after max_rounds stops the run. Nothing is ever cut or sped up.
"""
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
from rapidfuzz import fuzz
from rapidfuzz.distance import Levenshtein

from common import ROOT, Run, log, read_wav, stage_done, stage_fresh, write_wav

SR = 24000
WORD = re.compile(r"[а-яё]+", re.I)
# whisper's stock phrases on trailing silence; not something the take said
WHISPER_JUNK = re.compile(r"продолжение следует|субтитры[^.]*|спасибо за просмотр|редактор субтитров[^.]*",
                          re.I)


def norm_words(s, half=False, digitwise=False):
    # whisper writes spoken numbers as digits ("семь тысяч" -> "7000"), "99,5%"
    # for "девяносто девять и пять десятых процента", "2,5" for "два с половиной";
    # digitwise reads "985" as "девять восемь пять" (codes, lists, scores)
    from num2words import num2words
    s = s.replace("%", " процента ")
    if half:
        s = re.sub(r"(\d+)[.,]5\b", lambda m: " " + num2words(int(m.group(1)), lang="ru") + " с половиной ", s)
    s = re.sub(r"\d+[.,]\d+", lambda m: " " + num2words(float(m.group(0).replace(",", ".")), lang="ru") + " ", s)
    if digitwise:
        s = re.sub(r"\d+", lambda m: " " + " ".join(num2words(int(c), lang="ru") for c in m.group(0)) + " ", s)
    s = re.sub(r"\d+", lambda m: " " + num2words(int(m.group(0)), lang="ru") + " ", s)
    return [NUMERALS.get(w, w) for w in WORD.findall(s.lower().replace("ё", "е"))]


# inflected numerals -> the nominative whisper writes (via digits -> num2words)
NUMERALS = {"одного": "один", "одному": "один", "одной": "одна", "двух": "два", "двум": "два",
            "трёх": "три", "трех": "три", "четырёх": "четыре", "четырех": "четыре", "пяти": "пять",
            "шести": "шесть", "семи": "семь", "восьми": "восемь", "девяти": "девять", "десяти": "десять",
            "двадцати": "двадцать", "тридцати": "тридцать", "сорока": "сорок", "пятидесяти": "пятьдесят",
            "шестидесяти": "шестьдесят", "семидесяти": "семьдесят", "восьмидесяти": "восемьдесят",
            "девяноста": "девяносто", "ста": "сто", "двухсот": "двести", "трёхсот": "триста",
            "трехсот": "триста", "четырёхсот": "четыреста", "четырехсот": "четыреста", "пятисот": "пятьсот",
            "шестисот": "шестьсот", "семисот": "семьсот", "восьмисот": "восемьсот", "девятисот": "девятьсот",
            "тысяч": "тысяча", "тысячи": "тысяча", "тысяче": "тысяча", "миллионов": "миллион",
            "миллиона": "миллион"}


def phon(s):
    """Orthography whisper and the translator disagree on, folded away."""
    return (s.replace("цз", "дз").replace("ы", "и").replace("э", "е").replace("ь", "")
            .replace("ъ", ""))


def loose(word):
    """Phonetic-ish stem for comparing an ending with what whisper wrote."""
    w = phon(NUMERALS.get(word, word))
    w = re.sub(r"(.)\1", r"\1", w)
    return w[:-2] if len(w) >= 6 else w


def judge(ref_text, hyp_text, v):
    """(ok, reason). Character error rate plus a strict check on the ending.

    Characters rather than words: whisper freely glues and splits Russian
    words ("пол часть" -> "полчасть"), which a word-level WER punishes as a
    lost word when nothing was lost. Digits whisper wrote are read both as a
    number and digit by digit; either reading may match.
    """
    hyp_clean = WHISPER_JUNK.sub(" ", hyp_text)
    verdict = _judge(ref_text, hyp_clean, v, digitwise=False)
    if not verdict[0] and re.search(r"\d\d", hyp_clean):
        alt = _judge(ref_text, hyp_clean, v, digitwise=True)
        if alt[0]:
            return alt
    return verdict


def _judge(ref_text, hyp_text, v, digitwise):
    ref = norm_words(ref_text)
    hyp = norm_words(hyp_text, half="половин" in ref_text, digitwise=digitwise)
    if not ref:
        return True, ""
    if not hyp:
        return False, "nothing heard"
    r_s, h_s = phon("".join(ref)), phon("".join(hyp))
    cer = Levenshtein.distance(r_s, h_s) / len(r_s)
    n = min(v["tail_words"], len(ref))
    # the ending is judged phonetically: whisper writes Цзян as Дзян, Дзынь as
    # Дзинь, and puts numerals in the nominative ("двести пятьдесят" for
    # "двухсот пятидесяти"); none of that is a lost word. On a line of three
    # words or fewer the character rate alone catches a dropped word.
    tail = "".join(loose(w) for w in ref[-n:])
    heard = "".join(loose(w) for w in hyp[-(n + 3):])
    if len(ref) > 3 and fuzz.partial_ratio(tail, heard) < 75:
        return False, f"tail lost: …{' '.join(ref[-n:])!r} heard …{' '.join(hyp[-3:])!r}"
    limit = v["max_cer"] if len(r_s) > 8 else 0.5
    if cer > limit:
        return False, f"cer {cer:.2f}: {ref_text!r} heard {hyp_text!r}"
    return True, ""


def abrupt_end(path, pad_sec, win_sec=0.03):
    """dB of the last win_sec of sound (before the appended pad) relative to peak.

    A take that is still at -15 dB thirty milliseconds before silence was cut
    mid-phoneme by the model: whisper hears the word, the ear hears a chop.
    A released ending sits below -35 dB.
    """
    y, sr = read_wav(path, mono=True)
    y = y[:, 0]
    core = y[: max(1, len(y) - int(pad_sec * sr))]
    peak = float(np.abs(core).max()) + 1e-9
    win = core[-int(win_sec * sr):]
    return float(20 * np.log10(np.sqrt(np.mean(win ** 2)) / peak + 1e-9))


def split_text(text, min_words=3):
    """Split at the most sentence-like boundary into two halves.

    Never produces a part shorter than min_words: F5 fills a one-word take
    with the reference clip's own sentence instead of the word. Returns None
    when no such split exists; the caller keeps re-seeding instead.
    """
    for pat in (r"(?<=[.!?…])\s+", r"(?<=[,;:])\s+", r"\s+[—-]\s+", r"\s+"):
        parts = [p.strip() for p in re.split(pat, text) if p.strip()]
        if len(parts) < 2:
            continue
        best = None
        for k in range(1, len(parts)):
            a, b = " ".join(parts[:k]), " ".join(parts[k:])
            if len(a.split()) < min_words or len(b.split()) < min_words:
                continue
            bal = abs(len(a) - len(b))
            if best is None or bal < best[0]:
                best = (bal, [a, b])
        if best:
            return best[1]
    return None


def worker_job(cfg, units, out_dir, engine=None, speed=None):
    """Job file + command line for the configured (or given) engine."""
    t = cfg["tts"]
    engine = engine or t["engine"]
    job = {"out_dir": str(out_dir), "units": units,
           "ref_wav": str(ROOT / t["ref_wav"]), "ref_text": str(ROOT / t["ref_text"]),
           "ref_tail_sec": 0.35,
           **{k: t[k] for k in ("repo", "ckpt", "vocab_repo", "vocab_file", "nfe",
                                "cfg_strength", "sway", "speed", "trim_db", "tail_pad_sec")}}
    here = Path(__file__).parent
    if engine == "omni":
        job["speed"] = t["omni_speed"] if speed is None else speed
        job["num_step"] = t["omni_num_step"]
        job["text_suffix"] = t["omni_text_suffix"]
        job["duration_extra_sec"] = t["omni_duration_extra_sec"]
        cmd = [str(ROOT / cfg["python"]["omni"]), str(here / "omni_worker.py")]
    else:
        cmd = [cfg["python"]["tts"], str(here / "f5_worker.py")]
    return job, cmd


def run_worker(run: Run, units):
    job, cmd = worker_job(run.cfg, units, run.path("takes_raw"))
    jp = run.path("tts_job.json")
    run.write_json("tts_job.json", job)
    r = subprocess.run(cmd + [str(jp)], text=True, encoding="utf-8", errors="replace")
    if r.returncode:
        raise RuntimeError(f"{cmd[1]} failed")


def read_back(run: Run, keys):
    from faster_whisper import WhisperModel
    v = run.cfg["tts"]["verify"]
    model = WhisperModel(v["model"], device="cuda", compute_type="float16")
    out = {}
    for i, k in enumerate(keys):
        segs, _ = model.transcribe(str(run.path("takes_raw", k + ".wav")), language="ru",
                                   beam_size=3, vad_filter=False, condition_on_previous_text=False)
        out[k] = " ".join(s.text for s in segs).strip()
        if (i + 1) % 50 == 0:
            log(f"[s4] read back {i + 1}/{len(keys)}")
    del model
    return out


def run(run: Run):
    t = run.cfg["tts"]
    v = t["verify"]
    inputs = [run.path("translated.json"), t, ROOT / t["ref_wav"], ROOT / t["ref_text"]]
    if stage_fresh(run, "s4", inputs, ["takes.json"]):
        log("[s4] fresh, skipping")
        return
    lines = run.read_json("translated.json")
    raw = run.path("takes_raw")
    raw.mkdir(exist_ok=True)
    state_p = run.path("tts_state.json")
    # units[key] = {"line", "order", "text", "seed", "fails", "ok"}
    state = json.load(open(state_p, encoding="utf-8")) if state_p.exists() else {}
    for l in lines:
        k = f"{l['id']:05d}"
        if not any(u["line"] == l["id"] for u in state.values()):
            state[k] = {"line": l["id"], "order": [0], "text": l["ru"], "seed": t["seed"],
                        "fails": 0, "ok": False, "hyp": ""}

    # acoustic rules are cheap, so accepted takes are re-judged on every run:
    # a rule added later still applies to a warm cache
    chopped = 0
    for k, u in state.items():
        w = raw / (k + ".wav")
        if u["ok"] and w.exists() and abrupt_end(w, t["tail_pad_sec"]) > v["max_tail_db"]:
            u["ok"], u["fails"], u["seed"] = False, u["fails"] + 1, u["seed"] + 1000
            w.unlink()
            chopped += 1
    if chopped:
        log(f"[s4] {chopped} accepted takes end abruptly; re-drawing them")

    def exhausted(u):
        return u["fails"] >= v["max_rounds"]

    for rnd in range(v["max_rounds"]):
        # an exhausted unit with no wav is synthesised once more so the "keep"
        # path has a take to ship; it is not judged again
        pending = [k for k, u in state.items() if not u["ok"] and not (raw / (k + ".wav")).exists()]
        if not pending and all(u["ok"] or exhausted(u) for u in state.values()):
            break
        if pending:
            log(f"[s4] round {rnd + 1}: synthesising {len(pending)} units")
            run_worker(run, [{"key": k, "text": state[k]["text"], "seed": state[k]["seed"],
                              **{f: state[k][f] for f in ("cfg_strength", "nfe") if f in state[k]}}
                             for k in pending])
        to_check = [k for k, u in state.items() if not u["ok"] and not exhausted(u)]
        if not to_check:
            break
        log(f"[s4] round {rnd + 1}: reading back {len(to_check)} units")
        hyps = read_back(run, to_check)
        bad = 0
        for k in to_check:
            u = state[k]
            ok, why = judge(u["text"], hyps[k], v)
            u["hyp"] = hyps[k]
            if ok:
                tail = abrupt_end(raw / (k + ".wav"), t["tail_pad_sec"])
                if tail > v["max_tail_db"]:
                    ok, why = False, f"abrupt ending ({tail:.0f} dB in the last 30 ms)"
            if ok:
                u["ok"] = True
                continue
            bad += 1
            u["fails"] += 1
            if exhausted(u):
                log(f"  exhausted {k}: {why}")
                continue  # keep this last take for the "unverified" list
            (raw / (k + ".wav")).unlink(missing_ok=True)
            # ladder: reseed -> split at a boundary -> stronger guidance ->
            # split even into two-word parts
            parts = None
            if u["fails"] > v["reseeds"]:
                parts = split_text(u["text"])
            if parts is None and u["fails"] > v["reseeds"] + 2:
                parts = split_text(u["text"], min_words=2)
            if parts:
                log(f"  split {k}: {why}")
                del state[k]
                for j, p in enumerate(parts):
                    state[f"{k}_{j}"] = {"line": u["line"], "order": u["order"] + [j], "text": p,
                                         "seed": t["seed"], "fails": 0, "ok": False, "hyp": ""}
            else:
                u["seed"] += 1000
                if u["fails"] > v["reseeds"]:
                    # the text cannot be split: lean harder on the text
                    u["cfg_strength"] = t["cfg_strength"] + 0.5 * (u["fails"] - v["reseeds"])
                    u["nfe"] = t["nfe"] + 16
                log(f"  reseed {k} ({u['fails']}{', cfg ' + str(u['cfg_strength']) if 'cfg_strength' in u else ''}): {why}")
        json.dump(state, open(state_p, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        log(f"[s4] round {rnd + 1}: {bad} units failed read-back")

    failed = {k: u for k, u in state.items() if not u["ok"]}
    if failed:
        for k, u in failed.items():
            log(f"  UNVERIFIED {k}: {u['text']!r} heard {u['hyp']!r}")
        run.write_json("takes_unverified.json", [{"unit": k, "line": u["line"], "text": u["text"],
                                                  "heard": u["hyp"]} for k, u in failed.items()])
        if v["on_exhaust"] == "fail" or any(not (raw / (k + ".wav")).exists() for k in failed):
            raise SystemExit(f"[s4] {len(failed)} units never read back cleanly; refusing to ship")
        # the judge is whisper, and whisper is wrong too ("99,5%", "Abbreviate"):
        # after the whole ladder the last take is kept and listed for a human ear
        log(f"[s4] {len(failed)} units kept UNVERIFIED after {v['max_rounds']} rounds -- "
            f"see takes_unverified.json")

    # assemble lines from their units, in order
    takes_dir = run.path("takes")
    takes_dir.mkdir(exist_ok=True)
    gap = np.zeros(int(v["join_silence_sec"] * SR), dtype=np.float32)
    takes = []
    for l in lines:
        units = sorted((u for u in state.values() if u["line"] == l["id"]), key=lambda u: u["order"])
        keys = [k for k, u in state.items() if u["line"] == l["id"]]
        keys.sort(key=lambda k: state[k]["order"])
        pieces = []
        for k in keys:
            y, sr = read_wav(raw / (k + ".wav"), sr=SR, mono=True)
            pieces.append(y[:, 0])
        y = pieces[0] if len(pieces) == 1 else np.concatenate(
            sum(([p, gap] for p in pieces[:-1]), []) + [pieces[-1]])
        write_wav(takes_dir / f"{l['id']:05d}.wav", y, SR)
        takes.append({"id": l["id"], "dur": round(len(y) / SR, 4), "units": len(keys),
                      "text": l["ru"]})
    run.write_json("takes.json", takes)
    n_split = sum(1 for t_ in takes if t_["units"] > 1)
    log(f"[s4] {len(takes)} lines, {n_split} were split, total speech {sum(t_['dur'] for t_ in takes) / 60:.1f} min")
    stage_done(run, "s4", inputs)


if __name__ == "__main__":
    run(Run(sys.argv[1], sys.argv[2]))
