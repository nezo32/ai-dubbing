# -*- coding: utf-8 -*-
"""Stage 2: vocals.wav -> lines.json.

faster-whisper large-v3 with word timestamps, then the words are cut into
LINES: short, sentence-shaped units that each become one TTS take. Short
lines are deliberate -- the synthesiser drops the end of long ones, and
stops dead on fragments, so the target band is roughly 1.5-4 s.

Whisper's own punctuation is not trusted: on Chinese it settles into either a
punctuating or a run-on mode per file and the run-on mode emits no marks at
all. So the marks are stripped and restored with FunASR's ct-punc, which only
ever inserts marks and never touches a character -- the restored text maps
back onto the timed words by counting characters.

lines.json: [{"id": 7, "start": 12.34, "end": 15.01, "text": "..."}]
"""
import re
import sys

from common import Run, log, read_wav, stage_done, stage_fresh, write_wav

CJK = re.compile(r"[一-鿿]")
MARK = re.compile(r"[^一-鿿0-9A-Za-z぀-ヿ]")  # anything that is not a character
SENT_END = "。！？!?…"
CLAUSE_END = "，,、；;：:"
PUNC_MODEL = "iic/punc_ct-transformer_zh-cn-common-vocab272727-pytorch"
# Whisper's favourite Chinese hallucinations on silence/music.
JUNK = ["字幕", "订阅", "点赞", "明镜", "转发", "打赏", "感谢观看", "谢谢观看",
        "请不吝", "下期再见", "我们下次再见", "Amara.org"]


def transcribe(run: Run):
    from faster_whisper import WhisperModel
    a = run.cfg["asr"]
    wav, _ = read_wav(run.path("vocals.wav"), sr=16000, mono=True)
    write_wav(run.path("vocals16k.wav"), wav, 16000)
    model = WhisperModel(a["model"], device="cuda", compute_type=a["compute_type"])
    # No initial_prompt: on Chinese, large-v3 hallucinates the prompt's own
    # sentence over the first half-minute of a file. Punctuation comes from
    # ct-punc, so the prompt had nothing left to buy.
    segs, _ = model.transcribe(
        str(run.path("vocals16k.wav")), language=a["language"], beam_size=a["beam_size"],
        word_timestamps=True, vad_filter=True, condition_on_previous_text=True)
    words, raw = collect(segs, a, log_every=50)
    run.write_json("asr_raw.json", raw)
    words = fill_gaps(model, wav[:, 0], words, a)
    del model
    return words


def fill_gaps(model, wav, words, a):
    """Re-transcribe speech the first pass left without words.

    Whisper on Chinese is unstable at the start of a file and around music:
    it drops whole windows or emits a few quote marks for 30 s of dialogue.
    Silero VAD says where speech is; any speech region with almost no words
    is decoded again on its own, with no prompt and no carried context.
    """
    from faster_whisper.vad import VadOptions, get_speech_timestamps
    regions = [(t["start"] / 16000, t["end"] / 16000) for t in get_speech_timestamps(
        wav, VadOptions(min_speech_duration_ms=300, min_silence_duration_ms=500))]
    added, holes = [], 0
    for ra, rb in regions:
        if rb - ra < a["gap_min_sec"]:
            continue
        covered = sum(max(0.0, min(w["end"], rb) - max(w["start"], ra)) for w in words)
        if covered / (rb - ra) >= a["gap_cover_frac"]:
            continue
        holes += 1
        i0, i1 = int(ra * 16000), int(rb * 16000)
        segs, _ = model.transcribe(
            wav[i0:i1], language=a["language"], beam_size=a["beam_size"], word_timestamps=True,
            vad_filter=False, condition_on_previous_text=False, initial_prompt=None)
        ws, _ = collect(segs, a, offset=ra)
        # drop whatever the first pass did put inside this region; it was junk
        words = [w for w in words if w["end"] <= ra or w["start"] >= rb]
        added.extend(ws)
    log(f"[s2] coverage: {holes} speech regions re-decoded, {len(added)} words recovered")
    return sorted(words + added, key=lambda w: w["start"])


def collect(segs, a, offset=0.0, log_every=0):
    words, raw = [], []
    prev_text, repeats = "", 0
    for s in segs:
        raw.append({"start": s.start + offset, "end": s.end + offset, "text": s.text})
        if any(j in s.text for j in JUNK):
            continue
        # the same text again and again is Whisper looping, not the narrator
        core = MARK.sub("", s.text)
        repeats = repeats + 1 if core and core == prev_text else 0
        prev_text = core
        if repeats >= 1:
            continue
        ws = [{"start": w.start + offset, "end": w.end + offset, "text": MARK.sub("", w.word)}
              for w in s.words or []]
        ws = [w for w in ws if w["text"]]
        if not ws:
            continue
        # A segment far longer than a sentence is Whisper gluing a whole window
        # together; its word timestamps are garbage, so spread the words
        # across the segment by character count instead.
        if s.end - s.start > a["segment_retime_sec"]:
            n = sum(len(w["text"]) for w in ws)
            t, span = s.start + offset, s.end - s.start
            for w in ws:
                w["start"] = t
                t += span * len(w["text"]) / n
                w["end"] = t
        # Whisper lets a word's start drift back across a pause or music
        # (a 5-character line spanning 14 s on pangzi). No spoken word lasts
        # 1.5 s; pull its start up to its end so the silence becomes a gap.
        for w in ws:
            if w["end"] - w["start"] > a["word_max_sec"]:
                w["start"] = w["end"] - 0.4
        ws[-1]["seg_end"] = True
        words.extend(ws)
        if log_every and len(raw) % log_every == 0:
            log(f"[s2] {(s.end + offset) / 60:.1f} min transcribed")
    return words, raw


def punctuate(words, window=400):
    """Restore marks with ct-punc and attach each to the word it follows."""
    from funasr import AutoModel
    model = AutoModel(model=PUNC_MODEL, device="cuda:0", disable_update=True,
                      disable_pbar=True, disable_log=True)
    i, added = 0, 0
    while i < len(words):
        j, n = i, 0
        while j < len(words) and n < window:
            n += len(words[j]["text"])
            j += 1
        chunk = words[i:j]
        joined = "".join(w["text"] for w in chunk)
        res = model.generate(input=joined)
        got = (res[0].get("text") if res else "") or ""
        if MARK.sub("", got) != joined:
            log(f"[s2] ct-punc changed characters in window {i}; leaving it unpunctuated")
            i = j
            continue
        pos = 0
        for w in chunk:
            need, start = len(w["text"]), pos
            while pos < len(got) and need:
                if not MARK.match(got[pos]):
                    need -= 1
                pos += 1
            while pos < len(got) and MARK.match(got[pos]):
                pos += 1
            w["text"] = got[start:pos].strip()
            added += len(MARK.findall(w["text"]))
        i = j
    log(f"[s2] ct-punc added {added} marks")
    return words


def cut_lines(words, a):
    """Cut the word stream into takes.

    In order: a long silence always starts a new line; sentence punctuation
    ends a line; past line_max_sec a clause boundary (comma or a Whisper
    segment edge) ends it; past line_hard_sec anything does.
    """
    lines, cur = [], []

    def flush():
        if cur:
            text = "".join(w["text"] for w in cur).strip()
            if CJK.search(text):
                lines.append({"start": cur[0]["start"], "end": cur[-1]["end"], "text": text})
        cur.clear()

    for w in words:
        if cur and w["start"] - cur[-1]["end"] > a["split_gap_sec"]:
            flush()
        cur.append(w)
        dur = cur[-1]["end"] - cur[0]["start"]
        t = w["text"]
        end_sent = bool(t) and t[-1] in SENT_END
        end_clause = (bool(t) and t[-1] in CLAUSE_END) or w.get("seg_end", False)
        if end_sent or (dur >= a["line_max_sec"] and end_clause) or dur >= a["line_hard_sec"]:
            flush()
    flush()

    # glue fragments too short to be a good take onto the previous line
    out = []
    for ln in lines:
        d = ln["end"] - ln["start"]
        if out and d < a["line_min_sec"] and ln["start"] - out[-1]["end"] <= a["glue_gap_sec"] \
                and ln["end"] - out[-1]["start"] <= a["line_hard_sec"]:
            out[-1]["end"] = ln["end"]
            out[-1]["text"] += ln["text"]
            continue
        out.append(ln)
    # a line of one or two characters ("Яояо.", "Дзынь.") is never its own
    # take: F5 answers a one-word text with a stock phrase. Glue it to the
    # shorter neighbour whatever the gap -- the picture absorbs the gap.
    lines, out = out, []
    for i, ln in enumerate(lines):
        if len(CJK.findall(ln["text"])) > a["line_min_chars"] or not (out or i + 1 < len(lines)):
            out.append(ln)
            continue
        prev_ok = out and ln["end"] - out[-1]["start"] <= a["line_hard_sec"]
        next_ok = i + 1 < len(lines) and lines[i + 1]["end"] - ln["start"] <= a["line_hard_sec"]
        if prev_ok and (not next_ok or out[-1]["end"] - out[-1]["start"]
                        <= lines[i + 1]["end"] - lines[i + 1]["start"]):
            out[-1]["end"] = ln["end"]
            out[-1]["text"] += ln["text"]
        elif next_ok:
            lines[i + 1]["start"] = ln["start"]
            lines[i + 1]["text"] = ln["text"] + lines[i + 1]["text"]
        else:
            out.append(ln)  # a lone fragment between two long lines stays a take
    for i, ln in enumerate(out):
        ln["id"] = i
    return out


def alt_readings(run: Run, lines, a):
    """Extra transcripts of every line from Chinese-specific models.

    Whisper keeps the clock and the flow but loses vocabulary (笑话 for 校花,
    郑仇 for 正愁, 缩哈 for 梭哈 on pangzi); Paraformer-zh and SenseVoice get
    the words but garble function words and hear lyrics as speech. Each line's
    audio span is decoded on its own by every alt model, so the readings line
    up exactly and no model dominates. Stage 3 reconciles them with the plot
    context before translating.
    """
    # Own process: ctranslate2 (whisper) and torch (FunASR) ship different
    # cuDNN builds and the second one to load dies with "cudnnGetLibConfig".
    import subprocess
    run.write_json("lines_spans.json", [{"id": l["id"], "start": l["start"], "end": l["end"]} for l in lines])
    r = subprocess.run([sys.executable, __file__, "--alt", str(run.path("vocals16k.wav")),
                        str(run.path("lines_spans.json")), str(run.path("asr_alt.json")),
                        ",".join(a["alt_models"]), str(a["alt_pad_sec"])],
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    if r.returncode:
        raise RuntimeError("alt ASR pass failed:\n" + r.stderr[-2000:])
    alt = run.read_json("asr_alt.json")
    agree = 0
    for ln in lines:
        ln["readings"] = alt[str(ln["id"])]
        w = "".join(CJK.findall(ln["text"]))
        agree += any("".join(CJK.findall(x)) == w for x in ln["readings"])
    log(f"[s2] alt readings from {len(a['alt_models'])} models; "
        f"{agree}/{len(lines)} lines where one agrees with whisper exactly")
    return lines


def run(run: Run):
    a = run.cfg["asr"]
    inputs = [run.path("vocals.wav"), a]
    if stage_fresh(run, "s2", inputs, ["lines.json"]):
        log("[s2] fresh, skipping")
        return
    words = punctuate(transcribe(run))
    lines = cut_lines(words, a)
    if a.get("alt_models"):
        lines = alt_readings(run, lines, a)
    run.write_json("lines.json", lines)
    durs = sorted(l["end"] - l["start"] for l in lines)
    log(f"[s2] {len(words)} words -> {len(lines)} lines, median {durs[len(durs) // 2]:.2f}s, "
        f"p90 {durs[int(len(durs) * .9)]:.2f}s, max {durs[-1]:.2f}s, speech {sum(durs) / 60:.1f} min")
    stage_done(run, "s2", inputs)


def alt_per_line(wav16k, spans_json, out_json, model_ids, pad_sec):
    """Child process: every alt model decodes every line's audio span.

    A little audio on each side gives the decoder context for the edge words
    (碍眼 at a line end came back as 爱眼 with 0.1 s, right with more); the
    reconcile pass is told to drop the fragments of neighbours this adds.
    """
    import json
    import numpy as np
    from funasr import AutoModel
    from funasr.utils.postprocess_utils import rich_transcription_postprocess
    wav, _ = read_wav(wav16k, mono=True)
    wav = wav[:, 0]
    pad = int(float(pad_sec) * 16000)
    spans = json.load(open(spans_json, encoding="utf-8"))
    out = {str(s["id"]): [] for s in spans}
    for mid in model_ids.split(","):
        model = AutoModel(model=mid, device="cuda:0", disable_update=True, disable_pbar=True,
                          disable_log=True)
        sense = "SenseVoice" in mid
        for s in spans:
            a, b = int(s["start"] * 16000), int(s["end"] * 16000)
            clip = np.ascontiguousarray(wav[max(0, a - pad):b + pad])
            kw = {"language": "zh", "use_itn": False} if sense else {}
            res = model.generate(input=clip, fs=16000, **kw)
            text = res[0]["text"] if res else ""
            if sense:
                text = rich_transcription_postprocess(text)
            out[str(s["id"])].append("".join(c for c in text if CJK.match(c) or c.isdigit()))
        del model
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False)


if __name__ == "__main__":
    if sys.argv[1] == "--alt":
        alt_per_line(*sys.argv[2:7])
    else:
        run(Run(sys.argv[1], sys.argv[2]))
