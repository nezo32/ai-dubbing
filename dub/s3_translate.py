# -*- coding: utf-8 -*-
"""Stage 3: lines.json -> translated.json via DeepSeek, in three passes.

1. Reconcile: every line carries several ASR readings (whisper plus the
   Chinese-specific models from stage 2). None of them is trusted on its own;
   the model sees them side by side, whisper last, with the surrounding lines,
   and writes the one Chinese text that makes sense. Where two readings agree
   the third cannot smuggle a hallucination in.
2. Glossary: character names fixed once for the whole programme.
3. Translate: chunks of N reconciled lines with the previous pairs as
   context. Each returned line echoes its source so a model that merges or
   renumbers lines is caught rather than trusted. No length budget.

Responses are cached by prompt hash, so a re-run is free.
"""
import hashlib
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request

from rapidfuzz import fuzz

from common import Run, load_secrets, log, stage_done, stage_fresh

SEP = "|||"
CJK = re.compile(r"[一-鿿]")
CYR = re.compile(r"[а-яА-ЯёЁ]")

RECON_SYS = (
    "Ты редактор китайских субтитров. {genre}\n"
    "ИЗВЕСТНЫЕ ИМЕНА И ТЕРМИНЫ этого произведения (распознаватели часто пишут их похожими "
    "знаками — восстанавливай каноническое написание):\n{glossary}\n\n"
    "Одна и та же речь распознана несколькими системами; каждая ошибается по-своему. Ошибки "
    "распознавания — это почти всегда ОМОФОНЫ: записано слово, которое звучит так же или похоже "
    "на сказанное. Твоя задача — для каждой реплики восстановить то, что на самом деле было сказано.\n"
    "ПРАВИЛА.\n"
    "1. Если чтения совпадают по смыслу — возьми самое чистое.\n"
    "2. Если расходятся — выбери то, что складывается в осмысленную фразу в контексте сюжета: "
    "имена, игровые термины (система, очки опыта, атрибуты), идиомы и сленг.\n"
    "3. Если фраза во ВСЕХ чтениях буквально бессмысленна (внезапное имя знаменитости, странное "
    "сочетание) — произнеси её про себя и подбери распространённую идиому, чэнъюй, интернет-сленг "
    "или игровой термин с тем же или близким звучанием, который подходит по смыслу. Это и есть "
    "сказанное.\n"
    "4. Можно комбинировать части разных чтений и заменять омофоны, но НЕ добавляй содержания, "
    "которого не было.\n"
    "5. Чтения могут начинаться хвостом предыдущей реплики или кончаться началом следующей "
    "(аудио нарезано с запасом): такие куски убери, они уже есть в соседних строках. Убери также "
    "повторы одного слога и строки песен.\n"
    "6. Расставь знаки препинания.\n"
    "7. Сигнал Системы «叮» (рассказчик произносит его перед сообщениями Системы: 叮！宿主…, "
    "叮！收到经验值…) распознаватели пишут как 兵/丁/冰/兵宿主 — восстанавливай его как «叮！».\n"
    "8. Рассказчик озвучивает всех персонажей подряд без пауз, поэтому в одной реплике могут "
    "оказаться слова ДВУХ разных говорящих (мысль героя, а потом чужая фраза). В таком месте "
    "поставь между частями знак ｜ — реплика будет разрезана и озвучена как две.\n\n"
    "ФОРМАТ. Вход: НОМЕР|||чтение A|||чтение B|||чтение C (чтений может быть больше или меньше)\n"
    "Выход: ровно столько же строк, в том же порядке: НОМЕР|||восстановленный текст\n"
    "Пример:\n"
    "7|||莫不是因为校花苏青瑶在上体育课|||莫不是因为校花苏青窑在上体育课|||莫不是因为笑话苏青瑶在上体育课\n"
    "8|||全给我梭哈体质|||全够梭哈体质|||全给我缩哈体质\n"
    "->\n7|||莫不是因为校花苏青瑶在上体育课？\n8|||全给我梭哈体质！\n"
    "Со сменой говорящего: 9|||我要当地表最强壮的胖子我就算去喜欢一头猪也不可能多看他一眼 -> "
    "9|||我要当地表最强壮的胖子！｜我就算去喜欢一头猪，也不可能多看他一眼。\n"
)

SYS = (
    "Ты — профессиональный переводчик и укладчик дубляжа с китайского на русский. "
    "Переводишь закадровый текст для русской озвучки.\n"
    "{genre}\n\n"
    "ТРЕБОВАНИЯ.\n"
    "1. Живая разговорная русская речь, как говорят актёры дубляжа: естественный порядок слов, "
    "никаких канцеляризмов и буквализмов. Идиомы и сленг передавай русскими эквивалентами.\n"
    "2. Переводи ПОЛНОСТЬЮ и точно по смыслу. Ничего не выбрасывай и не добавляй.\n"
    "3. Имена персонажей — строго по глоссарию ниже. Другие китайские имена транслитерируй по системе Палладия.\n"
    "4. Каждая реплика переводится отдельно, в своём ряду. Не объединяй и не пропускай строки.\n"
    "5. Всё, что может быть прочитано вслух, пиши словами: числа, проценты, даты, единицы — "
    "прописью (\"триста цзиней\", \"десять лет\"). Никаких цифр и латиницы в переводе.\n"
    "6. Заканчивай каждую реплику знаком препинания.\n"
    "7. Сигнал Системы «叮！» переводи всегда как «Дзынь!» — рассказчик озвучивает его голосом, "
    "так принято в этом жанре.\n\n"
    "ГЛОССАРИЙ:\n{glossary}\n"
)

PROTOCOL = (
    "ФОРМАТ. Каждая строка на входе: НОМЕР|||китайский текст\n"
    "Верни столько же строк, в том же порядке: НОМЕР|||китайский текст|||русский перевод\n"
    "Китайский текст копируй БЕЗ ИЗМЕНЕНИЙ — по нему проверяется нумерация.\n"
    "Пример:\n7|||你给我滚出去\n8|||我不同意离婚\n->\n"
    "7|||你给我滚出去|||Пошёл вон отсюда!\n8|||我不同意离婚|||Я не согласен на развод.\n"
)

GLOSSARY_PROMPT = (
    "Ниже — текст китайского видео, распознанный речью (в скобках после строки — варианты других "
    "распознавателей; одно и то же слово может быть записано по-разному).\n"
    "Выпиши:\n"
    "1. names — ПЕРСОНАЖЕЙ (имена, прозвища, устойчивые обращения). Только тех, кто встречается в "
    "НЕСКОЛЬКИХ строках и подтверждён хотя бы двумя чтениями; одиночное «имя», которое другие "
    "распознаватели слышат как обычные слова (например 郑仇 рядом с 正愁), — ошибка распознавания, "
    "не персонаж: {\"zh\", \"ru\" (по системе Палладия или устоявшийся перевод прозвища), "
    "\"gender\": \"m|f\", \"role\": одна строка}.\n"
    "2. terms — ТЕРМИНЫ и ЖАРГОН этого произведения: названия системы/навыков/очков/атрибутов, "
    "игровой и интернет-сленг, прозвища предметов, устойчивые словечки рассказчика, и всё, что "
    "распознаватели пишут по-разному: {\"zh\": каноническое написание, \"variants\": [как ещё "
    "встречается], \"ru\": перевод для дубляжа, \"note\": что это значит}.\n"
    "Ответь ТОЛЬКО JSON-объектом {\"names\": [...], \"terms\": [...]}.\n\nТЕКСТ:\n"
)


class DeepSeek:
    def __init__(self, cfg):
        load_secrets()
        self.key = os.environ["DEEPSEEK_API_KEY"]
        self.model = cfg["model"]
        self.base = cfg["base_url"].rstrip("/")
        self.retries = cfg["retries"]
        self.effort = cfg.get("reasoning_effort", "low")

    def chat(self, system, user, max_tokens=4096, think=False):
        # DeepSeek spends max_tokens on reasoning_content FIRST; with the
        # default effort "high" a 12-line chunk can exhaust 8k tokens and
        # return an empty answer. "low" keeps the thinking short enough to fit.
        body = {"model": self.model, "temperature": 0, "max_tokens": max_tokens,
                "messages": [{"role": "system", "content": system},
                             {"role": "user", "content": user}],
                "thinking": {"type": "enabled" if think else "disabled"},
                **({"reasoning_effort": self.effort} if think else {})}
        req = urllib.request.Request(
            f"{self.base}/chat/completions", data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {self.key}"},
            method="POST")
        for attempt in range(self.retries):
            try:
                with urllib.request.urlopen(req, timeout=600) as r:
                    j = json.loads(r.read().decode("utf-8"))
                text = (j["choices"][0]["message"].get("content") or "").strip()
                if text:
                    return text
                if think:
                    # reasoning ate the whole budget and the answer never came:
                    # ask again plainly rather than burn retries on the same thing
                    log("[s3] thinking returned no answer; repeating without it")
                    return self.chat(system, user, max_tokens=max_tokens, think=False)
                raise RuntimeError("empty reply")
            except (urllib.error.URLError, TimeoutError, RuntimeError, OSError) as e:
                wait = 2 ** attempt * 2
                log(f"[s3] API error ({e}); retry in {wait}s")
                time.sleep(wait)
        raise RuntimeError("DeepSeek: gave up after retries")


class Cache:
    def __init__(self, path):
        self.path = path
        self.d = json.load(open(path, encoding="utf-8")) if path.exists() else {}

    def ask(self, llm, system, user, **kw):
        key = hashlib.sha1((system + "\n" + user + str(kw.get("think", False))).encode("utf-8")).hexdigest()
        if key not in self.d:
            self.d[key] = llm.chat(system, user, **kw)
            json.dump(self.d, open(self.path, "w", encoding="utf-8"), ensure_ascii=False, indent=0)
        return self.d[key]


def hanzi(s):
    return "".join(CJK.findall(s))


def rows(reply):
    """(id, [fields...]) for every protocol row in a reply."""
    for row in reply.splitlines():
        parts = row.split(SEP)
        head = parts[0].strip().lstrip("[(#").rstrip("])")
        if len(parts) >= 2 and head.isdigit():
            yield int(head), [p.strip() for p in parts[1:]]


# ----------------------------------------------------------------- reconcile
def readings_of(line):
    """Alt readings first, whisper last, duplicates dropped."""
    out = []
    for r in line.get("readings", []) + [hanzi(line["text"])]:
        if r and r not in out:
            out.append(r)
    return out


def reconcile(llm, cache, lines, t, genre, gtext):
    system = RECON_SYS.replace("{genre}", genre).replace("{glossary}", gtext)
    n = t["chunk_lines"]
    fixed = {}
    for c0 in range(0, len(lines), n):
        chunk = lines[c0:c0 + n]
        ctx = [fixed[l["id"]] for l in lines[max(0, c0 - t["context_lines"]):c0] if l["id"] in fixed]
        user = ("Предыдущие реплики (уже восстановлены, для контекста):\n" + "\n".join(ctx) + "\n\n"
                if ctx else "") + "Восстанови:\n" + "\n".join(
            f"{l['id']}{SEP}{SEP.join(readings_of(l))}" for l in chunk)
        got = {}
        by_id = {l["id"]: l for l in chunk}
        for i, fields in rows(cache.ask(llm, system, user, max_tokens=16384, think=t["reconcile_thinking"])):
            zh = fields[-1]
            # must stay close to at least one reading: no free rewriting
            if i in by_id and CJK.search(zh) and \
                    max(fuzz.ratio(hanzi(zh), r) for r in readings_of(by_id[i])) >= 60:
                got[i] = zh
        for l in chunk:
            fixed[l["id"]] = got.get(l["id"]) or l["text"]
        log(f"[s3] reconciled {min(c0 + n, len(lines))}/{len(lines)}")
    trimmed = trim_overlaps(lines, fixed)
    changed = sum(1 for l in lines if hanzi(fixed[l["id"]]) != hanzi(l["text"]))
    log(f"[s3] reconcile: {changed}/{len(lines)} lines differ from whisper, "
        f"{trimmed} neighbour overlaps trimmed")
    return fixed


def split_speakers(lines, fixed):
    """Cut a line at the ｜ the reconcile pass placed where the speaker changes.

    Timing is shared by character count; ids are renumbered. A take per
    speaker means a pause and a fresh intonation where the source has none.
    """
    out = []
    for l in lines:
        parts = [p.strip() for p in fixed[l["id"]].split("｜") if hanzi(p)]
        if len(parts) <= 1:
            out.append({**l, "zh": fixed[l["id"]].replace("｜", "")})
            continue
        total = sum(len(hanzi(p)) for p in parts)
        t, span = l["start"], l["end"] - l["start"]
        for p in parts:
            d = span * len(hanzi(p)) / total
            out.append({**l, "start": round(t, 3), "end": round(t + d, 3), "text": p, "zh": p,
                        "readings": []})
            t += d
    for i, l in enumerate(out):
        l["id"] = i
    return out, len(out) - len(lines)


def trim_overlaps(lines, fixed, min_chars=2):
    """Drop a line's head that repeats the previous line's tail (and vice versa).

    The alt models decode each line with a little of its neighbours' audio, so
    a reading can carry the previous line's last words; the LLM is told to
    drop them but does not always. Characters only, punctuation re-attached.
    """
    n = 0
    for a, b in zip(lines, lines[1:]):
        ha, hb = hanzi(fixed[a["id"]]), hanzi(fixed[b["id"]])
        for k in range(min(len(ha), len(hb), 12), min_chars - 1, -1):
            if ha.endswith(hb[:k]):
                # strip the first k characters (and any marks before them) from b
                text, left = fixed[b["id"]], k
                i = 0
                while i < len(text) and left:
                    if CJK.match(text[i]):
                        left -= 1
                    i += 1
                while i < len(text) and not CJK.match(text[i]):
                    i += 1
                fixed[b["id"]] = text[i:] or fixed[b["id"]]
                n += 1
                break
    return n


# ----------------------------------------------------------------- translate
def parse(reply, chunk):
    norms = {l["id"]: hanzi(l["zh"]) for l in chunk}
    got = {}
    for _, fields in rows(reply):
        if len(fields) < 2:
            continue
        echo, ru = hanzi(fields[0]), SEP.join(fields[1:]).strip().strip('"')
        if not CYR.search(ru):
            continue
        best = max(norms, key=lambda i: fuzz.ratio(echo, norms[i]))
        if fuzz.ratio(echo, norms[best]) >= 75 and best not in got:
            got[best] = ru
    return got


def build_glossary(llm, cache, lines, max_chars=30000):
    """Names and jargon from the whole programme, from every ASR reading.

    Built before the reconcile pass so it can tell that pass what 统子 is.
    30k hanzi is ~30k tokens, comfortably inside the model's window with the
    reply; a two-hour film is ~45k, so it is asked in parts and the lists are
    merged on the Chinese key (first answer wins).
    """
    sysm = "Ты редактор русской локализации китайских веб-дорам и манхвы."
    texts, cur = [], []
    for l in lines:
        alts = [r for r in l.get("readings", []) if r != hanzi(l["text"])]
        cur.append(l["text"] + (f" ({' / '.join(alts)})" if alts else ""))
        if sum(len(x) for x in cur) > max_chars:
            texts.append("\n".join(cur))
            cur = []
    if cur:
        texts.append("\n".join(cur))
    names, terms = {}, {}
    for text in texts:
        reply = cache.ask(llm, sysm, GLOSSARY_PROMPT + text, max_tokens=6144)
        m = re.search(r"\{.*\}", reply, re.S)
        try:
            j = json.loads(m.group(0)) if m else {}
            for g in j.get("names", []):
                if g.get("zh"):
                    names.setdefault(g["zh"], g)
            for g in j.get("terms", []):
                if g.get("zh"):
                    terms.setdefault(g["zh"], g)
        except json.JSONDecodeError:
            log("[s3] a glossary reply was not JSON; skipping that part")
    return {"names": list(names.values()), "terms": list(terms.values())}


def glossary_text(g):
    names = "\n".join(f"{x['zh']} — {x['ru']} ({x.get('gender', '?')}; {x.get('role', '')})"
                      for x in g["names"])
    terms = "\n".join(f"{x['zh']}" + (f" (также: {', '.join(x['variants'])})" if x.get("variants") else "")
                      + f" — {x['ru']}: {x.get('note', '')}" for x in g["terms"])
    return (f"Персонажи:\n{names or '(нет)'}\nТермины:\n{terms or '(нет)'}")


def run(run: Run):
    t = run.cfg["translate"]
    inputs = [run.path("lines.json"), t, RECON_SYS, SYS, PROTOCOL]
    if stage_fresh(run, "s3", inputs, ["translated.json"]):
        log("[s3] fresh, skipping")
        return
    lines = run.read_json("lines.json")
    llm = DeepSeek(t)
    cache = Cache(run.path("llm_cache.json"))
    genre = t.get("genre_brief", "")

    gl_path = run.path("glossary.json")
    glossary = run.read_json("glossary.json") if gl_path.exists() else build_glossary(llm, cache, lines)
    if "names" not in glossary:  # a hand-edited old-format list of names
        glossary = {"names": glossary, "terms": []}
    run.write_json("glossary.json", glossary)
    log(f"[s3] glossary: {len(glossary['names'])} names, {len(glossary['terms'])} terms")
    gtext = glossary_text(glossary)

    fixed = reconcile(llm, cache, lines, t, genre, gtext) if any(l.get("readings") for l in lines) \
        else {l["id"]: l["text"] for l in lines}
    lines, extra = split_speakers(lines, fixed)
    if extra:
        log(f"[s3] {extra} lines added at speaker changes -> {len(lines)} lines")

    system = SYS.replace("{genre}", genre).replace("{glossary}", gtext) + "\n" + PROTOCOL

    out = {}
    n = t["chunk_lines"]
    for c0 in range(0, len(lines), n):
        chunk = lines[c0:c0 + n]
        ctx = [(l["zh"], out[l["id"]]) for l in lines[max(0, c0 - t["context_lines"]):c0]
               if l["id"] in out]
        user = ("Предыдущие реплики (уже переведены, для контекста):\n"
                + "\n".join(f"{z} -> {r}" for z, r in ctx) + "\n\nПереведи:\n" if ctx else "")
        user += "\n".join(f"{l['id']}{SEP}{l['zh']}" for l in chunk)
        got = parse(cache.ask(llm, system, user), chunk)
        for l in chunk:
            if l["id"] not in got:
                g1 = parse(cache.ask(llm, system, f"{l['id']}{SEP}{l['zh']}"), [l])
                if l["id"] not in g1:
                    raise RuntimeError(f"[s3] line {l['id']} could not be translated: {l['zh']}")
                got[l["id"]] = g1[l["id"]]
        out.update(got)
        log(f"[s3] translated {min(c0 + n, len(lines))}/{len(lines)}")

    result = []
    for l in lines:
        ru = out[l["id"]].strip()
        if ru[-1] not in ".!?…":
            ru += "."
        result.append({**l, "ru": ru})
    run.write_json("translated.json", result)
    stage_done(run, "s3", inputs)
    log("[s3] done")


if __name__ == "__main__":
    run(Run(sys.argv[1], sys.argv[2]))
