"""
Merge the two Vietnamese OCR readings (Tesseract text layer + VietOCR) line by line.

Neither engine is reliable alone: Tesseract garbles syllables ("ngbiệp",
"phương-bai") and leaf markers ("[9a]" for "[2a]"), while VietOCR confuses tones
("tâu"→"tàu", "Trẫm"→"Trắm"), drops line-final punctuation and lower-cases names.
Rule used here, token by token where the readings disagree:
  * pick the syllables that are more frequent across the whole book (both
    readings pooled) - a systematic VietOCR tone slip loses to the common form;
  * capitalisation and surrounding punctuation follow Tesseract;
  * leaf markers are taken from VietOCR when it reads a well-formed one.
Lines where the two readings differ a lot are flagged for manual review.

Output: work/<book>/viet_merged.jsonl, one line per OCR line:
    {"page", "idx", "points", "text", "tes", "voc", "diff", "review"}
"""

import argparse
import difflib
import json
import math
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path

WORD = re.compile(r"[^\W\d_]+", re.UNICODE)
MARKER = re.compile(r"[\[\(\{]\s*(\d{1,3})\s*([ab])\s*[\]\)\}]")


def nfc(s):
    return unicodedata.normalize("NFC", s)


def norm_voc(s):
    # VietOCR spaces hyphens: "Cai - bộ" -> "Cai-bộ"
    s = re.sub(r"(?<=\w)\s*-\s*(?=\w)", "-", s)
    return nfc(s)


def norm_tes(s):
    # Tesseract often reads the hyphen of compounds as '.', e.g. "thâu.hoạch"
    s = re.sub(r"(?<=[^\W\d_])\.(?=[^\W\d_])", "-", s)
    s = re.sub(r"(?<=\w)\s+-(?=\w)|(?<=\w)-\s+(?=\w)", "-", s)
    return nfc(s)


def syllables(tok):
    return [w.lower() for w in WORD.findall(tok)]


def score(tok, freq):
    sy = syllables(tok)
    if not sy:
        return 0.0
    return sum(math.log1p(freq[s]) for s in sy) / len(sy)


def match_case(src, model):
    """Give `src` the capitalisation pattern of `model` (first letter / all caps)."""
    letters = [c for c in model if c.isalpha()]
    if letters and all(c.isupper() for c in letters) and len(letters) > 1:
        return src.upper()
    if letters and letters[0].isupper():
        for i, c in enumerate(src):
            if c.isalpha():
                return src[:i] + c.upper() + src[i + 1:]
    return src


def split_punct(tok):
    m = re.match(r"^(\W*)(.*?)(\W*)$", tok, re.UNICODE | re.S)
    return m.group(1), m.group(2), m.group(3)


class BookLM:
    """Syllable unigram + bigram counts pooled from both OCR readings of the book."""

    def __init__(self):
        self.uni, self.bi = Counter(), Counter()

    def add(self, text):
        sy = syllables(text)
        self.uni.update(sy)
        self.bi.update(zip(sy, sy[1:]))

    def __getitem__(self, s):          # lets BookLM stand in for a unigram Counter
        return self.uni[s]

    def ctx_score(self, core, left, right):
        sy = syllables(core)
        if not sy:
            return 0.0
        seq = ([left] if left else []) + sy + ([right] if right else [])
        bi = sum(math.log1p(self.bi[p]) for p in zip(seq, seq[1:]))
        uni = sum(math.log1p(self.uni[s]) for s in sy) / len(sy)
        return bi + 0.5 * uni


def choose(t_tok, v_tok, lm, left=None, right=None):
    """Pick Tesseract or VietOCR reading of one token using bigram context."""
    tp, tcore, ts = split_punct(t_tok)
    vp, vcore, vs = split_punct(v_tok)
    if not vcore:
        return t_tok
    if not tcore:
        return v_tok
    if lm.ctx_score(vcore, left, right) > lm.ctx_score(tcore, left, right) + 0.3:
        core = match_case(vcore, tcore)
    else:
        core = tcore
    return (tp or vp) + core + (ts or vs)


def last_syl(tok):
    s = syllables(tok)
    return s[-1] if s else None


def first_syl(tok):
    s = syllables(tok)
    return s[0] if s else None


# Book-specific fixes: the emperor's first person is always "Trẫm" when capitalised.
FIXES = [(re.compile(r"\bTr(?:ầm|ấm|ảm|ăm|âm|m|ẩm)\b"), "Trẫm")]


def merge_line(tes, voc, freq, strict=False):
    """strict=True: tokens read by only one engine are kept only when the book's
    bigrams support them in context (both readings are equally prone to invent
    words, e.g. two VietOCR crops of the same line)."""
    t_toks, v_toks = tes.split(), voc.split()

    def supported(tok, out_so_far, toks, idx):
        s = syllables(tok)
        if not s or not hasattr(freq, "bi"):
            return bool(s) or bool(tok.strip())
        left = last_syl(out_so_far[-1]) if out_so_far else None
        right = first_syl(toks[idx + 1]) if idx + 1 < len(toks) else None
        ctx = (freq.bi[(left, s[0])] if left else 0) + (freq.bi[(s[-1], right)] if right else 0)
        return ctx >= 3
    key = lambda toks: [" ".join(syllables(t)) for t in toks]
    sm = difflib.SequenceMatcher(a=key(t_toks), b=key(v_toks), autojunk=False)
    out = []

    def pick_pairs(a, b, i1):
        for k, (x, y) in enumerate(zip(a, b)):
            if x == y:
                out.append(x)
                continue
            left = last_syl(out[-1]) if out else None
            nxt = i1 + k + 1
            right = first_syl(t_toks[nxt]) if nxt < len(t_toks) else None
            out.append(choose(x, y, freq, left, right))

    for op, i1, i2, j1, j2 in sm.get_opcodes():
        a, b = t_toks[i1:i2], v_toks[j1:j2]
        if op == "equal" or (op == "replace" and len(a) == len(b)):
            pick_pairs(a, b, i1)
        elif op == "replace":
            sa = sum(score(t, freq) for t in a) / max(len(a), 1)
            sb = sum(score(t, freq) for t in b) / max(len(b), 1)
            out += b if sb > sa + 0.3 else a
        elif op == "delete":
            if not strict:
                out += a    # Tesseract has extra tokens: keep (VietOCR truncates)
            else:
                out += [t for k, t in enumerate(a) if supported(t, out, t_toks, i1 + k)]
        elif op == "insert":
            # VietOCR-only tokens: never at line end (it hallucinates trailing
            # words there); inside the line keep only real-looking words
            if j2 < len(v_toks):
                if strict:
                    out += [t for k, t in enumerate(b) if supported(t, out, v_toks, j1 + k)]
                else:
                    out += [t for t in b if score(t, freq) > 3]
    text = " ".join(out)
    for pat, rep in FIXES:
        text = pat.sub(rep, text)

    # leaf markers: trust VietOCR's well-formed reading
    vm = MARKER.findall(voc)
    tm = list(MARKER.finditer(text))
    if vm and len(vm) == len(tm):
        for (num, side), m in sorted(zip(vm, tm), key=lambda x: -x[1].start()):
            text = text[:m.start()] + f"[{num}{side}]" + text[m.end():]
    elif vm and not tm:
        # Tesseract lost the marker entirely: fall back to VietOCR line
        text = voc
    return text, sm.ratio()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--book", required=True)
    ap.add_argument("--src", default=None)
    args = ap.parse_args()
    src = Path(args.src or f"work/{args.book}/viet_pages")
    pages = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(src.glob("*.json"))]

    freq = BookLM()
    for d in pages:
        for l in d["lines"]:
            freq.add(norm_tes(l["tes"]))
            freq.add(norm_voc(l["voc"]))

    out_path = Path(f"work/{args.book}/viet_merged.jsonl")
    n_review = 0
    with open(out_path, "w", encoding="utf-8", newline="\n") as f:
        for d in pages:
            for i, l in enumerate(d["lines"]):
                tes, voc = norm_tes(l["tes"]), norm_voc(l["voc"])
                text, ratio = merge_line(tes, voc, freq)
                review = ratio < 0.6
                n_review += review
                f.write(json.dumps({"page": d["page"], "idx": i, "points": l["points"],
                                    "text": text, "tes": l["tes"], "voc": l["voc"],
                                    "diff": round(1 - ratio, 3), "review": review},
                                   ensure_ascii=False) + "\n")
    print(f"{len(pages)} pages merged → {out_path}  ({n_review} lines flagged for review)")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
