"""
R0601 (Hán + phiên âm + dịch nghĩa) alignment, following "Hướng dẫn dóng hàng - dịch âm":

1. Phiên âm is split into sentences at . ! ? ; (the date line is its own sentence).
2. Doc-level char alignment Hán-OCR ↔ phiên âm syllables (Levenshtein; a char
   matches a syllable when it is in QuocNgu_SinoNom_TongHop3[syllable] (S2); a
   similar-looking char (SinoNom_Similar_Dic, S1) with S1∩S2 ≠ ∅ costs a little).
   This cuts the OCR stream into per-sentence Hán strings with exactly one char
   per syllable; syllables with no OCR char get "□" for now.
3. Phrase memory: every syllable trigram / bigram / unigram that was matched by
   the dictionary somewhere in the book votes for its Hán chars. For each
   sentence a Fallback string (same length) is built from that memory: it fills
   chars OCR missed (seals, faded columns) in these highly formulaic texts.
4. Rows (ID, HanNom, DichAm, Fallback) are written for the course tool
   tools/SN-QN-alignment/align_texts.py, which does the final S1∩S2 correction
   and writes .tsv / .xlsx / _color.xlsx / statistic.json.
5. Phiên âm sentences ↔ dịch nghĩa sentences are aligned (both Quốc ngữ; shared
   names, numbers, reign titles) with a 1-1 / 1-2 / 2-1 DP.

Outputs in work/R0601/: tool_input.csv, pa_dn.json
"""

import ast
import csv
import json
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

BOOK = "R0601"   # overridden by --book (same pipeline for R1002)
HAN = re.compile(r"[㐀-䶿一-鿿豈-﫿\U00020000-\U0003134f]")
SYL = re.compile(r"[^\W\d_]+", re.UNICODE)
TONE_FIX = {"oà": "òa", "oá": "óa", "oả": "ỏa", "oã": "õa", "oạ": "ọa",
            "uỳ": "ùy", "uý": "úy", "uỷ": "ủy", "uỹ": "ũy", "uỵ": "ụy"}
GAP = "□"


def norm(s):
    s = unicodedata.normalize("NFC", s.lower())
    for a, b in TONE_FIX.items():
        s = s.replace(a, b)
    return s


def load_dicts():
    tong = pd.read_csv("tools/SN-QN-alignment/dict/QuocNgu_SinoNom_TongHop3.csv", encoding="utf-8-sig")
    s2 = defaultdict(set)
    for q, c in zip(tong["QuocNgu"].astype(str), tong["SinoNom"].astype(str)):
        s2[norm(q.strip())].add(c.strip())
        s2[q.strip().lower()].add(c.strip())
    sim = pd.read_csv("tools/SN-QN-alignment/dict/SinoNom_Similar_Dic_v2.csv", encoding="utf-8-sig")
    s1 = {}
    for a, lst in zip(sim["Input Character"].astype(str), sim["Top 20 Similar Characters"].astype(str)):
        try:
            s1[a.strip()] = set(ast.literal_eval(lst)) | {a.strip()}
        except Exception:
            pass
    return s2, s1


def split_sents(text):
    text = re.sub(r"\s+", " ", text).strip()
    parts = re.split(r"(?<=[.!?;])\s+(?=\S)", text)
    return [p.strip() for p in parts if SYL.search(p)]


def syllables(sent):
    """phiên âm tokens that each stand for one Hán char (hyphens split names)"""
    return [t for t in SYL.findall(sent.replace("-", " "))]


def align_chars(han, syls, s2, s1):
    """Levenshtein Hán chars ↔ syllables. Returns list (per syllable) of char or None."""
    m, n = len(han), len(syls)
    INF = 10 ** 9
    D = [[0] * (n + 1) for _ in range(m + 1)]
    B = [[""] * (n + 1) for _ in range(m + 1)]
    for i in range(1, m + 1):
        D[i][0], B[i][0] = i, "U"
    for j in range(1, n + 1):
        D[0][j], B[0][j] = j, "L"
    cand = [s2.get(norm(s), set()) for s in syls]
    for i in range(1, m + 1):
        c = han[i - 1]
        sim = s1.get(c, {c})
        for j in range(1, n + 1):
            if c in cand[j - 1]:
                sub = 0.0
            elif sim & cand[j - 1]:
                sub = 0.4
            else:
                sub = 1.0
            best = (D[i - 1][j - 1] + sub, "D")
            if D[i - 1][j] + 1 < best[0]:
                best = (D[i - 1][j] + 1, "U")
            if D[i][j - 1] + 1 < best[0]:
                best = (D[i][j - 1] + 1, "L")
            D[i][j], B[i][j] = best
    out = [None] * n
    i, j = m, n
    while i > 0 or j > 0:
        b = B[i][j] if i >= 0 and j >= 0 else ""
        if i > 0 and j > 0 and b == "D":
            out[j - 1] = han[i - 1]
            i, j = i - 1, j - 1
        elif i > 0 and (b == "U" or j == 0):
            i -= 1
        else:
            j -= 1
    return out


def main():
    s2, s1 = load_dicts()
    docs = json.loads(Path(f"work/{BOOK}/docs.json").read_text(encoding="utf-8"))
    ocr_dir = Path(f"work/{BOOK}/han_ocr")

    # ---- pass 1: per-doc char alignment
    rows = []           # per sentence
    for d in docs:
        j = ocr_dir / f"{d['doc_id']}_1.json"
        if not j.exists() or not d["phien_am"]:
            continue
        boxes = json.loads(j.read_text(encoding="utf-8"))["boxes"]
        han = "".join(HAN.findall("".join(b["transcription"] for b in boxes)))
        sents = split_sents(d["phien_am"])
        all_syl, owner = [], []
        for si, s in enumerate(sents):
            sy = syllables(s)
            all_syl += sy
            owner += [si] * len(sy)
        chars = align_chars(han, all_syl, s2, s1)
        for si, s in enumerate(sents):
            idx = [k for k, o in enumerate(owner) if o == si]
            rows.append({"doc_id": d["doc_id"], "sent_no": si + 1, "phien_am": s,
                         "syl": [all_syl[k] for k in idx],
                         "ocr": [chars[k] for k in idx]})

    # ---- pass 2: phrase memory from dictionary-confirmed chars
    mem = {1: defaultdict(Counter), 2: defaultdict(Counter), 3: defaultdict(Counter)}
    for r in rows:
        sy = [norm(x) for x in r["syl"]]
        ok = [c is not None and c in s2.get(s, ()) for c, s in zip(r["ocr"], sy)]
        for k in (1, 2, 3):
            for a in range(len(sy) - k + 1):
                if all(ok[a:a + k]):
                    mem[k][tuple(sy[a:a + k])][tuple(r["ocr"][a:a + k])] += 1

    def guess(sy, pos):
        """best char for syllable at pos using the longest context in memory"""
        votes = Counter()
        for k, w in ((3, 9), (2, 3), (1, 1)):
            for a in range(pos - k + 1, pos + 1):
                if a < 0 or a + k > len(sy):
                    continue
                for chars, c in mem[k].get(tuple(sy[a:a + k]), {}).items():
                    votes[chars[pos - a]] += w * c
        return votes.most_common(1)[0][0] if votes else None

    # ---- phiên âm OCR repair: a syllable that differs from a reading of the Hán
    # char only by diacritics ("tinh" for 省 tỉnh, "đăng" for 等 đẳng) is corrected
    readings = defaultdict(set)
    for q, cs in s2.items():
        for c in cs:
            readings[c].add(q)

    def bare(s):
        s = unicodedata.normalize("NFD", s.replace("đ", "d").replace("Đ", "D"))
        return "".join(ch for ch in s if unicodedata.category(ch) != "Mn").lower()

    # how often each syllable was confirmed by its own OCR char via the dictionary
    confirmed = Counter(norm(s) for r in rows for c, s in zip(r["ocr"], r["syl"])
                        if c is not None and c in s2.get(norm(s), ()))

    for r in rows:
        r["fixes"] = []
        sy = [norm(x) for x in r["syl"]]
        for p, s in enumerate(sy):
            ok_c = [c for c in (r["ocr"][p], guess(sy, p)) if c and c in s2.get(s, ())]
            if ok_c:
                continue
            cands = [c for c in (r["ocr"][p], guess(sy, p)) if c]
            cands += sorted(s1.get(r["ocr"][p], ())) if r["ocr"][p] else []
            for c in cands:
                alt = [q for q in readings.get(c, ()) if bare(q) == bare(s) and q != s]
                alt = sorted(alt, key=lambda q: -confirmed[q])
                # only when the new reading is better attested than the printed one
                if alt and confirmed[alt[0]] > confirmed[s]:
                    new = alt[0]
                    old = r["syl"][p]
                    r["syl"][p] = new[0].upper() + new[1:] if old[:1].isupper() else new
                    r["fixes"].append((old, r["syl"][p], c))
                    break

    for r in rows:
        sy = [norm(x) for x in r["syl"]]
        r["fallback"] = [guess(sy, p) or GAP for p in range(len(sy))]
        r["han_in"] = [c if c is not None else (r["fallback"][p] if r["fallback"][p] != GAP else GAP)
                       for p, c in enumerate(r["ocr"])]

    # ---- tool input
    out = Path(f"work/{BOOK}/tool_input.csv")
    with open(out, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["ID", "HanNom", "DichAm", "Fallback"])
        for r in rows:
            w.writerow([f"{r['doc_id']}.{r['sent_no']}", "".join(r["han_in"]),
                        " ".join(x.lower() for x in r["syl"]), "".join(r["fallback"])])
    Path(f"work/{BOOK}/pa_rows.json").write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
    n_syl = sum(len(r["syl"]) for r in rows)
    n_ocr_ok = sum(c is not None and c in s2.get(norm(s), ()) for r in rows for c, s in zip(r["ocr"], r["syl"]))
    print(f"{len(rows)} phiên âm sentences from {len({r['doc_id'] for r in rows})} docs; "
          f"OCR chars matching dictionary before correction: {n_ocr_ok}/{n_syl} "
          f"({n_ocr_ok / max(n_syl, 1):.1%}) → {out}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    if "--book" in sys.argv:
        BOOK = sys.argv[sys.argv.index("--book") + 1]
    main()
