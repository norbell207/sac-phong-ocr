"""
Self-check of 'độ khớp âm' as defined in section 8 of the guide:
    matches / Hán chars, using QuocNgu_SinoNom_TongHop3, ignoring tone-mark
    placement (hòa = hoà); □ cells are not counted; every char of a row whose
    syllable count ≠ Hán count counts as a mismatch.
Usage: python -m steps.check_phien_am deliverable/R0601/04_dong_hang/R0601_parallel.tsv
"""
import csv
import re
import sys
import unicodedata
from collections import Counter, defaultdict

import pandas as pd

TONE = {"oà": "òa", "oá": "óa", "oả": "ỏa", "oã": "õa", "oạ": "ọa", "uỳ": "ùy", "uý": "úy",
        "uỷ": "ủy", "uỹ": "ũy", "uỵ": "ụy", "oè": "òe", "oé": "óe", "oẻ": "ỏe", "oẽ": "õe", "oẹ": "ọe"}


def norm(s):
    s = unicodedata.normalize("NFC", s.lower())
    for a, b in TONE.items():
        s = s.replace(a, b)
    return s


def match_rate(rows):
    """rows: dicts with 'han' and 'phien_am' → {'ok', 'total', 'rate', 'mismatch_rows', 'miss'}"""
    d = pd.read_csv("tools/SN-QN-alignment/dict/QuocNgu_SinoNom_TongHop3.csv", encoding="utf-8-sig")
    rd = defaultdict(set)
    for q, c in zip(d["QuocNgu"].astype(str), d["SinoNom"].astype(str)):
        rd[c.strip()].add(norm(q.strip()))
    tot = ok = bad_rows = 0
    miss = Counter()
    for r in rows:
        han = r["han"]
        syl = re.findall(r"[^\W\d_]+|□", r["phien_am"].replace("-", " "))
        if len(syl) != len(han):
            bad_rows += 1
            tot += sum(c != "□" for c in han)
            continue
        for c, s in zip(han, syl):
            if c == "□" or s == "□":
                continue
            tot += 1
            if norm(s) in rd.get(c, ()):
                ok += 1
            else:
                miss[(c, s)] += 1
    return {"ok": ok, "total": tot, "rate": ok / max(tot, 1), "mismatch_rows": bad_rows, "miss": miss}


def main(path):
    m = match_rate(csv.DictReader(open(path, encoding="utf-8"), delimiter="	"))
    print(f"độ khớp âm: {m['ok']}/{m['total']} = {m['rate']:.2%}; rows with count mismatch: {m['mismatch_rows']}")
    print("most frequent mismatches:", m["miss"].most_common(15))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main(sys.argv[1])
