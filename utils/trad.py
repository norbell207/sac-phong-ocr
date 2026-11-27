"""
Simplified → traditional repair for OCR output, from Unicode Unihan_Variants.txt.

The guide requires the original (traditional / variant) characters; OCR models
sometimes emit simplified forms (贰 for 貳). Only characters that are purely
simplified (have kTraditionalVariant, no kSimplifiedVariant) with a single
traditional counterpart are mapped, so genuine traditional characters are never
touched.
"""

import functools
from pathlib import Path

UNIHAN = Path(__file__).resolve().parent.parent / "work/dict/unihan_dl/Unihan_Variants.txt"


@functools.lru_cache(maxsize=1)
def simp_to_trad():
    trad, has_simp = {}, set()
    for line in UNIHAN.read_text(encoding="utf-8").splitlines():
        if line.startswith("#") or not line.strip():
            continue
        cp, field, val = line.split("\t")
        ch = chr(int(cp[2:], 16))
        vals = [chr(int(v.split("<")[0][2:], 16)) for v in val.split()]
        if field == "kTraditionalVariant":
            trad[ch] = vals
        elif field == "kSimplifiedVariant":
            has_simp.add(ch)
    return {c: v[0] for c, v in trad.items() if c not in has_simp and len(v) == 1 and v[0] != c}


# Simplified forms that Unihan lists with several traditional counterparts (or with
# themselves as one), so simp_to_trad() skips them. Checked by hand on the books'
# OCR output; characters that are also legitimate in traditional texts (于, 后, 准,
# 叶, 余, 并, 着, 范, 蒙…) are deliberately not listed.
EXTRA = dict(zip(
    "黄别脚坝踊祷况献种须寿届减义携愿荣为粮应静誉宝乐丰两启际极无涛昼欢据广众风单称环",
    "黃別腳壩踴禱況獻種須壽屆減義攜願榮為糧應靜譽寶樂豐兩啟際極無濤晝歡據廣眾風單稱環"))


def to_trad(text, allowed=None):
    """Map simplified chars to traditional. `allowed(i, trad_char)` may veto a
    replacement (e.g. require the traditional char to fit the phiên âm syllable)."""
    m = {**simp_to_trad(), **EXTRA}
    out = []
    for i, c in enumerate(text):
        t = m.get(c)
        out.append(t if t and (allowed is None or allowed(i, t)) else c)
    return "".join(out)
