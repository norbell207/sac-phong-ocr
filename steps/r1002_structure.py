"""
Split R1002 (Sắc phong trên địa bàn tỉnh Hưng Yên, tập II) into documents from
the page OCR (steps.ocr_mixed_pages).

Page layout: colour photo(s) of decrees on the left, printed text on the right:
    SẮC PHONG LƯU TẠI ĐÌNH …            ← location heading (upper case)
    Phiên âm: …  (ends with the date line "… niên … nguyệt … nhật")
    Dịch nghĩa: … (ends with "Ngày … (19xx).")
    *Nay là thôn …                      ← footnote → dropped
Each Phiên âm block is paired with the photo whose vertical span overlaps it
most on the same page (or the previous page when the text runs over).

Output: work/R1002/docs.json in the same schema as R0601
"""

import json
import re
import sys
import unicodedata
from pathlib import Path

BOOK = "R1002"
PA_RE = re.compile(r"^\s*Phi[êeế]n\s*[âầảăaấẩ]m\s*[:;]?\s*", re.I)
DN_RE = re.compile(r"^\s*D[iị]ch\s*ngh[ĩi]a\s*[:;]?\s*", re.I)
HEAD_RE = re.compile(r"S[ẮÁẮA]C\s*PH[OÔ]NG\s*L[ƯU]U", re.I)
FOOTER_RE = re.compile(r"(Sắc phong tr|địa b[àả]n t[ỉi]nh|tập\s*\d+\)|^\d{1,3}$)", re.I)
NOTE_RE = re.compile(r"^\s*([\*\?✱]|[^\w\s]{0,4}\s*Nay\s+(là|thuộc)\s+(thôn|xã|làng|phường|xóm|thị|khu|tổ)\b)")
# footnote that VietOCR glued onto the last dịch nghĩa line ("… (1889). -Nay là thôn …")
NOTE_TAIL = re.compile(r"\s*[^\w\s]{0,4}\s*Nay\s+(là|thuộc)\s+(thôn|xã|làng|phường|xóm|thị|khu|tổ)\b.*$")


def fix_punct(s):
    """frequent VietOCR punctuation misreads"""
    s = re.sub(r"\b(Khâm tai|K[íi]nh(?: c[ẩầâ]n)? thay)(?:\s*[\]\[|]|l|I|1)?(?=\s|$)", r"\1!", s)   # "Khâm tai]" / "thayl"
    s = re.sub(r"!+", "!", s)
    s = re.sub(r"\bKinh (c[ẩầâ]n )?thay!", lambda m: "Kính " + (m.group(1) or "") + "thay!", s)
    s = re.sub(r"\((?:[^\W\d]\s*)(\d{4})\)", r"(\1)", s)   # "(s 1850)" → "(1850)"
    s = re.sub(r"(?<=\w)\s*[?%](?=\s+[a-zđà-ỹ])", ",", s)           # "Hưng Yên? từ" → ","
    return s


def nfc(s):
    return unicodedata.normalize("NFC", s)


def join(lines):
    out = ""
    for l in lines:
        out = out + l if out.endswith("-") else (out + " " + l if out else l)
    return re.sub(r"\s{2,}", " ", out).strip()


def main():
    pages = [json.loads(p.read_text(encoding="utf-8"))
             for p in sorted(Path(f"work/{BOOK}/pages").glob(f"{BOOK}.*.json"))]
    # merge the two VietOCR readings of every line with the book's bigram LM
    from steps.merge_viet import BookLM, merge_line, norm_voc
    lm = BookLM()
    for pg in pages:
        for l in pg["vn_lines"]:
            lm.add(norm_voc(l["text"]))
            lm.add(norm_voc(l.get("text_b", l["text"])))
    for pg in pages:
        for l in pg["vn_lines"]:
            l["text_a"] = l["text"]
            l["text"], _ = merge_line(norm_voc(l["text"]), norm_voc(l.get("text_b", l["text"])), lm, strict=True)
    docs, cur, state, section = [], None, None, ""

    def close():
        nonlocal cur
        if cur and cur["pa_lines"]:
            cur["phien_am"] = fix_punct(join(cur.pop("pa_lines")))
            cur["dich_nghia"] = fix_punct(NOTE_TAIL.sub("", join(cur.pop("dn_lines"))))
            docs.append(cur)
        cur = None

    for pg in pages:
        H = pg["size"][1]
        photos = pg["photos"]
        for l in pg["vn_lines"]:
            t = nfc(l["text"]).strip()
            y0 = min(p[1] for p in l["points"])
            y1 = max(p[1] for p in l["points"])
            if not t or y0 > 0.93 * H or FOOTER_RE.search(t):
                continue
            if HEAD_RE.search(t) and t.upper() == t:
                close()
                section = t
                state = None
                continue
            if PA_RE.match(t):
                close()
                # photo overlapping this block vertically (search down the page)
                best, best_ov = None, -1
                for ph in photos:
                    ov = min(ph["box"][3], y0 + 0.35 * H) - max(ph["box"][1], y0 - 0.1 * H)
                    if ov > best_ov:
                        best, best_ov = ph, ov
                cur = {"title": "", "section": section, "doc_type": "sac_phong",
                       "nv_page": pg["page"], "photo": best["image"] if best else None,
                       "pa_pages": [pg["page"]], "dn_pages": [], "pa_lines": [], "dn_lines": []}
                state = "pa"
                rest = PA_RE.sub("", t)
                if rest:
                    cur["pa_lines"].append(rest)
                continue
            if cur is None:
                continue
            if DN_RE.match(t):
                state = "dn"
                rest = DN_RE.sub("", t)
                if rest:
                    cur["dn_lines"].append(rest)
                cur["dn_pages"].append(pg["page"])
                continue
            if NOTE_RE.match(t):
                state = "note"
                continue
            if state == "pa":
                cur["pa_lines"].append(t)
            elif state == "dn":
                cur["dn_lines"].append(t)
    close()
    import shutil
    han_img = Path(f"work/{BOOK}/han_img")
    han_img.mkdir(parents=True, exist_ok=True)
    for i, d in enumerate(docs, 1):
        d["doc_id"] = f"{BOOK}.{i:03d}"
        if d["photo"] and not (han_img / f"{d['doc_id']}_1.jpg").exists():
            shutil.copy2(Path(f"work/{BOOK}/pages") / d["photo"], han_img / f"{d['doc_id']}_1.jpg")
    Path(f"work/{BOOK}/docs.json").write_text(json.dumps(docs, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{len(docs)} docs from {len(pages)} pages; without photo: {sum(not d['photo'] for d in docs)}; "
          f"without dịch nghĩa: {sum(not d['dich_nghia'] for d in docs)}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    if "--book" in sys.argv:          # same layout for other sắc phong volumes (e.g. R1004)
        BOOK = sys.argv[sys.argv.index("--book") + 1]
    main()
