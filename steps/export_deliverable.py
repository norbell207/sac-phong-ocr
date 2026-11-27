"""
Export one book in the submission layout of HUONG_DAN_DO_AN_HAN_VIET_HANH_CHINH.pdf:

<out>/<MA_SACH>/
├── 01_nguon/                 PDF được giao (copied unchanged)
├── 02_ocr_tho/han|viet/      <doc_id>.txt, <doc_id>_<k>.jpg, Label.txt  (raw OCR per doc)
├── 03_text_sach/             han.txt, phien_am.txt, dich_nghia.txt  ("### <doc_id>" blocks)
└── 04_dong_hang/             <MA_SACH>_parallel.tsv / .xlsx (sheet DONG_HANG)

plus work/<MA_SACH>/review.xlsx: every pair with the automatic checks, suspicious
rows first, for manual review (not part of the submission).

TSV rules: UTF-8 without BOM, NFC, LF, header row, one pair per physical line,
no tab/newline/leading or trailing space inside a cell, no empty line.
"""

import argparse
import json
import re
import shutil
import sys
import unicodedata
from pathlib import Path

from utils.trad import to_trad

COLUMNS = ["sent_id", "doc_id", "doc_type", "han", "phien_am", "dich_nghia", "ghi_chu"]
HAN_ONLY = re.compile(r"[^㐀-䶿一-鿿豈-﫿\U00020000-\U0003134f□]")


def cell(s):
    s = unicodedata.normalize("NFC", str(s or ""))
    s = re.sub(r"[\t\r\n]+", " ", s)
    return re.sub(r" {2,}", " ", s).strip()


def suspicion(p):
    """reasons this pair deserves a human look (empty list = looks fine)"""
    why = []
    if not (0.6 <= p["len_ratio"] <= 1.6):
        why.append(f"độ dài lệch ({p['len_ratio']})")
    if p.get("margin_after") is not None and p["margin_after"] < 0.8:
        why.append("ranh giới cuối yếu")
    if p["n_anchor_total"] >= 2 and p["n_anchor"] == 0:
        why.append(f"không khớp mốc tên riêng nào (0/{p['n_anchor_total']})")
    if len(p["han"]) < 4:
        why.append("câu Hán quá ngắn")
    return why


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--book", required=True)
    ap.add_argument("--pdf", required=True)
    ap.add_argument("--doc-type", default="khac")
    ap.add_argument("--out", default="deliverable")
    args = ap.parse_args()
    import pandas as pd

    book = args.book
    root = Path(args.out) / book
    work = Path("work") / book
    docs = [json.loads(p.read_text(encoding="utf-8"))
            for p in sorted((work / "align").glob(f"{book}.*.json"))]

    # 01_nguon
    (root / "01_nguon").mkdir(parents=True, exist_ok=True)
    shutil.copy2(args.pdf, root / "01_nguon" / Path(args.pdf).name)

    # 02_ocr_tho  (raw OCR, split per doc by the page range the doc covers)
    han_pages = {json.loads(p.read_text(encoding="utf-8"))["page"]: json.loads(p.read_text(encoding="utf-8"))
                 for p in (work / "han_pages").glob("*.json")}
    viet_lines = [json.loads(l) for l in open(work / "viet_merged.jsonl", encoding="utf-8")]
    viet_by_page = {}
    for l in viet_lines:
        viet_by_page.setdefault(l["page"], []).append(l)
    vstruct = json.loads((work / "viet_struct.json").read_text(encoding="utf-8"))

    for side in ("han", "viet"):
        (root / "02_ocr_tho" / side).mkdir(parents=True, exist_ok=True)
    label = {"han": [], "viet": []}
    # Vietnamese page range of each doc = pages of its year heading … next heading
    viet_doc_pages, k = {}, 0
    for q in vstruct["quyen"]:
        cur = None
        for b in q["blocks"]:
            if b["kind"] == "year":
                k += 1
                cur = f"{book}.{k:03d}"
                viet_doc_pages[cur] = [b["page"], b["page"]]
            elif cur:
                viet_doc_pages[cur][1] = max(viet_doc_pages[cur][1], b["page"])

    for d in docs:
        did = d["doc_id"]
        hp = sorted({pg for p in d["pairs"] for pg in p["pages"]})
        hp = list(range(hp[0], hp[-1] + 1)) if hp else []
        vp = viet_doc_pages.get(did, [0, -1])
        vp = list(range(vp[0], vp[1] + 1))
        for side, pages in (("han", hp), ("viet", vp)):
            txt, n = [], 0
            for pg in pages:
                n += 1
                img = f"{did}_{n}.jpg"
                src = work / ("han_pages" if side == "han" else "viet_pages") / f"{book}.{pg:03d}.jpg"
                if src.exists():
                    shutil.copy2(src, root / "02_ocr_tho" / side / img)
                if side == "han":
                    boxes = han_pages.get(pg, {}).get("boxes", [])
                    txt.append("\n".join(b["transcription"] for b in boxes))
                    lb = [{"transcription": b["transcription"], "points": b["points"]} for b in boxes]
                else:
                    ls = viet_by_page.get(pg, [])
                    txt.append("\n".join(l["text"] for l in ls))
                    lb = [{"transcription": l["text"], "points": l["points"]} for l in ls]
                label[side].append(f"{side}/{img}\t{json.dumps(lb, ensure_ascii=False)}")
            (root / "02_ocr_tho" / side / f"{did}.txt").write_text(
                f"### {did}\n" + "\n\n".join(txt) + "\n", encoding="utf-8", newline="\n")
    for side in label:
        (root / "02_ocr_tho" / side / "Label.txt").write_text(
            "\n".join(label[side]) + "\n", encoding="utf-8", newline="\n")

    # 03_text_sach + 04_dong_hang
    rows, review = [], []
    han_txt, vi_txt, pa_txt = [], [], []
    for d in docs:
        did = d["doc_id"]
        han_txt.append(f"### {did}\n{d['heading_han']}")
        vi_txt.append(f"### {did}\n{cell(d['heading_vi'])}")
        pa_txt.append(f"### {did}")
        n = 0
        for p in d["pairs"]:
            han = to_trad(HAN_ONLY.sub("", unicodedata.normalize("NFC", p["han"])))
            vi = cell(p["dich_nghia"])
            if not han or not vi:
                continue
            n += 1
            sid = f"{did}.{n}"
            rows.append({"sent_id": sid, "doc_id": did, "doc_type": args.doc_type, "han": han,
                         "phien_am": "", "dich_nghia": vi, "ghi_chu": ""})
            han_txt.append(han)
            vi_txt.append(vi)
            why = suspicion(p)
            review.append({"sent_id": sid, "nghi_van": "; ".join(why), "so_cau_viet": p["n_vi_sent"],
                           "trang_han": f"{p['pages'][0]}-{p['pages'][1]}", "han": han, "dich_nghia": vi,
                           "ket_qua_kiem_tra": "", "ghi_chu_sua": ""})
    tx = root / "03_text_sach"
    tx.mkdir(parents=True, exist_ok=True)
    (tx / "han.txt").write_text("\n".join(han_txt) + "\n", encoding="utf-8", newline="\n")
    (tx / "dich_nghia.txt").write_text("\n".join(vi_txt) + "\n", encoding="utf-8", newline="\n")
    (tx / "phien_am.txt").write_text("\n".join(pa_txt) + "\n", encoding="utf-8", newline="\n")

    dh = root / "04_dong_hang"
    dh.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows, columns=COLUMNS)
    for c in COLUMNS:
        df[c] = df[c].map(cell)
    with open(dh / f"{book}_parallel.tsv", "w", encoding="utf-8", newline="\n") as f:
        f.write("\t".join(COLUMNS) + "\n")
        for r in df.itertuples(index=False):
            f.write("\t".join(r) + "\n")
    with pd.ExcelWriter(dh / f"{book}_parallel.xlsx", engine="openpyxl") as xw:
        df.to_excel(xw, sheet_name="DONG_HANG", index=False)

    rv = pd.DataFrame(review)
    rv["_flag"] = rv["nghi_van"].ne("")
    rv = rv.sort_values(["_flag"], ascending=False, kind="stable").drop(columns="_flag")
    with pd.ExcelWriter(work / "review.xlsx", engine="openpyxl") as xw:
        rv.to_excel(xw, sheet_name="RA_SOAT", index=False)
        ws = xw.sheets["RA_SOAT"]
        for col, w in zip("ABCDEFGHI", (14, 40, 8, 10, 50, 70, 14, 30)):
            ws.column_dimensions[col].width = w
    flagged = int((rv["nghi_van"] != "").sum())
    print(f"{len(docs)} docs, {len(df)} pairs → {dh / (book + '_parallel.tsv')}")
    print(f"review: {flagged}/{len(rv)} pairs flagged → {work / 'review.xlsx'}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
