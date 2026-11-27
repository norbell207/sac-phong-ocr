"""
R0601 final steps:
 1. run the course tool (tools/SN-QN-alignment/align_texts.py) on work/R0601/tool_input.csv
    → corrected Hán per phiên âm sentence + _color.xlsx + statistic.json
 2. align phiên âm sentences ↔ dịch nghĩa sentences (1-1, 1-2, 2-1, 2-2, 1-3, 3-1)
 3. export the submission folder deliverable/R0601 (same layout as R1203)
"""

import csv
import glob
import json
import re
import shutil
import subprocess
import sys
import unicodedata
from pathlib import Path

import pandas as pd

from steps.export_deliverable import COLUMNS, cell
from utils.trad import to_trad

BOOK = "R0601"   # overridden by --book / --pdf
PDF = None
ROOT = Path.cwd()
WORK = ROOT / "work" / BOOK
SYL = re.compile(r"[^\W\d_]+", re.UNICODE)
GAP = "□"


def run_tool():
    out_dir = WORK / "tool_out"
    cfg = {
        "dataset": {"name": BOOK, "input_file": str(WORK / "tool_input.csv"),
                    "columns": {"encoding": "utf-8-sig", "sinonom_column": "HanNom",
                                "quocngu_column": "DichAm", "fallback_column": "Fallback",
                                "id_column": "ID"}},
        "dictionary": {"translation_dict": str(ROOT / "tools/SN-QN-alignment/dict/QuocNgu_SinoNom_TongHop3.csv"),
                       "similarity_dict": str(ROOT / "tools/SN-QN-alignment/dict/SinoNom_Similar_Dic_v2.csv"),
                       "encoding": "utf-8-sig"},
        "alignment": {"damaged_tokens": [GAP],
                      "costs": {"match": 0, "mismatch": 1, "insertion": 1, "deletion": 1}},
        "output": {"directory": str(out_dir), "filename": f"{BOOK}_align.tsv",
                   "statistics_filename": "statistic.json",
                   "color_mapping": {"match": {"hex": "000000"}, "mismatch": {"hex": "FF0000"},
                                     "ocr_fallback": {"hex": "008000"}, "similarity": {"hex": "0000FF"}}},
        "processing": {"verbose": False, "show_progress": False},
        "quick_test": False, "test_limit": 10,
    }
    import yaml
    cfg_path = WORK / "tool_config.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf-8")
    r = subprocess.run([sys.executable, "align_texts.py", str(cfg_path)],
                       cwd=ROOT / "tools/SN-QN-alignment", capture_output=True, text=True,
                       encoding="utf-8", errors="replace")
    print(r.stdout[-600:], r.stderr[-1500:])
    stats = json.loads((out_dir / "statistic.json").read_text(encoding="utf-8"))
    return pd.read_csv(out_dir / f"{BOOK}_align.tsv", sep="\t", encoding="utf-8-sig", dtype=str), stats


def corrected_han(aligned_han, aligned_qn):
    """one Hán char per syllable: drop extra OCR chars, '_' (missing) → □"""
    hs = re.findall(re.escape(GAP) + r"|[\s\S]", aligned_han)
    qs = aligned_qn.split(" ")
    out = []
    for h, q in zip(hs, qs):
        if q == "_":
            continue
        out.append(GAP if h == "_" else h)
    return "".join(out)


def split_dn(text):
    text = re.sub(r"\s+", " ", text).strip()
    parts = re.split(r"(?<=[.!?;])\s+(?=[A-ZÀ-ỸĐ«\"“(])", text)
    # the date line "Ngày … năm …" ends a translation without a full stop
    out = []
    for p in parts:
        m = re.search(r"\s(Ngày\s+(mùng|mồng)?\s*\S+\s+tháng.*)$", p)
        if m and m.start() > 0:
            out += [p[:m.start()].strip(), m.group(1).strip()]
        else:
            out.append(p.strip())
    return [p for p in out if SYL.search(p)]


def names(s):
    toks = set(re.findall(r"\b[A-ZÀ-ỸĐ][^\W\d_]+", s)) - {"Sắc", "Ngày", "Nay", "Ngài", "Hãy", "Khâm"}
    return {t.lower() for t in toks} | set(re.findall(r"\d+", s))


HAN_NUM = {"nhất": 1, "nhị": 2, "tam": 3, "tứ": 4, "ngũ": 5, "lục": 6, "thất": 7, "bát": 8,
           "cửu": 9, "thập": 10, "nguyên": 1}


def pa_numbers(s):
    """'thập nhất nguyệt, nhị thập tứ nhật' → {'11','24'} so dates match dịch nghĩa digits"""
    nums, cur = set(), []
    for w in SYL.findall(s.lower()) + ["#"]:
        if w in HAN_NUM:
            cur.append(w)
            continue
        if cur:
            v, t = 0, 0
            for x in cur:
                if x == "thập":
                    t = (t or 1) * 10
                    v += t
                    t = 0
                else:
                    t = HAN_NUM[x]
            v += t
            nums.add(str(v))
            cur = []
    return nums


def align_pa_dn(pa, dn):
    """DP over sentence beads; score = name/number overlap − length mismatch"""
    import math
    lp = [len(SYL.findall(s)) for s in pa]
    ld = [len(SYL.findall(s)) for s in dn]
    ratio = (sum(ld) or 1) / (sum(lp) or 1)
    beads = [(1, 1), (1, 2), (2, 1), (2, 2), (1, 3), (3, 1)]
    INF = 1e9
    n, m = len(pa), len(dn)
    D = [[INF] * (m + 1) for _ in range(n + 1)]
    B = [[None] * (m + 1) for _ in range(n + 1)]
    D[0][0] = 0
    for i in range(n + 1):
        for j in range(m + 1):
            if D[i][j] >= INF:
                continue
            for a, b in beads:
                if i + a > n or j + b > m:
                    continue
                P = " ".join(pa[i:i + a])
                Q = " ".join(dn[j:j + b])
                x, y = sum(lp[i:i + a]), sum(ld[j:j + b])
                lcost = abs(math.log((y + 1) / (ratio * x + 1))) * 2
                npa, ndn = names(P) | pa_numbers(P), names(Q)
                ov = len(npa & ndn)
                miss = len(npa ^ ndn) * 0.15
                c = D[i][j] + lcost - 1.2 * ov + miss + (0.6 if (a, b) != (1, 1) else 0)
                if c < D[i + a][j + b]:
                    D[i + a][j + b], B[i + a][j + b] = c, (a, b)
    if D[n][m] >= INF:
        return [(list(range(n)), list(range(m)))]
    out, i, j = [], n, m
    while i > 0 or j > 0:
        a, b = B[i][j]
        out.append((list(range(i - a, i)), list(range(j - b, j))))
        i, j = i - a, j - b
    return out[::-1]


def main():
    tool_df, stats = run_tool()
    print("tool summary:", json.dumps(stats.get("summary", {}), ensure_ascii=False))
    rows = json.loads((WORK / "pa_rows.json").read_text(encoding="utf-8"))
    han_by_id = {r.ID: corrected_han(str(r.HanNom), str(r.DichAm)) for r in tool_df.itertuples()}
    docs = json.loads((WORK / "docs.json").read_text(encoding="utf-8"))
    by_doc = {}
    for r in rows:
        by_doc.setdefault(r["doc_id"], []).append(r)

    out_rows, review = [], []
    for d in docs:
        prs = by_doc.get(d["doc_id"])
        if not prs or not d["dich_nghia"]:
            continue
        pa_txt = []
        for r in prs:
            s = r["phien_am"]
            for old, new, _ in r["fixes"]:
                s = re.sub(rf"\b{re.escape(old)}\b", new, s, count=1)
            pa_txt.append(s)
        dn = split_dn(d["dich_nghia"])
        n = 0
        for pi, di in align_pa_dn(pa_txt, dn):
            han = "".join(han_by_id.get(f"{d['doc_id']}.{prs[k]['sent_no']}", "") for k in pi)
            notes = []
            fixes = [f for k in pi for f in prs[k]["fixes"]]
            if fixes:
                notes.append("Sửa lỗi phiên âm theo âm Hán-Việt: " +
                             "; ".join(f"'{o}' → '{w}' (chữ {c})" for o, w, c in fixes) + ".")
            if GAP in han:
                notes.append(f"{han.count(GAP)} chữ Hán không nhận dạng được trên ảnh, thay bằng □.")
            n += 1
            sid = f"{d['doc_id']}.{n}"
            out_rows.append({"sent_id": sid, "doc_id": d["doc_id"], "doc_type": d["doc_type"],
                             "han": to_trad(han), "phien_am": " ".join(pa_txt[k] for k in pi),
                             "dich_nghia": " ".join(dn[k] for k in di), "ghi_chu": " ".join(notes)})
    df = pd.DataFrame(out_rows, columns=COLUMNS)
    for c in COLUMNS:
        df[c] = df[c].map(cell)
    export(df, docs)
    valid = df[~df["han"].str.contains(GAP) & (df["han"] != "")]
    print(f"{len(df)} pairs, {len(valid)} without □ (count toward the quota)")


def export(df, docs):
    root = ROOT / "deliverable" / BOOK
    if root.exists():
        shutil.rmtree(root)
    (root / "01_nguon").mkdir(parents=True)
    shutil.copy2(PDF or glob.glob(str(ROOT / "*Nang.pdf"))[0], root / "01_nguon")
    for side in ("han", "viet"):
        (root / "02_ocr_tho" / side).mkdir(parents=True)
    cj = WORK / "crops.json"
    crops = {c["doc_id"]: c for c in json.loads(cj.read_text(encoding="utf-8"))} if cj.exists() else {}
    lab_h = []
    for d in docs:
        did = d["doc_id"]
        j = WORK / "han_ocr" / f"{did}_1.json"
        if j.exists():
            data = json.loads(j.read_text(encoding="utf-8"))
            shutil.copy2(WORK / "han_ocr" / f"{did}_1.jpg", root / "02_ocr_tho/han" / f"{did}_1.jpg")
            (root / "02_ocr_tho/han" / f"{did}.txt").write_text(
                f"### {did}\n" + "\n".join(b["transcription"] for b in data["boxes"]) + "\n",
                encoding="utf-8", newline="\n")
            lab_h.append(f"han/{did}_1.jpg\t" + json.dumps(
                [{"transcription": b["transcription"], "points": b["points"]} for b in data["boxes"]],
                ensure_ascii=False))
        (root / "02_ocr_tho/viet" / f"{did}.txt").write_text(
            f"### {did}\nPhiên âm:\n{d['phien_am']}\nDịch nghĩa:\n{d['dich_nghia']}\n",
            encoding="utf-8", newline="\n")
        page_img = WORK / "pages" / f"{BOOK}.{d.get('nv_page', 0):03d}.jpg"
        if not crops and page_img.exists():          # R1002: the scanned page itself
            shutil.copy2(page_img, root / "02_ocr_tho/viet" / f"{did}_1.jpg")
        if did in crops:
            c = crops[did]
            src = glob.glob(str(ROOT / "Img-*" / "Img" / c["img"]))
            if src:
                shutil.copy2(src[0], root / "02_ocr_tho/viet" / f"{did}_1.jpg")
    (root / "02_ocr_tho/han/Label.txt").write_text("\n".join(lab_h) + "\n", encoding="utf-8", newline="\n")
    tx = root / "03_text_sach"
    tx.mkdir()
    for col, name in (("han", "han.txt"), ("phien_am", "phien_am.txt"), ("dich_nghia", "dich_nghia.txt")):
        lines = []
        for did, g in df.groupby("doc_id", sort=False):
            lines.append(f"### {did}")
            lines += g[col].tolist()
        (tx / name).write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    dh = root / "04_dong_hang"
    dh.mkdir()
    with open(dh / f"{BOOK}_parallel.tsv", "w", encoding="utf-8", newline="\n") as f:
        f.write("\t".join(COLUMNS) + "\n")
        for r in df.itertuples(index=False):
            f.write("\t".join(r) + "\n")
    with pd.ExcelWriter(dh / f"{BOOK}_parallel.xlsx", engine="openpyxl") as xw:
        df.to_excel(xw, sheet_name="DONG_HANG", index=False)
    # course-tool outputs kept for the report (colour sheet, statistics)
    for f in (WORK / "tool_out").glob("*"):
        shutil.copy2(f, dh / f.name.replace(f"{BOOK}_align", f"{BOOK}_dong_hang_dich_am"))
    print("→", root)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    if "--book" in sys.argv:
        BOOK = sys.argv[sys.argv.index("--book") + 1]
        WORK = ROOT / "work" / BOOK
    if "--pdf" in sys.argv:
        PDF = sys.argv[sys.argv.index("--pdf") + 1]
    main()
