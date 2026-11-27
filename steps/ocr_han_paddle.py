"""
OCR Hán (vertical woodblock) pages with PaddleOCR PP-OCRv6.

Renders each requested PDF page to a JPG, runs PP-OCRv6 detection + recognition,
orders boxes column by column (right → left, top → bottom) and stores the raw
result per page as JSON. Pages that already have a JSON are skipped, so the run
can be stopped and resumed at any time. At the end a PPOCRLabel-compatible
Label.txt / fileState.txt is rebuilt from all page JSONs.

Raw output only: nothing here corrects OCR text (that is a later step).

Usage:
    python -m steps.ocr_han_paddle --pdf "Minh Mệnh chính yếu tập 3_ocr.pdf" \
        --book R1203 --pages 314-735
    python -m steps.ocr_han_paddle ... --pages 314-318      # quick try
    python -m steps.ocr_han_paddle ... --model small        # faster, less accurate
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

# PaddlePaddle on Windows crashes in oneDNN with PP-OCRv6; must be off.
ENABLE_MKLDNN = False


def parse_pages(spec: str):
    pages = []
    for part in spec.split(","):
        part = part.strip()
        if "-" in part:
            a, b = part.split("-")
            pages.extend(range(int(a), int(b) + 1))
        elif part:
            pages.append(int(part))
    return pages


def order_vertical(items):
    """Group boxes into columns by horizontal overlap, columns right→left,
    boxes inside a column top→bottom."""
    def xr(it):
        xs = [p[0] for p in it["points"]]
        return min(xs), max(xs)

    def ytop(it):
        return min(p[1] for p in it["points"])

    columns = []  # each: {"x0","x1","items"}
    for it in sorted(items, key=lambda i: -(sum(xr(i)) / 2)):
        x0, x1 = xr(it)
        placed = False
        for col in columns:
            overlap = min(x1, col["x1"]) - max(x0, col["x0"])
            narrow = min(x1 - x0, col["x1"] - col["x0"]) or 1
            if overlap / narrow > 0.5:
                col["items"].append(it)
                col["x0"], col["x1"] = min(x0, col["x0"]), max(x1, col["x1"])
                placed = True
                break
        if not placed:
            columns.append({"x0": x0, "x1": x1, "items": [it]})
    columns.sort(key=lambda c: -(c["x0"] + c["x1"]) / 2)
    ordered = []
    for col in columns:
        ordered.extend(sorted(col["items"], key=ytop))
    return ordered


def build_ocr(model: str):
    from paddleocr import PaddleOCR
    return PaddleOCR(
        text_detection_model_name=f"PP-OCRv6_{model}_det",
        text_recognition_model_name=f"PP-OCRv6_{model}_rec",
        use_doc_orientation_classify=False,
        use_doc_unwarping=False,
        use_textline_orientation=False,
        enable_mkldnn=ENABLE_MKLDNN,
    )


def ocr_page(ocr, img_path: Path):
    r = ocr.predict(str(img_path))[0]
    items = []
    for poly, text, score in zip(r["rec_polys"], r["rec_texts"], r["rec_scores"]):
        pts = [[int(round(float(x))), int(round(float(y)))] for x, y in poly]
        if len(pts) != 4 or not text.strip():
            continue
        items.append({"transcription": text, "points": pts,
                      "confident": round(float(score), 4)})
    return order_vertical(items)


def rebuild_label(out_dir: Path, folder: str):
    jsons = sorted(out_dir.glob("*.json"))
    with open(out_dir / "Label.txt", "w", encoding="utf-8", newline="\n") as lf, \
         open(out_dir / "fileState.txt", "w", encoding="utf-8", newline="\n") as sf:
        for j in jsons:
            data = json.loads(j.read_text(encoding="utf-8"))
            img = data["image"]
            lf.write(f"{folder}/{img}\t{json.dumps(data['boxes'], ensure_ascii=False)}\n")
            sf.write(f"{folder}/{img}\t1\n")
    return len(jsons)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pdf", required=True)
    ap.add_argument("--book", required=True, help="MA_SACH, e.g. R1203")
    ap.add_argument("--pages", required=True, help="1-indexed, e.g. 314-735 or 314,316")
    ap.add_argument("--out", default=None, help="default: work/<book>/han_pages")
    ap.add_argument("--dpi", type=int, default=300)
    ap.add_argument("--model", default="medium", choices=["tiny", "small", "medium"])
    ap.add_argument("--force", action="store_true", help="re-OCR pages already done")
    args = ap.parse_args()

    import pymupdf
    from tqdm import tqdm

    out_dir = Path(args.out or f"work/{args.book}/han_pages")
    out_dir.mkdir(parents=True, exist_ok=True)
    pages = parse_pages(args.pages)
    todo = [p for p in pages
            if args.force or not (out_dir / f"{args.book}.{p:03d}.json").exists()]
    print(f"{len(pages)} pages requested, {len(pages) - len(todo)} already done, "
          f"{len(todo)} to OCR → {out_dir}")

    if todo:
        doc = pymupdf.open(args.pdf)
        print(f"Loading PP-OCRv6 {args.model} …")
        ocr = build_ocr(args.model)
        bar = tqdm(todo, unit="page", dynamic_ncols=True)
        for p in bar:
            stem = f"{args.book}.{p:03d}"
            img_path = out_dir / f"{stem}.jpg"
            if not img_path.exists():
                doc[p - 1].get_pixmap(dpi=args.dpi).save(str(img_path))
            t = time.time()
            boxes = ocr_page(ocr, img_path)
            data = {"page": p, "image": img_path.name, "model": f"PP-OCRv6_{args.model}",
                    "seconds": round(time.time() - t, 1), "boxes": boxes}
            tmp = out_dir / f"{stem}.json.tmp"
            tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
            os.replace(tmp, out_dir / f"{stem}.json")
            preview = "".join(b["transcription"] for b in boxes)[:30]
            bar.set_postfix_str(f"p{p} {len(boxes)} box | {preview}")

    n = rebuild_label(out_dir, out_dir.name)
    print(f"Label.txt rebuilt with {n} pages: {out_dir / 'Label.txt'}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")  # tqdm bar shows Hán preview
    main()
