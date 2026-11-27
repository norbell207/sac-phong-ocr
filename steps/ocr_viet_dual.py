"""
Dual OCR of the Vietnamese translation pages: the PDF's own text layer
(Tesseract, produced by OCRmyPDF) + VietOCR re-recognition of the same lines.

The text layer gives reliable line boxes, so each line image is cropped at those
boxes and re-read with VietOCR (vgg_transformer). Both readings are kept side by
side per line; a later step merges them. Pages already done are skipped.

Output per page: work/<book>/viet_pages/<book>.<page>.json
    {"page", "image", "lines": [{"points", "tes", "voc"}]}
plus the page image <book>.<page>.jpg (300 dpi) and Label.txt (PPOCRLabel,
transcription = VietOCR reading).

Usage:
    python -m steps.ocr_viet_dual --pdf "Minh Mệnh chính yếu tập 3_ocr.pdf" \
        --book R1203 --pages 8-295
"""

import argparse
import json
import os
import sys
from pathlib import Path

from steps.ocr_han_paddle import parse_pages


def page_lines(page):
    out = []
    for block in page.get_text("dict")["blocks"]:
        for line in block.get("lines", []):
            text = "".join(s["text"] for s in line["spans"]).strip()
            if text:
                out.append((line["bbox"], text))
    return out


def build_vietocr():
    from vietocr.tool.config import Cfg
    from vietocr.tool.predictor import Predictor
    cfg = Cfg.load_config_from_name("vgg_transformer")
    cfg["cnn"]["pretrained"] = False
    cfg["device"] = "cpu"
    return Predictor(cfg)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdf", required=True)
    ap.add_argument("--book", required=True)
    ap.add_argument("--pages", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--dpi", type=int, default=300)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    import pymupdf
    from PIL import Image
    from tqdm import tqdm

    out_dir = Path(args.out or f"work/{args.book}/viet_pages")
    out_dir.mkdir(parents=True, exist_ok=True)
    pages = parse_pages(args.pages)
    todo = [p for p in pages
            if args.force or not (out_dir / f"{args.book}.{p:03d}.json").exists()]
    print(f"{len(pages)} pages, {len(todo)} to OCR → {out_dir}")

    if todo:
        doc = pymupdf.open(args.pdf)
        pred = build_vietocr()
        zoom = args.dpi / 72
        for p in tqdm(todo, unit="page", dynamic_ncols=True):
            page = doc[p - 1]
            stem = f"{args.book}.{p:03d}"
            pix = page.get_pixmap(dpi=args.dpi)
            im = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
            im.save(out_dir / f"{stem}.jpg", quality=90)
            lines = page_lines(page)
            crops, pts = [], []
            for (x0, y0, x1, y1), _ in lines:
                bx = (max(0, int(x0 * zoom) - 3), max(0, int(y0 * zoom) - 3),
                      min(im.width, int(x1 * zoom) + 3), min(im.height, int(y1 * zoom) + 3))
                crops.append(im.crop(bx))
                pts.append([[bx[0], bx[1]], [bx[2], bx[1]], [bx[2], bx[3]], [bx[0], bx[3]]])
            voc = pred.predict_batch(crops) if crops else []
            data = {"page": p, "image": f"{stem}.jpg",
                    "lines": [{"points": pt, "tes": t, "voc": v}
                              for pt, (_, t), v in zip(pts, lines, voc)]}
            tmp = out_dir / f"{stem}.json.tmp"
            tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
            os.replace(tmp, out_dir / f"{stem}.json")

    with open(out_dir / "Label.txt", "w", encoding="utf-8", newline="\n") as lf:
        for j in sorted(out_dir.glob("*.json")):
            d = json.loads(j.read_text(encoding="utf-8"))
            boxes = [{"transcription": l["voc"], "points": l["points"]} for l in d["lines"]]
            lf.write(f"{out_dir.name}/{d['image']}\t{json.dumps(boxes, ensure_ascii=False)}\n")
    print("done")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    main()
