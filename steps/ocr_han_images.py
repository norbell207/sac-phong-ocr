"""
OCR a folder of Hán image crops (e.g. R0601 "Nguyên văn" photos) with PP-OCRv6.
Each crop is upscaled (small handwritten characters read much better at ×2),
the upscaled image is the one stored and referenced by Label.txt.
Resumable: crops that already have a JSON are skipped.

Usage:
    python -m steps.ocr_han_images --src work/R0601/han_img --out work/R0601/han_ocr
"""

import argparse
import json
import os
import sys
from pathlib import Path

from steps.ocr_han_paddle import build_ocr, ocr_page, rebuild_label


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--scale", type=float, default=2.0)
    ap.add_argument("--model", default="medium")
    args = ap.parse_args()
    from PIL import Image
    from tqdm import tqdm

    src, out = Path(args.src), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    todo = [p for p in sorted(src.glob("*.jpg")) if not (out / f"{p.stem}.json").exists()]
    print(f"{len(todo)} images to OCR → {out}")
    if todo:
        ocr = build_ocr(args.model)
        for p in tqdm(todo, unit="img", dynamic_ncols=True):
            im = Image.open(p).convert("RGB")
            im = im.resize((int(im.width * args.scale), int(im.height * args.scale)), Image.LANCZOS)
            img_path = out / p.name
            im.save(img_path, quality=95)
            boxes = ocr_page(ocr, img_path)
            data = {"image": p.name, "scale": args.scale, "model": f"PP-OCRv6_{args.model}",
                    "boxes": boxes}
            tmp = out / f"{p.stem}.json.tmp"
            tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
            os.replace(tmp, out / f"{p.stem}.json")
    n = rebuild_label(out, out.name)
    print(f"Label.txt: {n} images")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    main()
