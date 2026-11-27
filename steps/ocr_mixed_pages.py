"""
OCR for scanned sắc phong books without a text layer (R1002 Hưng Yên II):
each page holds colour photos of the originals (vertical Hán) and printed
Vietnamese text (Phiên âm / Dịch nghĩa) on white paper.

Per page:
  1. render at --dpi, find photo regions by colour saturation (the decrees are
     yellow/orange silk or paper, the printed page is white/black)
  2. PP-OCRv6 detection + recognition on the whole page
  3. boxes inside a photo and taller than wide → Hán (kept with Paddle text,
     re-ordered right→left, top→bottom per photo)
     other boxes → Vietnamese lines, re-read with VietOCR
Output: work/<book>/pages/<book>.<page>.json + .jpg, photo crops <book>.<page>_p<k>.jpg
Resumable.
"""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

from steps.ocr_han_paddle import order_vertical, parse_pages


def photo_regions(img, min_area_frac=0.04):
    """bounding boxes of saturated (coloured) regions, large enough to be photos"""
    import cv2
    hsv = cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2HSV)
    mask = ((hsv[..., 1] > 70) & (hsv[..., 2] > 60)).astype(np.uint8) * 255
    k = max(15, img.width // 120)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((k, k), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask)
    area = img.width * img.height
    out = []
    for i in range(1, n):
        x, y, w, h, a = stats[i]
        if w * h > min_area_frac * area and a > 0.5 * w * h:
            out.append([int(x), int(y), int(x + w), int(y + h)])
    return sorted(out, key=lambda b: (b[1], b[0]))


MAX_ASPECT = 14      # VietOCR squeezes very long lines; split above this width/height


def split_long_line(crop):
    """cut a long text-line image into pieces at blank columns (between words)"""
    w, h = crop.size
    if w <= MAX_ASPECT * h:
        return [crop]
    g = np.asarray(crop.convert("L"), dtype=float)
    blank = (g < 150).sum(0) == 0                # columns without any ink
    # word spaces = runs of blank columns at least h/4 wide → their centres
    gaps, run = [], 0
    for x, b in enumerate(list(blank) + [False]):
        if b:
            run += 1
        else:
            if run >= max(3, h // 4):
                gaps.append(x - run // 2)
            run = 0
    limit = int(MAX_ASPECT * h * 0.9)
    cuts = [0]
    while w - cuts[-1] > limit:
        ok = [c for c in gaps if cuts[-1] + h < c <= cuts[-1] + limit]
        cuts.append(max(ok) if ok else cuts[-1] + limit)   # furthest space that still fits
    cuts.append(w)
    return [crop.crop((a, 0, b, h)) for a, b in zip(cuts, cuts[1:]) if b - a > h // 2]


def inside(box_pts, region, tol=0.7):
    xs = [p[0] for p in box_pts]
    ys = [p[1] for p in box_pts]
    bx0, bx1, by0, by1 = min(xs), max(xs), min(ys), max(ys)
    ix = max(0, min(bx1, region[2]) - max(bx0, region[0]))
    iy = max(0, min(by1, region[3]) - max(by0, region[1]))
    return ix * iy >= tol * max(1, (bx1 - bx0) * (by1 - by0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdf", required=True)
    ap.add_argument("--book", required=True)
    ap.add_argument("--pages", required=True)
    ap.add_argument("--dpi", type=int, default=300)
    args = ap.parse_args()
    import pymupdf
    from PIL import Image
    from tqdm import tqdm
    from steps.ocr_viet_dual import build_vietocr

    out = Path(f"work/{args.book}/pages")
    out.mkdir(parents=True, exist_ok=True)
    pages = parse_pages(args.pages)
    todo = [p for p in pages if not (out / f"{args.book}.{p:03d}.json").exists()]
    print(f"{len(todo)} pages to OCR → {out}")
    if not todo:
        return
    doc = pymupdf.open(args.pdf)
    # detection only on the full page: Hán on the photos is too small at page
    # scale and is OCR'd later on upscaled crops (steps.ocr_han_images)
    from paddleocr import TextDetection
    det = TextDetection(model_name="PP-OCRv6_medium_det", enable_mkldnn=False)
    voc = build_vietocr()
    for p in tqdm(todo, unit="page", dynamic_ncols=True):
        stem = f"{args.book}.{p:03d}"
        pix = doc[p - 1].get_pixmap(dpi=args.dpi)
        img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
        img_path = out / f"{stem}.jpg"
        img.save(img_path, quality=90)
        photos = photo_regions(img)
        for k, r in enumerate(photos, 1):
            img.crop(r).save(out / f"{stem}_p{k}.jpg", quality=95)
        res = det.predict(str(img_path))[0]
        han = {k: [] for k in range(len(photos))}
        vn_boxes = []
        for poly in res["dt_polys"]:
            pts = [[int(round(float(x))), int(round(float(y)))] for x, y in poly]
            w = max(q[0] for q in pts) - min(q[0] for q in pts)
            h = max(q[1] for q in pts) - min(q[1] for q in pts)
            reg = next((k for k, r in enumerate(photos) if inside(pts, r)), None)
            if reg is None and w > h:
                vn_boxes.append(pts)
        # Vietnamese lines: top→bottom, then left→right within a line band
        vn_boxes.sort(key=lambda b: (min(q[1] for q in b), min(q[0] for q in b)))
        # detection boxes overlap the neighbouring lines: crop a band of
        # ~1.1 × the line pitch around each box centre instead
        # Two readings per line (merged later by steps.merge_viet's bigram LM):
        #   A = detection box as is (good, but long lines also catch bits of the
        #       neighbouring lines), B = band of ~1.1 × line pitch around the centre
        #       (clean crop, but VietOCR sometimes invents words)
        centres = sorted((min(q[1] for q in b) + max(q[1] for q in b)) / 2 for b in vn_boxes)
        pitch = [b - a for a, b in zip(centres, centres[1:]) if 15 < b - a < 120]
        band = 1.1 * float(np.median(pitch)) if pitch else None

        def read(use_band):
            crops, owner = [], []
            for bi, b in enumerate(vn_boxes):
                xs = [q[0] for q in b]
                ys = [q[1] for q in b]
                y0, y1 = min(ys) - 3, max(ys) + 3
                if use_band and band and y1 - y0 > band:
                    c = (y0 + y1) / 2
                    y0, y1 = int(c - band / 2), int(c + band / 2)
                line = img.crop((max(0, min(xs) - 3), max(0, y0),
                                 min(img.width, max(xs) + 3), min(img.height, y1)))
                for piece in split_long_line(line):
                    crops.append(piece)
                    owner.append(bi)
            txt = voc.predict_batch(crops) if crops else []
            return [" ".join(t for t, o in zip(txt, owner) if o == bi).strip()
                    for bi in range(len(vn_boxes))]

        texts = read(False)
        texts_b = read(True)
        data = {"page": p, "image": img_path.name, "size": [img.width, img.height],
                "photos": [{"box": r, "image": f"{stem}_p{k + 1}.jpg", "boxes": order_vertical(han[k])}
                           for k, r in enumerate(photos)],
                "vn_lines": [{"points": b, "text": t, "text_b": tb}
                             for b, t, tb in zip(vn_boxes, texts, texts_b)]}
        tmp = out / f"{stem}.json.tmp"
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
        os.replace(tmp, out / f"{stem}.json")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    main()
