#!/usr/bin/env python3
"""Digitize Fig. 9 of Abts et al., "Think Fast: A Tensor Streaming Processor", ISCA 2020 (p. 155).

    python3 planning/digitize_fig9.py --pdf path/to/tsp-isca20.pdf      (needs pymupdf + pillow + numpy)
    python3 planning/digitize_fig9.py --image fig9.png                  (the extracted figure; pillow + numpy)

Writes planning/paper_fig9.csv (red series, "Compiler-generated", weights in MEM43 next to the MXM)
and planning/paper_fig9_hand.csv (blue series, "Hand-generated code", weights in MEM22, mid-hemisphere).
The paper PDF is not in the repo; get it from the ISCA 2020 proceedings (DOI 10.1109/ISCA45697.2020.00023).

Fig. 9 is a raster image in the PDF (745 x 389 px, image xref 165 on page 11), so values come from
pixel positions, not vector data:
  * y: the 15 horizontal gridlines (labels 1, 2, 4, 6, 8, 20, 40, 60, 80, 200, 400, 600, 800 plus the
    unlabeled 10 and 100) are fitted with log10(value) = a*row + b; max residual 0.007 decades.
  * markers: centroid of each red / blue blob. One pixel is about 1/91 decade, i.e. 2.5% in value,
    so read every value as +-2.5% (more where markers overlap).
  * x: the axis is categorical (equally spaced labels), so each blob maps to the nearest label.
  * At 16 ops/B the red callout arrow ends on the marker; its arrowhead is a separate, smaller blob
    and is dropped (the larger blob is the marker).
  * Blue markers above 511 ops/B are hidden behind the red ones, so the hand-generated series stops
    at 511.
"""
import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
LABELS = [800, 600, 400, 200, 100, 80, 60, 40, 20, 10, 8, 6, 4, 2, 1]
XT = [8, 16, 32, 64, 128, 200, 511, 639, 799, 1022, 2045, 4090, 8179]
X0, X1 = 72.0, 713.0   # pixel x of the 8 and 8179 categories


def load_image(a):
    from PIL import Image
    if a.image:
        return np.asarray(Image.open(a.image).convert("RGB")).astype(int)
    import io
    import pymupdf
    doc = pymupdf.open(a.pdf)
    pix = pymupdf.Pixmap(doc, 165)
    if pix.width != 745 or pix.height != 389:
        sys.exit(f"image xref 165 is {pix.width}x{pix.height}, expected Fig. 9 (745x389): different PDF?")
    if pix.n - pix.alpha >= 4:
        pix = pymupdf.Pixmap(pymupdf.csRGB, pix)
    return np.asarray(Image.open(io.BytesIO(pix.tobytes("png"))).convert("RGB")).astype(int)


def blobs(mask):
    ys, xs = np.nonzero(mask)
    out = []
    for x, y in sorted(zip(xs, ys)):
        for o in out:
            if abs(o["x"] - x) <= 6 and abs(o["y"] - y) <= 6:
                o["px"].append((x, y))
                o["x"] = float(np.mean([p[0] for p in o["px"]]))
                o["y"] = float(np.mean([p[1] for p in o["px"]]))
                break
        else:
            out.append({"x": float(x), "y": float(y), "px": [(x, y)]})
    return [o for o in out if len(o["px"]) >= 6]


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--pdf")
    g.add_argument("--image")
    ap.add_argument("--out", default=HERE)
    a = ap.parse_args()
    img = load_image(a)
    R, G, B = img[..., 0], img[..., 1], img[..., 2]
    plot = slice(75, 740)
    frac = [(((B[y, plot] > 150) & (B[y, plot] < 245) & (B[y, plot] >= R[y, plot] + 5)
              & (abs(R[y, plot] - G[y, plot]) < 20)).mean()) for y in range(img.shape[0])]
    lines = []
    for y in (y for y in range(img.shape[0]) if frac[y] > 0.5):
        if lines and y - lines[-1][-1] <= 1:
            lines[-1].append(y)
        else:
            lines.append([y])
    gy = [sum(l) / len(l) for l in lines]
    if len(gy) != len(LABELS):
        sys.exit(f"found {len(gy)} gridlines, expected {len(LABELS)}")
    fit = np.polyfit(gy, np.log10(LABELS), 1)
    resid = float(np.abs(np.log10(LABELS) - np.polyval(fit, gy)).max())
    area = np.zeros_like(R, bool)
    area[60:345, 60:740] = True
    series = {
        "paper_fig9.csv": ("red, \"Compiler-generated\": weights in MEM43, next to the MXM",
                           (R > 180) & (G < 110) & (B < 110) & area),
        "paper_fig9_hand.csv": ("blue, \"Hand-generated code\": weights in MEM22, mid-hemisphere "
                                "(the figure notes a few cycles of added transit delay)",
                                (B > 180) & (R < 90) & (G < 90) & area),
    }
    for fname, (desc, mask) in series.items():
        best = {}
        for o in blobs(mask):
            x = XT[int(round((o["x"] - X0) / ((X1 - X0) / 12)))]
            if x not in best or len(o["px"]) > len(best[x]["px"]):   # drop arrowheads: keep the marker
                best[x] = o
        with open(os.path.join(a.out, fname), "w") as f:
            f.write("# Paper reference points: Abts et al., \"Think Fast: A Tensor Streaming Processor\", ISCA 2020, "
                    "Fig. 9 (p. 155),\n")
            f.write(f"# {desc}. Throughput at 1 GHz vs ops per weight byte (the paper's \"offered load\").\n")
            f.write("# Digitized from the figure image in the PDF by planning/digitize_fig9.py (log-gridline fit, max "
                    f"residual {resid:.3f} decades);\n# each value is +-2.5% (one pixel). The paper does not state "
                    "the matmul shape or how cycles were counted. Not simulated.\n")
            f.write("# Our sweep's ops/B is 2M; plots.py pairs each paper x with the simulated M whose 2M is within 1%.\n")
            f.write("ops_per_weight_byte,tops_1ghz\n")
            for x in sorted(best):
                f.write(f"{x},{10 ** np.polyval(fit, best[x]['y']):.1f}\n")
        print(f"wrote {fname}: {len(best)} points")


if __name__ == "__main__":
    main()
