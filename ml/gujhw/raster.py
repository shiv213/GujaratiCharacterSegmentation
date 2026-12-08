"""Reference rasterizer for the recognizer input (MODEL_CONTRACT.md v1).

Strokes -> 64x64 float32 image, 0.0 = background, 1.0 = ink.

Exact algorithm (ports on iOS/Android must reproduce this; see shared/raster_fixtures.json):

1. Collect all points of all strokes (x right, y down, any unit).
2. Bounding box (minX, minY, w, h); s = max(w, h); if s < 1e-6 then s = 1.
3. scale = 52 / s.
4. px = (x - minX) * scale + (64 - w*scale) / 2
   py = (y - minY) * scale + (64 - h*scale) / 2
5. Each stroke is a round-capped, round-joined polyline of width 3.0 (radius r = 1.5).
   Anti-aliasing is analytic: for each pixel (i = column, j = row) take its CENTER
   (cx, cy) = (i + 0.5, j + 0.5), let d = the minimum Euclidean distance from the
   center to any segment of any stroke (a single-point stroke is a degenerate
   segment, i.e. a dot of diameter 3), and set
        value = clamp(r + 0.5 - d, 0, 1) = clamp(2.0 - d, 0, 1).
   (Equivalent to the union of capsules with a 1-px linear coverage ramp.)
6. No blur, no further normalization.

All math in float32 is fine; ports agree with this implementation to ~1e-4.
"""
from __future__ import annotations

import numpy as np

SIZE = 64
BOX = 52
LINE_WIDTH = 3.0

Strokes = list  # list of sequences of (x, y)


def normalize_strokes(strokes, size: int = SIZE, box: int = BOX):
    """Apply steps 1-4. Returns list of float64 (n,2) arrays in canvas pixel coords."""
    arrs = [np.asarray(s, dtype=np.float64).reshape(-1, 2) for s in strokes]
    arrs = [a for a in arrs if len(a) > 0]
    if not arrs:
        return []
    allp = np.concatenate(arrs, 0)
    mn = allp.min(0)
    wh = allp.max(0) - mn
    s = float(max(wh[0], wh[1]))
    if s < 1e-6:
        s = 1.0
    scale = box / s
    off = (size - wh * scale) / 2.0
    return [(a - mn) * scale + off for a in arrs]


def rasterize_pixels(strokes_px, size: int = SIZE, line_width: float = LINE_WIDTH) -> np.ndarray:
    """Step 5 for strokes already in canvas pixel coordinates."""
    r = line_width / 2.0
    reach = r + 0.5  # beyond this distance coverage is 0
    # d^2 min map
    dmin2 = np.full((size, size), np.inf, dtype=np.float64)
    for a in strokes_px:
        a = np.asarray(a, dtype=np.float64).reshape(-1, 2)
        if len(a) == 0:
            continue
        if len(a) == 1:
            p0 = a
            p1 = a
        else:
            p0 = a[:-1]
            p1 = a[1:]
        for (x0, y0), (x1, y1) in zip(p0, p1):
            xmin = int(np.floor(min(x0, x1) - reach - 0.5))
            xmax = int(np.ceil(max(x0, x1) + reach + 0.5))
            ymin = int(np.floor(min(y0, y1) - reach - 0.5))
            ymax = int(np.ceil(max(y0, y1) + reach + 0.5))
            xmin, ymin = max(xmin, 0), max(ymin, 0)
            xmax, ymax = min(xmax, size - 1), min(ymax, size - 1)
            if xmin > xmax or ymin > ymax:
                continue
            cx = np.arange(xmin, xmax + 1, dtype=np.float64) + 0.5
            cy = np.arange(ymin, ymax + 1, dtype=np.float64) + 0.5
            X = cx[None, :]
            Y = cy[:, None]
            dx, dy = x1 - x0, y1 - y0
            L2 = dx * dx + dy * dy
            if L2 < 1e-12:
                d2 = (X - x0) ** 2 + (Y - y0) ** 2
            else:
                t = ((X - x0) * dx + (Y - y0) * dy) / L2
                t = np.clip(t, 0.0, 1.0)
                d2 = (X - (x0 + t * dx)) ** 2 + (Y - (y0 + t * dy)) ** 2
            sub = dmin2[ymin:ymax + 1, xmin:xmax + 1]
            np.minimum(sub, d2, out=sub)
    d = np.sqrt(dmin2)
    return np.clip(r + 0.5 - d, 0.0, 1.0).astype(np.float32)


def rasterize(strokes, size: int = SIZE, box: int = BOX, line_width: float = LINE_WIDTH) -> np.ndarray:
    """Strokes (list of [(x,y),...]) -> (64,64) float32 in [0,1]."""
    return rasterize_pixels(normalize_strokes(strokes, size, box), size, line_width)


# ---------------------------------------------------------------------------
# Offline (scanned / photographed / dataset) images -> same domain
# ---------------------------------------------------------------------------

def _to_gray(img) -> np.ndarray:
    from PIL import Image
    if isinstance(img, (str, bytes)) or hasattr(img, "read"):
        img = Image.open(img)
    if isinstance(img, Image.Image):
        if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
            img = img.convert("RGBA")
            bg = Image.new("RGBA", img.size, (255, 255, 255, 255))
            img = Image.alpha_composite(bg, img)
        img = np.asarray(img.convert("L"))
    a = np.asarray(img)
    if a.ndim == 3:
        a = a[..., :3].mean(-1)
    a = a.astype(np.float32)
    if a.max() <= 1.0 + 1e-6 and a.dtype != np.uint8:
        a = a * 255.0
    return a


def binarize(gray: np.ndarray, ink_is_dark: bool | None = None) -> np.ndarray:
    """Otsu binarization -> bool mask (True = ink). Auto-detects polarity:
    ink is assumed to be the minority class."""
    import cv2
    g = np.clip(gray, 0, 255).astype(np.uint8)
    g = cv2.GaussianBlur(g, (3, 3), 0) if min(g.shape) >= 32 else g
    _, th = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    dark = th == 0
    if ink_is_dark is None:
        ink_is_dark = dark.mean() <= 0.5
    return dark if ink_is_dark else ~dark


def _remove_specks(mask: np.ndarray, min_frac: float = 0.002) -> np.ndarray:
    import cv2
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    if n <= 1:
        return mask
    total = stats[1:, cv2.CC_STAT_AREA].sum()
    keep = np.zeros(n, bool)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= max(2, min_frac * total)
    return keep[lab]


def clean_mask(mask: np.ndarray, border_frac: float = 0.3, near: float = 0.3) -> np.ndarray:
    """Remove scanning debris: tiny specks, small components touching the image
    border (bleed from neighbouring boxes / ruling lines) and small components far
    from the main ink mass. Small marks near the character (anusvara, visarga,
    dots) are kept."""
    import cv2
    m = np.asarray(mask, bool)
    n, lab, st, cen = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
    if n <= 2:
        return m
    H, W = m.shape
    area = st[1:, cv2.CC_STAT_AREA].astype(float)
    amax = area.max()
    x0, y0 = st[1:, cv2.CC_STAT_LEFT], st[1:, cv2.CC_STAT_TOP]
    x1, y1 = x0 + st[1:, cv2.CC_STAT_WIDTH], y0 + st[1:, cv2.CC_STAT_HEIGHT]
    touches = (x0 <= 1) | (y0 <= 1) | (x1 >= W - 1) | (y1 >= H - 1)
    cw, ch = (x1 - x0).astype(float), (y1 - y0).astype(float)
    # ruling-line fragments: flat, wide, nearly straight horizontal components
    fill = area / np.maximum(cw * ch, 1)
    linelike = (ch <= np.maximum(3, 0.14 * cw)) & (cw >= 0.15 * max(H, W))
    nonline = ~linelike & (area >= 0.08 * amax)
    if nonline.any():
        ny0, ny1 = y0[nonline].min(), y1[nonline].max()
        cyl = (y0 + y1) / 2
        span = ny1 - ny0
        linelike &= (cyl < ny0 + 0.12 * span) | (cyl > ny1 - 0.12 * span)
    else:
        linelike[:] = False
    touches |= linelike
    border_frac = np.where(linelike, np.inf, border_frac)
    core = (area >= 0.08 * amax) & ~(touches & (area < border_frac * amax))
    if not core.any():
        core = area == amax
    bx0, by0, bx1, by1 = x0[core].min(), y0[core].min(), x1[core].max(), y1[core].max()
    D = max(bx1 - bx0, by1 - by0)
    keep = np.zeros(n, bool)
    for i in range(n - 1):
        if core[i]:
            keep[i + 1] = True
            continue
        if area[i] < max(2.0, 0.002 * area.sum()):
            continue
        if touches[i] and area[i] < border_frac[i] * amax:
            continue
        cx, cy = cen[i + 1]
        dx = max(bx0 - cx, 0, cx - bx1)
        dy = max(by0 - cy, 0, cy - by1)
        if max(dx, dy) <= near * D:
            keep[i + 1] = True
    return keep[lab]


def mask_to_input(mask: np.ndarray, size: int = SIZE, box: int = BOX,
                  line_width: float = LINE_WIDTH) -> np.ndarray:
    """Bool ink mask (any resolution / any stroke width) -> contract input.

    Crop to ink bbox, scale so that max side = 52 px (aspect preserved), center in
    64x64, then normalize stroke width: skeletonize at the target scale (rendered at
    4x supersampling) and redraw the skeleton with the reference distance-ramp so the
    stroke profile matches rasterize()."""
    import cv2
    from skimage.morphology import skeletonize

    mask = np.asarray(mask, bool)
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return np.zeros((size, size), np.float32)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    crop = mask[y0:y1, x0:x1].astype(np.uint8) * 255
    h, w = crop.shape
    # pixel-extent bbox: the skeleton will be ~half a stroke width inside; we fit the
    # skeleton bbox to the box afterwards, matching how strokes (centerlines) are fit.
    SS = 4
    target = box * SS
    sc = target / max(h, w)
    nh, nw = max(1, int(round(h * sc))), max(1, int(round(w * sc)))
    big = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_AREA if sc < 1 else cv2.INTER_LINEAR) > 127
    pad = 4
    big = np.pad(big, pad)
    # close tiny holes / smooth before skeletonizing
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    big = cv2.morphologyEx(big.astype(np.uint8), cv2.MORPH_CLOSE, k) > 0
    sk = skeletonize(big)
    py, px = np.nonzero(sk)
    if len(px) == 0:
        py, px = np.nonzero(big)
    # skeleton pixels -> dots in a supersampled point cloud; fit centerline bbox to box
    pts = np.stack([px + 0.5, py + 0.5], 1).astype(np.float64)
    mn = pts.min(0)
    wh = pts.max(0) - mn
    s = max(wh.max(), 1e-6)
    scale = box / s
    off = (size - wh * scale) / 2.0
    P = (pts - mn) * scale + off
    # draw: distance from each pixel center to nearest skeleton point. Skeleton points
    # are dense (spacing <= 1/SS * scale px), so point distance ~= segment distance.
    return _dots_to_image(P, size, line_width)


def _dots_to_image(P: np.ndarray, size: int, line_width: float) -> np.ndarray:
    import cv2
    # rasterize nearest-distance via a fine distance transform (8x) for exactness-ish
    F = 8
    canvas = np.ones((size * F, size * F), np.uint8)
    q = np.floor(P * F).astype(int)
    q = np.clip(q, 0, size * F - 1)
    canvas[q[:, 1], q[:, 0]] = 0
    dt = cv2.distanceTransform(canvas, cv2.DIST_L2, 5) / F
    # sample at pixel centers
    c = (np.arange(size) * F + F // 2)
    d = dt[np.ix_(c, c)]
    r = line_width / 2.0
    return np.clip(r + 0.5 - d, 0.0, 1.0).astype(np.float32)


def image_to_input(img, ink_is_dark: bool | None = None, clean: bool = True) -> np.ndarray:
    """Offline image (path, PIL image or array; any polarity) -> (64,64) float32."""
    gray = _to_gray(img)
    mask = binarize(gray, ink_is_dark)
    mask = clean_mask(mask) if clean else _remove_specks(mask)
    return mask_to_input(mask)


def to_uint8(x: np.ndarray) -> np.ndarray:
    return np.clip(np.round(x * 255.0), 0, 255).astype(np.uint8)
