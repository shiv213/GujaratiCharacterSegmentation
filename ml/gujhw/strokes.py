"""Convert a rendered glyph image into pen strokes (centerline polylines).

skeletonize -> pixel graph -> trace edges between endpoints/junctions -> prune
short spurs -> merge edges through junctions by smallest turning angle ->
Douglas-Peucker simplify. Blob-like components (dots, anusvara, visarga) become
single-point strokes.
"""
from __future__ import annotations

import numpy as np

NB = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


def _rdp(pts: np.ndarray, eps: float) -> np.ndarray:
    if len(pts) < 3:
        return pts
    a, b = pts[0], pts[-1]
    ab = b - a
    L = np.hypot(*ab)
    if L < 1e-9:
        d = np.hypot(*(pts - a).T)
    else:
        d = np.abs(ab[0] * (pts[:, 1] - a[1]) - ab[1] * (pts[:, 0] - a[0])) / L
    i = int(np.argmax(d))
    if d[i] > eps:
        left = _rdp(pts[: i + 1], eps)
        right = _rdp(pts[i:], eps)
        return np.concatenate([left[:-1], right], 0)
    return np.stack([a, b])


def _trace_graph(sk: np.ndarray):
    """Return list of pixel paths [(r,c),...] covering every skeleton pixel."""
    H, W = sk.shape
    pix = set(zip(*np.nonzero(sk)))

    def nbrs(p):
        r, c = p
        out = []
        for dr, dc in NB:
            q = (r + dr, c + dc)
            if q in pix:
                out.append(q)
        return out

    deg = {p: len(nbrs(p)) for p in pix}
    nodes = {p for p, d in deg.items() if d != 2}
    visited_edges = set()
    paths = []

    def ekey(a, b):
        return (a, b) if a < b else (b, a)

    for n in nodes:
        for q in nbrs(n):
            if ekey(n, q) in visited_edges:
                continue
            path = [n, q]
            visited_edges.add(ekey(n, q))
            prev, cur = n, q
            while cur not in nodes:
                nxt = [x for x in nbrs(cur) if x != prev and ekey(cur, x) not in visited_edges]
                if not nxt:
                    break
                # prefer 4-connected continuation
                nxt.sort(key=lambda x: abs(x[0] - cur[0]) + abs(x[1] - cur[1]))
                visited_edges.add(ekey(cur, nxt[0]))
                prev, cur = cur, nxt[0]
                path.append(cur)
            paths.append(path)
        if deg[n] == 0:
            paths.append([n])
    # pure cycles (no nodes)
    covered = {p for path in paths for p in path}
    for p in pix:
        if p in covered:
            continue
        path = [p]
        prev, cur = None, p
        covered.add(p)
        while True:
            nxt = [x for x in nbrs(cur) if x != prev and x not in covered]
            if not nxt:
                # close loop
                if prev is not None and p in nbrs(cur) and len(path) > 2:
                    path.append(p)
                break
            prev, cur = cur, nxt[0]
            covered.add(cur)
            path.append(cur)
        paths.append(path)
    return paths


def _merge_paths(paths, junction_tol: float):
    """Greedily join paths whose endpoints meet at a junction with a smooth continuation."""
    paths = [np.asarray(p, float) for p in paths]

    def direction(p, at_end):
        k = min(len(p) - 1, 6)
        if k <= 0:
            return None
        if at_end:
            v = p[-1] - p[-1 - k]
        else:
            v = p[0] - p[k]
        n = np.hypot(*v)
        return v / n if n > 1e-9 else None

    changed = True
    while changed:
        changed = False
        best = None
        for i in range(len(paths)):
            for j in range(len(paths)):
                if i == j:
                    continue
                for ei in (True, False):
                    for sj in (True, False):
                        pi, pj = paths[i], paths[j]
                        a = pi[-1] if ei else pi[0]
                        b = pj[0] if sj else pj[-1]
                        if np.hypot(*(a - b)) > junction_tol:
                            continue
                        di = direction(pi, ei)
                        dj = direction(pj, not sj)  # direction pointing into pj from the joint
                        if di is None or dj is None:
                            continue
                        # continuing straight: outgoing dir of pi ~ -(dir of pj end at joint)
                        cos = -float(di @ dj)
                        if cos > 0.7 and (best is None or cos > best[0]):
                            best = (cos, i, j, ei, sj)
        if best is not None:
            _, i, j, ei, sj = best
            pi = paths[i] if ei else paths[i][::-1]
            pj = paths[j] if sj else paths[j][::-1]
            merged = np.concatenate([pi, pj[1:]], 0)
            paths = [p for k, p in enumerate(paths) if k not in (i, j)] + [merged]
            changed = True
    return paths


def glyph_to_strokes(cov: np.ndarray, target: int = 96, rdp_eps: float = 0.6):
    """cov: float coverage image (ink=1). Returns list of (n,2) float32 arrays
    with (x, y) in a unit box (max side of the centerline bbox = 1), or [] on failure."""
    import cv2
    from skimage.morphology import skeletonize

    m = (cov > 0.5).astype(np.uint8)
    if m.sum() == 0:
        return []
    h, w = m.shape
    s = target / max(h, w)
    m = cv2.resize(m * 255, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_LINEAR) > 127
    m = np.pad(m, 3).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    dist = cv2.distanceTransform(m, cv2.DIST_L2, 5)
    n, lab = cv2.connectedComponents(m, connectivity=8)
    sk = skeletonize(m > 0)
    strokes = []
    thick_all = 2 * float(np.median(dist[sk])) if sk.any() else 2.0
    for ci in range(1, n):
        comp = lab == ci
        csk = sk & comp
        maxd = float(dist[comp].max())
        area = comp.sum()
        ys, xs = np.nonzero(comp)
        extent = max(ys.max() - ys.min(), xs.max() - xs.min()) + 1
        # blob (dot): extent is not much larger than its own thickness
        if extent < 2.6 * maxd or csk.sum() < 2:
            cy, cx = ys.mean(), xs.mean()
            strokes.append(np.array([[cx, cy]], float))
            continue
        paths = _trace_graph(csk)
        paths = [np.asarray(p, float)[:, ::-1] for p in paths]  # (x,y)
        # prune spurs: short paths that have a free end
        thick = max(2 * maxd, thick_all) if maxd > 0 else thick_all
        endpoints = {}
        for p in paths:
            for e in (tuple(p[0]), tuple(p[-1])):
                endpoints[e] = endpoints.get(e, 0) + 1

        def plen(p):
            return float(np.sum(np.hypot(*np.diff(p, axis=0).T))) if len(p) > 1 else 0.0

        def is_free(e):
            r, c = int(e[1]), int(e[0])
            cnt = 0
            for dr, dc in NB:
                rr, cc = r + dr, c + dc
                if 0 <= rr < csk.shape[0] and 0 <= cc < csk.shape[1] and csk[rr, cc]:
                    cnt += 1
            return cnt <= 1

        if len(paths) > 1:
            kept = []
            for p in paths:
                free0, free1 = is_free(p[0]), is_free(p[-1])
                if (free0 ^ free1) and plen(p) < 0.9 * thick:
                    continue
                kept.append(p)
            paths = kept or paths
        paths = _merge_paths(paths, junction_tol=2.5)
        for p in paths:
            if len(p) >= 2:
                # light smoothing of pixel staircase
                if len(p) >= 5:
                    k = np.array([1, 2, 3, 2, 1], float)
                    k /= k.sum()
                    closed = np.hypot(*(p[0] - p[-1])) < 1.5
                    pp = np.pad(p, ((2, 2), (0, 0)), mode="wrap" if closed else "edge")
                    sm = np.stack([np.convolve(pp[:, d], k, mode="valid") for d in range(2)], 1)
                    sm[0], sm[-1] = p[0], p[-1]
                    p = sm
                p = _rdp(p, rdp_eps)
            strokes.append(p)
    if not strokes:
        return []
    allp = np.concatenate(strokes, 0)
    mn = allp.min(0)
    sz = max(float((allp.max(0) - mn).max()), 1e-6)
    return [((p - mn) / sz).astype(np.float32) for p in strokes]
