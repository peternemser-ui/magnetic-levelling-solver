"""Levelling: remove datum shifts between flights and lines, then decorrugate."""
from __future__ import annotations
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.ndimage import gaussian_filter, uniform_filter1d


def crossover_stats(g: pd.DataFrame, col: str, radius: float = 4.0,
                    min_dt_s: float = 120.0) -> dict:
    """Misfit between independent observations of the same ground position."""
    tree = cKDTree(np.c_[g.e, g.n])
    P = tree.query_pairs(radius, output_type="ndarray")
    if len(P) == 0:
        return {"n": 0}
    a, b = P[:, 0], P[:, 1]
    dt = np.abs((g.t.values[a] - g.t.values[b]).astype("timedelta64[s]").astype(float))
    keep = (g.line.values[a] != g.line.values[b]) & (dt > min_dt_s)
    a, b = a[keep], b[keep]
    if len(a) == 0:
        return {"n": 0}
    d = g[col].values[a] - g[col].values[b]
    # A robust scale as well as the standard deviation. A few dozen fourth-difference
    # spikes triple an RMS, and anything that sizes a rejection threshold off that
    # number ends up with a threshold too wide to reject anything.
    mad = 1.4826 * float(np.median(np.abs(d - np.median(d))))
    return {"n": int(len(d)), "std_nT": float(d.std()), "mean_abs_nT": float(np.abs(d).mean()),
            "rms_nT": float(np.sqrt((d ** 2).mean())),
            "p90_abs_nT": float(np.percentile(np.abs(d), 90)),
            "mad_nT": mad}


def level_flights(g: pd.DataFrame, col: str, out: str = "lev") -> tuple[pd.DataFrame, dict]:
    """Remove a constant datum offset per flight using overlap with the other flights."""
    g = g.copy()
    v = g[col].values.astype(float).copy()
    tree = cKDTree(np.c_[g.e, g.n])
    shifts = {}
    for _ in range(3):
        for src in g.src.unique():
            m = (g.src == src).values
            if m.sum() < 20 or (~m).sum() < 20:
                continue
            idx = np.where(m)[0]
            other = np.where(~m)[0]
            ot = cKDTree(np.c_[g.e.values[other], g.n.values[other]])
            dist, j = ot.query(np.c_[g.e.values[idx], g.n.values[idx]], k=1)
            ok = dist < 8.0
            if ok.sum() < 20:
                continue
            d = np.median(v[idx[ok]] - v[other[j[ok]]])
            v[idx] -= d * 0.5
            shifts[src] = shifts.get(src, 0.0) + d * 0.5
    g[out] = v - np.median(v) + np.median(g[col].values)
    return g, {k: float(round(x, 2)) for k, x in shifts.items()}


def level_lines(g: pd.DataFrame, col: str, out: str = "lev",
                order: int = 1, ref_smooth: float = 40.0) -> tuple[pd.DataFrame, dict]:
    """Statistical levelling: fit each line's departure from a smooth reference field.

    With no tie lines flown, the reference is built from all other lines by nearest
    neighbour, and a low-order polynomial in distance-along-line is removed from each.
    """
    g = g.copy()
    v = g[col].values.astype(float).copy()
    stats = []
    for _, idx in g.groupby("line").indices.items():
        other = np.setdiff1d(np.arange(len(g)), idx)
        if len(other) < 50 or len(idx) < 10:
            continue
        ot = cKDTree(np.c_[g.e.values[other], g.n.values[other]])
        dist, j = ot.query(np.c_[g.e.values[idx], g.n.values[idx]], k=8)
        w = 1.0 / np.maximum(dist, 0.5)
        ref = (v[other[j]] * w).sum(1) / w.sum(1)
        near = dist.min(1) < 20.0
        if near.sum() < 10:
            continue
        d = v[idx] - ref
        s = np.arange(len(idx), dtype=float)
        s = (s - s.mean()) / max(s.std(), 1)
        A = np.vander(s, order + 1)
        coef, *_ = np.linalg.lstsq(A[near], d[near], rcond=None)
        corr = A @ coef
        v[idx] -= corr
        stats.append(float(np.abs(corr).mean()))
    g[out] = v
    return g, {"lines_levelled": len(stats),
               "mean_abs_correction_nT": float(np.mean(stats)) if stats else 0.0}


def microlevel_grid(grid: np.ndarray, line_azimuth_deg: float, cell: float,
                    line_spacing: float, passes: int = 1,
                    along_wavelengths: float = 4.0,
                    across_wavelengths: float = 2.5) -> tuple[np.ndarray, np.ndarray]:
    """Decorrugation: strip residual line-parallel striping out of a grid.

    Levelling error has a distinctive spectral signature - it varies rapidly ACROSS the
    flight lines (at roughly the line spacing) but slowly ALONG them. A directional
    Fourier filter isolates exactly that quadrant of the wavenumber plane and subtracts
    it, which is the Oasis montaj MAGMAP microlevelling step. Doing this in the Fourier
    domain rather than by rotating the raster avoids interpolation artefacts and is
    exact at any line azimuth.
    """
    out = grid.astype(float).copy()
    mask = ~np.isfinite(out)
    filled = _fill(out)
    ny, nx = filled.shape
    py, px = ny // 3, nx // 3

    th = np.radians(line_azimuth_deg)
    # unit vectors in (easting, northing) = (column, row)
    u_along = np.array([np.sin(th), np.cos(th)])
    u_across = np.array([np.cos(th), -np.sin(th)])

    ky = 2 * np.pi * np.fft.fftfreq(ny + 2 * py, cell)
    kx = 2 * np.pi * np.fft.fftfreq(nx + 2 * px, cell)
    KX, KY = np.meshgrid(kx, ky)
    k_along = KX * u_along[0] + KY * u_along[1]
    k_across = KX * u_across[0] + KY * u_across[1]

    k_along_cut = 2 * np.pi / (along_wavelengths * line_spacing)
    k_across_cut = 2 * np.pi / (across_wavelengths * line_spacing)
    H = (np.exp(-(k_along / k_along_cut) ** 2) *
         (1.0 - np.exp(-(k_across / k_across_cut) ** 2)))
    H[0, 0] = 0.0

    total = np.zeros_like(filled)
    for _ in range(passes):
        p = np.pad(filled, ((py, py), (px, px)), mode="reflect")
        corr = np.real(np.fft.ifft2(np.fft.fft2(p) * H))[py:py + ny, px:px + nx]
        filled = filled - corr
        total = total + corr
    filled[mask] = np.nan
    total[mask] = np.nan
    return filled, total


def _fill(a: np.ndarray, iters: int = 60) -> np.ndarray:
    """Fill NaNs by diffusion so filters do not smear the survey edge."""
    out = a.copy()
    m = ~np.isfinite(out)
    if not m.any():
        return out
    out[m] = np.nanmean(out)
    for _ in range(iters):
        s = gaussian_filter(out, 2.0)
        out[m] = s[m]
    return out


def _rotate(a: np.ndarray, deg: float):
    """Rotate with reshape; scipy keeps the image centred, so the inverse must be
    cropped about the CENTRE, not the origin."""
    from scipy.ndimage import rotate
    return rotate(a, deg, reshape=True, order=1, mode="constant", cval=0.0), None


def _centre_crop(a: np.ndarray, shape) -> np.ndarray:
    """Take the centred sub-array of the requested shape, padding if it is too small."""
    out = a
    for ax, want in enumerate(shape):
        have = out.shape[ax]
        if have > want:
            start = (have - want) // 2
            out = np.take(out, np.arange(start, start + want), axis=ax)
        elif have < want:
            before = (want - have) // 2
            pad = [(0, 0)] * out.ndim
            pad[ax] = (before, want - have - before)
            out = np.pad(out, pad, mode="edge")
    return out


def drop_inconsistent_lines(g: pd.DataFrame, col: str, traverse_az: float,
                            radius: float = 12.0, k_sigma: float = 2.0,
                            floor_nT: float = 5.0, az_tol: float = 25.0,
                            min_pairs: int = 8, keep_lines=(),
                            policy: str = "reject_inconsistent") -> tuple[pd.DataFrame, dict]:
    """Reject off-azimuth lines that disagree with the traverses they cross.

    Departure and return-to-home legs are logged at survey speed and pass the line
    detector, but they are not survey lines: they climb, they turn, and they are
    outside the tie network. A leg that sits tens of nT off the traverses it crosses
    is a transit, and it drags the grid with it. Traverses are never dropped here.
    """
    g = g.copy()
    line_az = g.groupby("line").hdg.apply(
        lambda h: np.degrees(np.angle(np.exp(2j * np.radians(h.values)).mean())) / 2 % 180)
    off = np.abs((line_az - traverse_az + 90) % 180 - 90)
    trav_lines = set(line_az.index[off < az_tol]) | set(keep_lines)
    is_trav = g.line.isin(trav_lines).values
    if is_trav.sum() < 50 or (~is_trav).sum() == 0:
        return g, {"dropped": [], "threshold_nT": None}
    tree = cKDTree(np.c_[g.e.values[is_trav], g.n.values[is_trav]])
    vt = g[col].values[is_trav]
    xo = crossover_stats(g, col)
    # size the threshold off the robust scale, not the standard deviation: the
    # spikes that inflate an RMS are exactly what a transit leg hides behind. On
    # Block C the std-based threshold came out 22.6 nT and let a +43 nT outbound
    # ferry leg through as a survey line.
    scale = float(xo.get("mad_nT") or 0.0) or float(xo.get("std_nT", 0.0) or 0.0)
    thr = max(floor_nT, k_sigma * scale)
    dropped, kept = [], []
    for ln, idx in g[~is_trav].groupby("line").indices.items():
        idx = g[~is_trav].index.values[idx]
        d, j = tree.query(np.c_[g.e.values[idx], g.n.values[idx]], k=3)
        ok = d[:, 0] < radius
        if ok.sum() < min_pairs:
            continue
        diff = g[col].values[idx][ok] - vt[j[ok]].mean(1)
        med = float(np.median(diff))
        rec = {"line": int(ln), "src": str(g.src.values[idx[0]]), "n": int(len(idx)),
               "azimuth": float(line_az[ln]), "pairs": int(ok.sum()),
               "median_misfit_nT": med, "misfit_std_nT": float(np.std(diff))}
        # an offset must be both large against the survey's own crossover noise
        # and statistically clean (a transit leg is a smooth step, not scatter)
        se = float(np.std(diff)) / np.sqrt(max(ok.sum(), 1))
        rec["significant"] = bool(abs(med) > 3.0 * se)
        (dropped if (abs(med) > thr and rec["significant"]) else kept).append(rec)
    if policy == "reject_all":
        for ln in g[~is_trav].line.unique():
            if not any(r["line"] == int(ln) for r in dropped):
                idx = np.where(g.line.values == ln)[0]
                dropped.append({"line": int(ln), "src": str(g.src.values[idx[0]]),
                                "n": int(len(idx)), "azimuth": float(line_az[ln]),
                                "pairs": 0, "median_misfit_nT": float("nan"),
                                "reason": "off-azimuth, not a tie: policy reject_all"})
        kept = []
    bad = {r["line"] for r in dropped}
    g = g[~g.line.isin(bad)].reset_index(drop=True)
    return g, {"dropped": dropped, "kept_off_azimuth": len(kept), "threshold_nT": thr,
               "n_traverse_lines": len(trav_lines), "policy": policy}
