"""Tie-line levelling: a least-squares adjustment over the intersection network.

A tie line crosses every traverse it meets, and each crossing is an independent
observation of the same patch of ground at two different times. The misfit between
them is drift - diurnal, instrumental, or both. Solving the whole network at once
distributes that drift back onto the lines that caused it.

This matters most when there is no local base station. Tie-line levelling is the
recognised substitute (Inter-Society UAV Guidelines, section 11.4), and it is the
only diurnal control a survey has if nothing was recording on the ground. It is
also why the guidelines ask for a tie every five to ten traverses rather than a
token few: the correction is only as good as the network is connected.

The adjustment
--------------
For a crossing k between lines i and j, with observed values v_i, v_j and
corrections c(s) applied along each line,

    (v_i + c_i(s_ik)) - (v_j + c_j(s_jk)) = 0

with c(s) = a + b*s for order 1 (a constant offset plus a drift along the line),
or c(s) = a for order 0. Stacking every crossing gives an over-determined linear
system solved by damped least squares.

The system is rank deficient by exactly one: adding the same constant to every
line changes no crossing. A datum constraint removes it, and the tie lines carry
that datum because they are flown quickly and drift least.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.sparse.linalg import lsqr


# --------------------------------------------------------------------------
# geometry
# --------------------------------------------------------------------------
def line_azimuth(sub: pd.DataFrame) -> float:
    """Azimuth of a line from its endpoints, degrees clockwise from north, mod 180."""
    e, n = sub.e.values, sub.n.values
    return float(np.degrees(np.arctan2(e[-1] - e[0], n[-1] - n[0])) % 180.0)


def angular_sep(a: float, b: float) -> float:
    """Separation between two mod-180 azimuths, in degrees."""
    d = abs(float(a) - float(b)) % 180.0
    return min(d, 180.0 - d)


def line_evidence(g: pd.DataFrame, by: str = "line") -> pd.DataFrame:
    """Per-line geometry: azimuth, length, and how far it reaches across strike.

    Across-strike span is the discriminating measurement. A tie line exists to
    cross traverses, so it must reach across them; a transit between flights or a
    turn at a line end can sit at any heading and any length, but it does not
    span. Length alone is not enough - a long diagonal transit is still not a tie.
    """
    rows = []
    for k, s in g.groupby(by):
        if len(s) < 4:
            continue
        s = s.sort_values("t") if "t" in s.columns else s
        e, n = s.e.values, s.n.values
        v = np.array([e[-1] - e[0], n[-1] - n[0]], float)
        L = float(np.hypot(*v))
        rows.append({"line": int(k), "n_samples": int(len(s)),
                     "azimuth": line_azimuth(s), "length_m": L,
                     "vec_e": v[0], "vec_n": v[1]})
    return pd.DataFrame(rows)


def dominant_azimuth(ev: pd.DataFrame, top_frac: float = 0.5) -> float:
    """Traverse direction, from the longest lines only.

    Fragments and transits are short and point anywhere; letting them vote drags
    the estimate off the direction the survey was actually flown. Doubling the
    angle makes mod-180 azimuths circular-averageable.
    """
    if not len(ev):
        return 0.0
    cut = ev.length_m.quantile(1.0 - top_frac)
    long = ev[ev.length_m >= cut]
    long = long if len(long) >= 2 else ev
    ang = np.radians(2 * long.azimuth.values)
    w = long.length_m.values
    return float(np.degrees(np.arctan2((w * np.sin(ang)).sum(),
                                       (w * np.cos(ang)).sum()) / 2) % 180.0)


def detect_ties(g: pd.DataFrame, by: str = "line", tol_deg: float = 30.0,
                tie_ids=None, min_span_frac: float = 0.6,
                group_tol_deg: float = 25.0, tie_groups: int = 1) -> dict:
    """Find the tie lines in a survey, with the evidence for each decision.

    Four tests, in order of how much they discriminate:

      heading   a tie runs across the traverses, not with them
      span      it reaches across the block; a stub or a diagonal transit does not
      grouping  real ties agree with each other on heading, because they were
                planned together. A set of candidates pointing every which way is
                a set of turns, not a tie network. `tie_groups` is how many such
                headings to accept: one for a block flown as a single grid, more
                where the block was flown as adjacent segments and each carries
                its own tie network on its own heading.
      coverage  checked later, against the actual crossings

    Every line keeps its measurements whatever the verdict, so a decision can be
    audited rather than taken on trust.
    """
    ev = line_evidence(g, by)
    out = {"traverses": [], "ties": [], "azimuth": None, "tie_azimuth": None,
           "line_azimuth": {}, "evidence": []}
    if not len(ev):
        return out

    ev["azimuth"] = ev.azimuth.astype(float)
    out["line_azimuth"] = dict(zip(ev.line.astype(int), ev.azimuth))

    if tie_ids:
        want = set(int(x) for x in tie_ids)
        ev["is_tie"] = ev.line.isin(want)
        ev["verdict"] = np.where(ev.is_tie, "tie (named in config)", "traverse")
        trav_az = dominant_azimuth(ev[~ev.is_tie]) if (~ev.is_tie).any() else 0.0
    else:
        trav_az = dominant_azimuth(ev)
        ev["az_sep"] = [angular_sep(a, trav_az) for a in ev.azimuth]

        # extent of the whole survey across strike - what a tie has to span
        along, across = _unit_axes(trav_az)
        pts = np.column_stack([g.e.values, g.n.values])
        block_width = float(np.ptp(pts @ across))
        ev["across_span_m"] = np.abs(ev.vec_e * across[0] + ev.vec_n * across[1])
        ev["span_frac"] = ev.across_span_m / max(block_width, 1e-9)

        crosswise = ev.az_sep > tol_deg
        spans = ev.span_frac >= min_span_frac
        cand = ev[crosswise & spans]

        keep = set()
        remaining = cand
        for round_ in range(max(1, int(tie_groups))):
            # do the candidates agree with each other? take the largest group
            if not len(remaining):
                break
            best = []
            for a in remaining.azimuth:
                grp = [int(k) for k, b in zip(remaining.line, remaining.azimuth)
                       if angular_sep(a, b) <= group_tol_deg]
                if len(grp) > len(best):
                    best = grp
            # a lone candidate is a tie if it is the only one there is; a lone
            # candidate on a second heading is a transit
            if len(best) < (1 if round_ == 0 else 2):
                break
            keep |= set(best)
            # a block flown as adjacent segments has one tie network per segment,
            # and the segments have different headings. Take the next largest group too,
            # rather than levelling one segment and calling the other a transit.
            remaining = remaining[~remaining.line.isin(best)]

        ev["is_tie"] = ev.line.isin(keep)
        verdict = []
        for r in ev.itertuples(index=False):
            if r.is_tie:
                verdict.append("tie")
            elif r.az_sep <= tol_deg:
                verdict.append("traverse")
            elif r.span_frac < min_span_frac:
                verdict.append(f"crosswise but spans only "
                               f"{100 * r.span_frac:.0f}% of the block")
            else:
                verdict.append("crosswise, but does not share a heading "
                               "with the other candidates")
        ev["verdict"] = verdict
        out["block_width_m"] = block_width

    ties = sorted(ev.loc[ev.is_tie, "line"].astype(int).tolist())
    trav = sorted(ev.loc[~ev.is_tie, "line"].astype(int).tolist())
    out.update(traverses=trav, ties=ties, azimuth=float(trav_az),
               tie_azimuth=(float(np.median(ev.loc[ev.is_tie, "azimuth"]))
                            if ties else None),
               evidence=ev.drop(columns=["vec_e", "vec_n"]).to_dict("records"))
    return out


def _unit_axes(azimuth_deg: float):
    th = np.radians(azimuth_deg)
    along = np.array([np.sin(th), np.cos(th)])
    return along, np.array([along[1], -along[0]])


def classify_lines(g: pd.DataFrame, by: str = "line", tol_deg: float = 30.0,
                   tie_ids=None, min_span_frac: float = 0.6,
                   tie_groups: int = 1) -> dict:
    """Split lines into traverses and ties. See `detect_ties` for the reasoning."""
    return detect_ties(g, by=by, tol_deg=tol_deg, tie_ids=tie_ids,
                       min_span_frac=min_span_frac, tie_groups=tie_groups)


def _linestrings(g: pd.DataFrame, ids, by: str = "line"):
    from shapely.geometry import LineString
    out = {}
    for k in ids:
        s = g[g[by] == k]
        s = s.sort_values("t") if "t" in s.columns else s
        pts = np.column_stack([s.e.values, s.n.values])
        if len(pts) >= 2:
            out[int(k)] = (LineString(pts), s)
    return out


def _sample_at(sub: pd.DataFrame, geom, point, col: str, max_gap_m: float):
    """Value on a line at a crossing, plus normalised distance along the line."""
    e, n = sub.e.values, sub.n.values
    d = np.hypot(e - point.x, n - point.y)
    i = int(np.argmin(d))
    if d[i] > max_gap_m:
        return None
    v = sub[col].values.astype(float)
    j = i + 1 if (i + 1 < len(d) and (i == 0 or d[i + 1] <= d[i - 1])) else i - 1
    if 0 <= j < len(d):
        seg = d[i] + d[j]
        w = 0.0 if seg <= 0 else d[i] / seg
        val = float(v[i] * (1 - w) + v[j] * w)
    else:
        val = float(v[i])
    if not np.isfinite(val):
        return None
    s = float(geom.project(point) / max(geom.length, 1e-9))
    return val, float(np.clip(s, 0.0, 1.0))


def intersections(g: pd.DataFrame, traverses, ties, col: str, by: str = "line",
                  max_gap_m: float = 25.0) -> pd.DataFrame:
    """Every traverse-tie crossing, with the interpolated value on each line.

    A crossing is only usable if both lines have a sample close to it; a tie that
    crosses a gap in a traverse would otherwise contribute an interpolated value
    over ground neither line actually measured.
    """
    from shapely.strtree import STRtree

    cols = ["tie", "traverse", "e", "n", "v_tie", "v_trav", "misfit",
            "s_tie", "s_trav"]
    T = _linestrings(g, traverses, by)
    K = _linestrings(g, ties, by)
    if not T or not K:
        return pd.DataFrame(columns=cols)

    tie_keys = list(K)
    tree = STRtree([K[k][0] for k in tie_keys])

    rows = []
    for tk, (tgeom, tsub) in T.items():
        for idx in tree.query(tgeom):
            kk = tie_keys[int(idx)]
            kgeom, ksub = K[kk]
            inter = tgeom.intersection(kgeom)
            if inter.is_empty:
                continue
            pts = ([inter] if inter.geom_type == "Point"
                   else list(getattr(inter, "geoms", [])))
            for p in pts:
                if p.geom_type != "Point":
                    continue
                a = _sample_at(tsub, tgeom, p, col, max_gap_m)
                b = _sample_at(ksub, kgeom, p, col, max_gap_m)
                if a is None or b is None:
                    continue
                rows.append({"tie": kk, "traverse": tk, "e": p.x, "n": p.y,
                             "v_tie": b[0], "v_trav": a[0],
                             "misfit": a[0] - b[0],
                             "s_tie": b[1], "s_trav": a[1]})
    return pd.DataFrame(rows, columns=cols)


# --------------------------------------------------------------------------
# the adjustment
# --------------------------------------------------------------------------
def solve_network(cross: pd.DataFrame, traverses, ties, order: int = 1,
                  damp: float = 1e-2, tie_order: int | None = None) -> dict:
    """Least-squares corrections per line from the crossing network.

    Returns polynomial coefficients in normalised along-line distance for every
    line. Lines with no crossings get zero and are reported as orphans rather
    than being quietly left at whatever their neighbours implied.
    """
    lines = [int(k) for k in list(traverses) + list(ties)]
    if not len(cross):
        return {"coef": {k: [0.0] for k in lines}, "n_crossings": 0,
                "orphans": lines, "order": order,
                "tie_order": order if tie_order is None else tie_order}

    tie_order = order if tie_order is None else tie_order
    tie_set = set(int(k) for k in ties)
    p_tr, p_ti = order + 1, tie_order + 1

    start, ncol = {}, 0
    for k in lines:
        start[k] = ncol
        ncol += p_ti if k in tie_set else p_tr

    rows, cols, vals, rhs = [], [], [], []
    r = 0
    for x in cross.itertuples(index=False):
        ti, tr = int(x.tie), int(x.traverse)
        if ti not in start or tr not in start:
            continue
        for k, s, sign in ((tr, float(x.s_trav), +1.0), (ti, float(x.s_tie), -1.0)):
            p = p_ti if k in tie_set else p_tr
            base = start[k]
            for q in range(p):
                rows.append(r)
                cols.append(base + q)
                vals.append(sign * (s ** q))
        rhs.append(-float(x.misfit))
        r += 1

    # Datum: the tie network carries the level, so its mean offset is held at
    # zero. A disconnected network needs one constraint PER component, or the
    # system is rank deficient by the number of components and the solver picks
    # an arbitrary level for each. Constraining them does not connect them - it
    # only makes the solve well posed, and the caller is warned separately.
    comps = network_components(cross)["components"] or [list(tie_set)]
    for grp in comps:
        grp_ties = [k for k in grp if k in tie_set]
        if not grp_ties:
            continue
        for k in grp_ties:
            rows.append(r)
            cols.append(start[k])
            vals.append(1.0 / len(grp_ties))
        rhs.append(0.0)
        r += 1

    A = sp.csr_matrix((vals, (rows, cols)), shape=(r, ncol))
    sol = lsqr(A, np.asarray(rhs, float), damp=damp, atol=1e-12, btol=1e-12)[0]

    seen = set(cross.tie.astype(int)) | set(cross.traverse.astype(int))
    coef = {}
    for k in lines:
        p = p_ti if k in tie_set else p_tr
        coef[k] = [float(x) for x in sol[start[k]:start[k] + p]]
    return {"coef": coef, "n_crossings": int(len(cross)),
            "orphans": sorted(set(lines) - seen),
            "order": order, "tie_order": tie_order,
            **network_components(cross)}


def network_components(cross: pd.DataFrame) -> dict:
    """Is the crossing network one connected graph, or several?

    This is the trap when a large survey is flown as a set of separate missions,
    each with its own ties. Every block levels beautifully inside itself and there
    is nothing relating one block to the next: the adjustment has no equation
    linking them, so their datums float independently and the merged grid shows
    steps at the mission boundaries.

    A single tie crossing a boundary is enough to fuse two components. Nothing
    about the mission structure matters to the adjustment - only whether the graph
    of crossings is connected.
    """
    from scipy.sparse.csgraph import connected_components

    if cross is None or not len(cross):
        return {"n_components": 0, "connected": False, "components": []}
    nodes = sorted(set(cross.tie.astype(int)) | set(cross.traverse.astype(int)))
    idx = {k: i for i, k in enumerate(nodes)}
    r = [idx[int(a)] for a in cross.traverse]
    c = [idx[int(b)] for b in cross.tie]
    n = len(nodes)
    adj = sp.coo_matrix((np.ones(len(r)), (r, c)), shape=(n, n))
    n_comp, label = connected_components(adj, directed=False)
    groups = [sorted(int(nodes[i]) for i in np.where(label == g)[0])
              for g in range(n_comp)]
    groups.sort(key=len, reverse=True)
    return {"n_components": int(n_comp), "connected": bool(n_comp == 1),
            "components": groups,
            "largest_component_frac": float(len(groups[0]) / n) if groups else 0.0}


def apply_corrections(g: pd.DataFrame, coef: dict, col: str, out: str,
                      by: str = "line") -> pd.DataFrame:
    """Apply each line's polynomial correction along its own length."""
    g = g.copy()
    v = g[col].values.astype(float).copy()
    for k, idx in g.groupby(by).indices.items():
        c = coef.get(int(k))
        if not c:
            continue
        sub = g.iloc[idx]
        order_idx = (np.argsort(sub["t"].values) if "t" in sub.columns
                     else np.arange(len(idx)))
        e = sub.e.values[order_idx]
        n = sub.n.values[order_idx]
        d = np.r_[0.0, np.cumsum(np.hypot(np.diff(e), np.diff(n)))]
        s = d / max(d[-1], 1e-9)
        corr = np.zeros_like(s)
        for q, a in enumerate(c):
            corr = corr + a * s ** q
        back = np.empty_like(corr)
        back[order_idx] = corr
        v[idx] = v[idx] + back
    g[out] = v
    return g


def misfit_stats(cross: pd.DataFrame) -> dict:
    if cross is None or not len(cross):
        return {"n": 0}
    m = cross["misfit"].values.astype(float)
    m = m[np.isfinite(m)]
    if not m.size:
        return {"n": 0}
    return {"n": int(m.size), "mean_abs_nT": float(np.abs(m).mean()),
            "rms_nT": float(np.sqrt((m ** 2).mean())),
            "std_nT": float(m.std()),
            "p90_abs_nT": float(np.percentile(np.abs(m), 90)),
            "max_abs_nT": float(np.abs(m).max())}


# --------------------------------------------------------------------------
# orphans: lines the tie network cannot reach
# --------------------------------------------------------------------------
def level_orphans(g: pd.DataFrame, col: str, orphans, radius: float,
                  min_pairs: int = 8, by: str = "line", fallback: str = "keep",
                  max_scatter_nT: float | None = None,
                  max_iter: int = 5) -> tuple[pd.DataFrame, dict]:
    """Shift lines that crossed no tie onto the levelled network around them.

    A traverse or boundary leg that crosses no tie line gets no network correction
    and would otherwise sit at whatever offset its flight left it with. Where a
    line like that has levelled neighbours within `radius` (parallel traverses,
    a tie passing close by) it is shifted by the median difference to them, in
    passes, so an orphan that only touches other orphans is reached once they
    have been corrected. Anything still without control follows `fallback`:
    'keep' leaves it in the survey unlevelled and says so, 'drop' removes it.
    Only a constant shift is applied - the neighbours are not a crossing network
    and cannot support a drift term. An orphan whose scatter against its
    neighbours after the shift exceeds `max_scatter_nT` does not fit the survey
    around it (a step or drift within the line) and is dropped rather than
    gridded, when that threshold is set.
    """
    from scipy.spatial import cKDTree
    g = g.copy()
    orphans = [int(k) for k in orphans]
    info = {"radius_m": float(radius), "min_pairs": int(min_pairs),
            "fallback": fallback, "corrected": [], "uncontrolled": [], "dropped": []}
    if not orphans:
        return g, info
    pending = set(orphans)
    controlled = ~g[by].isin(pending).values
    for _ in range(max_iter):
        if not pending or controlled.sum() < min_pairs:
            break
        tree = cKDTree(np.c_[g.e.values[controlled], g.n.values[controlled]])
        vref = g[col].values[controlled]
        done = []
        for ln in sorted(pending):
            idx = np.where(g[by].values == ln)[0]
            d, j = tree.query(np.c_[g.e.values[idx], g.n.values[idx]], k=3,
                              distance_upper_bound=radius)
            ok = np.isfinite(d[:, 0])
            if ok.sum() < min_pairs:
                continue
            valid = np.isfinite(d)                       # missing neighbours: d=inf, j=len(vref)
            vals = np.where(valid, vref[np.minimum(j, len(vref) - 1)], np.nan)
            ref = np.nanmean(vals[ok], axis=1)
            diff = g[col].values[idx][ok] - ref
            shift = -float(np.median(diff))
            g.loc[g.index[idx], col] = g[col].values[idx] + shift
            rec = {"line": ln, "src": str(g.src.values[idx[0]]),
                   "n": int(len(idx)), "pairs": int(ok.sum()),
                   "shift_nT": shift, "scatter_nT": float(np.std(diff))}
            if max_scatter_nT is not None and rec["scatter_nT"] > max_scatter_nT:
                rec["reason"] = (f"scatter {rec['scatter_nT']:.1f} nT against levelled "
                                 f"neighbours after a {shift:+.1f} nT shift exceeds "
                                 f"{max_scatter_nT:.1f} nT: the line does not fit the "
                                 "survey around it")
                info["dropped"].append(rec)
                done.append(ln)
                continue
            info["corrected"].append(rec)
            done.append(ln)
        if not done:
            break
        for ln in done:
            pending.discard(ln)
        bad = [r["line"] for r in info["dropped"]]
        controlled = ~(g[by].isin(pending) | g[by].isin(bad)).values
    for ln in sorted(pending):
        idx = np.where(g[by].values == ln)[0]
        rec = {"line": ln, "src": str(g.src.values[idx[0]]), "n": int(len(idx))}
        if fallback == "drop":
            info["dropped"].append(rec)
        else:
            info["uncontrolled"].append(rec)
    if info["dropped"]:
        g = g[~g[by].isin([r["line"] for r in info["dropped"]])].reset_index(drop=True)
    return g, info


# --------------------------------------------------------------------------
# entry point
# --------------------------------------------------------------------------
def level(g: pd.DataFrame, col: str, out: str = "lev", by: str = "line",
          order: int = 1, tie_order: int = 0, damp: float = 1e-2,
          tol_deg: float = 30.0, tie_ids=None, max_gap_m: float = 25.0,
          min_crossings: int = 3, min_coverage: float = 0.7,
          min_span_frac: float = 0.6, tie_groups: int = 1):
    """Tie-line levelling, or a clear refusal when there are no ties to level to.

    Refuses rather than half-works. A partial or spurious tie network is worse
    than none: it pins some lines and leaves others floating, and the survey ends
    up levelled to an arbitrary subset of itself.

    `min_span_frac` is how far across the block a line must reach to be believed as
    a tie. The default suits a block flown as one grid. A block flown as adjacent
    segments, each with its own tie network, has ties that legitimately span only
    their own segment - lower it to just under the segment fraction, and check the
    `evidence` table to be sure what is being let in is a tie and not a transit.
    """
    cls = classify_lines(g, by, tol_deg, tie_ids, min_span_frac=min_span_frac,
                         tie_groups=tie_groups)
    trav, ties = cls["traverses"], cls["ties"]
    qc = {"applied": False, "n_traverses": len(trav), "n_ties": len(ties),
          "traverse_azimuth": cls["azimuth"], "tie_azimuth": cls["tie_azimuth"],
          "block_width_m": cls.get("block_width_m"),
          "evidence": cls.get("evidence", [])}

    if not ties or not trav:
        qc["reason"] = ("no tie lines detected; without them a survey has no "
                        "independent diurnal control and levelling falls back to "
                        "the statistical method")
        g = g.copy()
        g[out] = g[col].values
        return g, qc

    cross = intersections(g, trav, ties, col, by, max_gap_m)
    qc["before"] = misfit_stats(cross)
    if not len(cross):
        qc["reason"] = "tie lines found but no usable intersections"
        g = g.copy()
        g[out] = g[col].values
        return g, qc

    # A line that is merely at a different heading is not a tie line. Transits
    # between flights, turns and stub fragments all sit crosswise to the traverses
    # and will be picked up by an azimuth test, then level the survey to nothing.
    # A tie earns the name by crossing enough traverses to constrain them.
    per_tie = cross.groupby("tie").size()
    good = [int(k) for k in per_tie.index if per_tie[k] >= min_crossings]
    dropped = sorted(set(int(k) for k in ties) - set(good))
    if dropped:
        qc["rejected_as_ties"] = dropped
        ties = good
        cross = cross[cross.tie.isin(good)]
        qc["before"] = misfit_stats(cross)
    if not ties or not len(cross):
        qc["reason"] = (f"candidate ties crossed fewer than {min_crossings} traverses "
                        "each, so they are line fragments rather than tie lines")
        g = g.copy()
        g[out] = g[col].values
        return g, qc

    covered = len(set(cross.traverse.astype(int)))
    coverage = covered / max(len(trav), 1)
    qc["traverse_coverage"] = float(coverage)
    if coverage < min_coverage:
        qc["reason"] = (f"only {covered} of {len(trav)} traverses cross a tie "
                        f"({100 * coverage:.0f}%); a partial network levels the "
                        "crossed lines against the uncrossed ones and makes the "
                        "survey worse")
        g = g.copy()
        g[out] = g[col].values
        return g, qc

    net = solve_network(cross, trav, ties, order, damp, tie_order)
    g = apply_corrections(g, net["coef"], col, out, by)
    after = intersections(g, trav, ties, out, by, max_gap_m)

    qc["n_components"] = net.get("n_components")
    qc["connected"] = net.get("connected")
    if not net.get("connected", True):
        qc["components"] = net.get("components")
        qc["component_warning"] = (
            f"the tie network is in {net['n_components']} disconnected pieces. "
            "Each piece is levelled internally but nothing relates one to another, "
            "so their datums float independently and the merged grid will step at "
            "the boundaries. One tie line crossing between them fixes it.")
    qc.update(applied=True, n_crossings=net["n_crossings"],
              orphan_lines=net["orphans"], order=order, tie_order=tie_order,
              after=misfit_stats(after),
              tie_to_traverse_ratio=(len(trav) / len(ties)) if ties else None)
    b = qc["before"].get("rms_nT")
    a = qc["after"].get("rms_nT")
    if b and a:
        qc["improvement"] = float(b / max(a, 1e-9))
    offsets = np.array([c[0] for c in net["coef"].values() if c])
    if offsets.size:
        qc["mean_abs_correction_nT"] = float(np.abs(offsets).mean())
        qc["max_abs_correction_nT"] = float(np.abs(offsets).max())
    return g, qc
