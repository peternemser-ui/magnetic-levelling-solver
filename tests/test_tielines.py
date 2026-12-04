"""Tie-line levelling.

Without a local base station this is the survey's only independent diurnal
control, so the tests plant a drift of known size and require it back. A levelling
routine that merely reduces crossover misfit is not enough - it must reduce it by
removing the thing that caused it, and leave the geology alone.
"""
import numpy as np
import pandas as pd
import pytest

from mlev import tielines as tie


# --------------------------------------------------------------------------
# a synthetic survey with a known field and a known drift
# --------------------------------------------------------------------------
def survey(n_trav=12, n_tie=3, spacing=25.0, length=300.0, step=10.0,
           field=lambda e, n: 0.0, offsets=None, drifts=None):
    """Traverses north-south, ties east-west, both sampled every `step` metres."""
    rows, t0 = [], pd.Timestamp("2026-09-14 15:00:00")
    clock = [0]

    def add(line, e, n):
        k = len(e)
        rows.append(pd.DataFrame({
            "line": line, "e": e, "n": n,
            "t": t0 + pd.to_timedelta(clock[0] + np.arange(k) * 2.0, unit="s"),
            "v": field(e, n)}))
        clock[0] += k * 2.0 + 60.0

    ny = int(length / step) + 1
    for i in range(n_trav):
        e = np.full(ny, i * spacing)
        n = np.arange(ny) * step
        add(i, e, n)
    width = (n_trav - 1) * spacing
    # ties must overhang the outermost traverses, or the last one never crosses
    e_tie = np.arange(-step, width + 2 * step, step)
    for j in range(n_tie):
        n = np.full(e_tie.size, (j + 0.5) * length / n_tie)
        add(100 + j, e_tie.copy(), n)

    g = pd.concat(rows, ignore_index=True)
    g["truth"] = g["v"].values
    if offsets:
        for k, a in offsets.items():
            g.loc[g.line == k, "v"] += a
    if drifts:
        for k, b in drifts.items():
            m = g.line == k
            s = np.linspace(0, 1, int(m.sum()))
            g.loc[m, "v"] += b * s
    return g


# ------------------------------------------------------------------ geometry
def test_traverses_and_ties_are_told_apart_by_azimuth():
    c = tie.classify_lines(survey())
    assert c["traverses"] == list(range(12))
    assert c["ties"] == [100, 101, 102]
    assert abs(c["azimuth"] - 0.0) < 5 or abs(c["azimuth"] - 180.0) < 5
    assert abs(c["tie_azimuth"] - 90.0) < 5


def test_an_explicit_tie_list_overrides_the_geometry():
    """A pilot who knows which lines were ties should not be second-guessed."""
    c = tie.classify_lines(survey(), tie_ids=[0, 1])
    assert c["ties"] == [0, 1]
    assert 100 in c["traverses"]


def test_a_survey_with_no_ties_reports_none():
    g = survey(n_tie=0)
    assert tie.classify_lines(g)["ties"] == []


def test_every_traverse_tie_pair_produces_a_crossing():
    g = survey(n_trav=12, n_tie=3)
    c = tie.classify_lines(g)
    x = tie.intersections(g, c["traverses"], c["ties"], "v")
    assert len(x) == 12 * 3
    assert set(x.tie) == {100, 101, 102}
    assert (x.s_trav.between(0, 1)).all() and (x.s_tie.between(0, 1)).all()


def test_a_crossing_over_a_gap_in_the_data_is_rejected():
    """Interpolating across a hole invents a value neither line measured."""
    g = survey(n_trav=6, n_tie=1)
    mid = g[(g.line == 2)].n.median()
    g = g[~((g.line == 2) & (abs(g.n - mid) < 60))].reset_index(drop=True)
    c = tie.classify_lines(g)
    x = tie.intersections(g, c["traverses"], c["ties"], "v", max_gap_m=15.0)
    assert 2 not in set(x.traverse), "crossing over the gap should be dropped"
    assert len(x) == 5


# ------------------------------------------------------------------ recovery
def test_a_planted_offset_per_line_is_recovered():
    """The core claim: known drift in, the same drift out."""
    rng = np.random.default_rng(3)
    offs = {i: float(v) for i, v in zip(range(12), rng.normal(0, 8, 12))}
    g = survey(offsets=offs)
    out, qc = tie.level(g, "v", "lev", order=0)
    assert qc["applied"]
    # the datum is arbitrary by one constant, so compare after removing the mean
    err = (out["lev"] - out["truth"]).values
    assert np.std(err) < 0.05, f"residual after levelling {np.std(err):.3f} nT"
    assert qc["after"]["rms_nT"] < 0.05


def test_a_planted_drift_along_each_line_is_recovered():
    rng = np.random.default_rng(5)
    offs = {i: float(v) for i, v in zip(range(12), rng.normal(0, 6, 12))}
    drift = {i: float(v) for i, v in zip(range(12), rng.normal(0, 5, 12))}
    g = survey(offsets=offs, drifts=drift)
    out, qc = tie.level(g, "v", "lev", order=1, damp=1e-6)
    assert np.std((out["lev"] - out["truth"]).values) < 0.5
    assert qc["improvement"] > 5


def test_geology_survives_levelling():
    """A real anomaly must not be levelled away along with the drift."""
    def anomaly(e, n):
        return 40.0 * np.exp(-(((e - 140.0) / 45.0) ** 2 + ((n - 150.0) / 90.0) ** 2))
    rng = np.random.default_rng(7)
    offs = {i: float(v) for i, v in zip(range(12), rng.normal(0, 8, 12))}
    g = survey(field=anomaly, offsets=offs)
    out, qc = tie.level(g, "v", "lev", order=0)
    resid = (out["lev"] - out["truth"]).values
    assert np.std(resid - resid.mean()) < 0.6
    assert out["lev"].max() - out["lev"].min() > 30, "the anomaly was flattened"


def test_levelling_reduces_crossover_misfit():
    rng = np.random.default_rng(11)
    offs = {i: float(v) for i, v in zip(range(12), rng.normal(0, 10, 12))}
    g = survey(offsets=offs)
    _, qc = tie.level(g, "v", "lev", order=0)
    assert qc["before"]["rms_nT"] > 5
    assert qc["after"]["rms_nT"] < qc["before"]["rms_nT"] / 10


def test_more_ties_level_better_than_fewer():
    """The reason the guideline asks for 1 tie per 5-10 traverses."""
    rng = np.random.default_rng(13)
    offs = {i: float(v) for i, v in zip(range(20), rng.normal(0, 8, 20))}
    drift = {i: float(v) for i, v in zip(range(20), rng.normal(0, 6, 20))}
    err = {}
    for n_tie in (1, 4):
        g = survey(n_trav=20, n_tie=n_tie, offsets=offs, drifts=drift)
        out, qc = tie.level(g, "v", "lev", order=1, damp=1e-6)
        err[n_tie] = float(np.std((out["lev"] - out["truth"]).values))
    assert err[4] < err[1], f"more ties should level better: {err}"


# ------------------------------------------------------------------ refusal
def test_no_ties_means_a_clear_refusal_not_a_silent_pass():
    """Silently 'levelling' with no ties would hide the absence of any control."""
    g = survey(n_tie=0)
    out, qc = tie.level(g, "v", "lev")
    assert qc["applied"] is False
    assert "no tie lines" in qc["reason"]
    assert (out["lev"].values == out["v"].values).all()


def test_lines_that_cross_no_tie_are_reported_as_orphans():
    g = survey(n_trav=6, n_tie=1)
    far = g[g.line == 0].copy()
    far["line"] = 55
    far["e"] = far["e"] - 5000.0            # nowhere near the tie
    g2 = pd.concat([g, far], ignore_index=True)
    c = tie.classify_lines(g2)
    x = tie.intersections(g2, c["traverses"], c["ties"], "v")
    net = tie.solve_network(x, c["traverses"], c["ties"], order=0)
    assert 55 in net["orphans"]
    assert net["coef"][55] == [0.0] or abs(net["coef"][55][0]) < 1e-6


def test_the_datum_is_carried_by_the_tie_network():
    """Tie offsets must average to zero, so the survey level does not drift."""
    rng = np.random.default_rng(17)
    offs = {i: float(v) for i, v in zip(range(12), rng.normal(0, 9, 12))}
    g = survey(offsets=offs)
    c = tie.classify_lines(g)
    x = tie.intersections(g, c["traverses"], c["ties"], "v")
    net = tie.solve_network(x, c["traverses"], c["ties"], order=0, damp=1e-6)
    tie_offsets = [net["coef"][k][0] for k in c["ties"]]
    assert abs(float(np.mean(tie_offsets))) < 1e-3


def test_misfit_stats_handle_an_empty_network():
    assert tie.misfit_stats(pd.DataFrame(columns=["misfit"]))["n"] == 0
    assert tie.misfit_stats(None)["n"] == 0


# ------------------------------------------------------------------ guards
def test_turn_fragments_are_not_mistaken_for_tie_lines():
    """The failure that motivated the guards: transits between flights sit
    crosswise to the traverses, pass an azimuth test, and level the survey to
    nothing if they are believed."""
    g = survey(n_trav=12, n_tie=0)
    # a couple of short crosswise stubs, as a turn or a transit would leave
    stubs = []
    for j, n0 in enumerate((40.0, 260.0)):
        e = np.arange(0, 45.0, 10.0)      # long enough to be classified, too
        stubs.append(pd.DataFrame({"line": 200 + j, "e": e,   # short to be a tie
                                   "n": np.full(e.size, n0),
                                   "t": pd.Timestamp("2026-09-14 16:00:00")
                                        + pd.to_timedelta(np.arange(e.size) * 2.0, unit="s"),
                                   "v": 0.0, "truth": 0.0}))
    g2 = pd.concat([g] + stubs, ignore_index=True)
    det = tie.detect_ties(g2)
    assert det["ties"] == [], "turn stubs must not be accepted as ties"
    ev = {int(r["line"]): r for r in det["evidence"]}
    for k in (200, 201):
        assert "spans only" in ev[k]["verdict"], ev[k]["verdict"]
    out, qc = tie.level(g2, "v", "lev")
    assert qc["applied"] is False
    assert (out["lev"].values == out["v"].values).all()


def test_a_tie_network_covering_too_few_traverses_is_refused():
    """Half a network pins some lines and leaves the rest floating.

    The tie is named explicitly so detection is bypassed and the coverage guard
    is the thing under test.
    """
    g = survey(n_trav=12, n_tie=1)
    m = (g.line == 100) & (g.e > 80.0)          # clip it short
    g = g[~m].reset_index(drop=True)
    out, qc = tie.level(g, "v", "lev", tie_ids=[100], min_coverage=0.7)
    assert qc["applied"] is False
    assert "traverses cross a tie" in qc["reason"]


def test_a_full_network_still_passes_the_guards():
    rng = np.random.default_rng(23)
    offs = {i: float(v) for i, v in zip(range(12), rng.normal(0, 8, 12))}
    g = survey(n_trav=12, n_tie=3, offsets=offs)
    _, qc = tie.level(g, "v", "lev", order=0)
    assert qc["applied"] is True
    assert qc["traverse_coverage"] == pytest.approx(1.0)


def test_ties_with_too_few_crossings_are_dropped_but_the_rest_survive():
    g = survey(n_trav=12, n_tie=3)
    e_stub = np.arange(0, 45.0, 10.0)     # crosses only two traverses
    stub = pd.DataFrame({"line": 300, "e": e_stub,
                         "n": np.full(e_stub.size, 95.0),
                         "t": pd.Timestamp("2026-09-14 17:00:00")
                              + pd.to_timedelta(np.arange(e_stub.size) * 2.0, unit="s"),
                         "v": 0.0, "truth": 0.0})
    g2 = pd.concat([g, stub], ignore_index=True)
    # named explicitly, so the crossings guard is what rejects it
    _, qc = tie.level(g2, "v", "lev", order=0, tie_ids=[100, 101, 102, 300])
    assert qc["applied"] is True
    assert 300 in qc.get("rejected_as_ties", [])


# ------------------------------------------------------------------ detection
def test_a_long_diagonal_transit_is_not_a_tie():
    """Length alone does not make a tie; it has to reach ACROSS the traverses."""
    g = survey(n_trav=12, n_tie=0)
    e = np.arange(0, 200.0, 10.0)
    diag = pd.DataFrame({"line": 400, "e": e, "n": e * 1.9,      # ~28 deg
                         "t": pd.Timestamp("2026-09-14 18:00:00")
                              + pd.to_timedelta(np.arange(e.size) * 2.0, unit="s"),
                         "v": 0.0, "truth": 0.0})
    det = tie.detect_ties(pd.concat([g, diag], ignore_index=True))
    assert 400 not in det["ties"]


def test_candidates_that_disagree_on_heading_are_not_a_tie_network():
    """Ties are planned together, so they share a heading. Turns do not."""
    g = survey(n_trav=14, n_tie=0)
    width = 13 * 25.0
    extra = []
    for j, az in enumerate((90.0, 35.0)):        # two crosswise lines, unrelated
        t = np.linspace(0, width * 1.05, 40)
        th = np.radians(az)
        extra.append(pd.DataFrame({
            "line": 500 + j, "e": t * np.sin(th), "n": 150.0 + t * np.cos(th),
            "t": pd.Timestamp("2026-09-14 19:00:00")
                 + pd.to_timedelta(np.arange(40) * 2.0, unit="s"),
            "v": 0.0, "truth": 0.0}))
    det = tie.detect_ties(pd.concat([g] + extra, ignore_index=True))
    assert len(det["ties"]) <= 1, "two lines at different headings are not a network"


def test_the_dominant_azimuth_ignores_short_fragments():
    g = survey(n_trav=12, n_tie=0)
    frag = pd.DataFrame({"line": 600, "e": np.arange(6) * 10.0,
                         "n": np.full(6, 40.0),
                         "t": pd.Timestamp("2026-09-14 20:00:00")
                              + pd.to_timedelta(np.arange(6) * 2.0, unit="s"),
                         "v": 0.0, "truth": 0.0})
    ev = tie.line_evidence(pd.concat([g, frag], ignore_index=True))
    az = tie.dominant_azimuth(ev)
    assert min(abs(az), abs(az - 180)) < 3.0, "a stub should not move the estimate"


def test_every_line_gets_an_auditable_verdict():
    det = tie.detect_ties(survey())
    ev = pd.DataFrame(det["evidence"])
    assert len(ev) == 15
    assert set(ev.columns) >= {"line", "azimuth", "length_m", "across_span_m",
                               "span_frac", "verdict"}
    assert (ev.verdict.str.len() > 0).all()
    assert set(ev.loc[ev.verdict == "tie", "line"]) == set(det["ties"])


def test_named_ties_skip_detection_entirely():
    det = tie.detect_ties(survey(), tie_ids=[3, 4])
    assert det["ties"] == [3, 4]
    ev = pd.DataFrame(det["evidence"])
    assert (ev.loc[ev.line.isin([3, 4]), "verdict"] == "tie (named in config)").all()


def test_angular_separation_wraps_correctly():
    assert tie.angular_sep(10, 170) == pytest.approx(20.0)
    assert tie.angular_sep(0, 90) == pytest.approx(90.0)
    assert tie.angular_sep(179, 1) == pytest.approx(2.0)


# ------------------------------------------------------------------ connectivity
def two_blocks(gap=400.0, seed=1):
    """Two survey blocks side by side, each with its own ties and nothing between."""
    a = survey(n_trav=8, n_tie=2)
    b = survey(n_trav=8, n_tie=2)
    b = b.copy()
    b["e"] = b["e"] + gap
    b["line"] = b["line"] + 1000
    g = pd.concat([a, b], ignore_index=True)
    rng = np.random.default_rng(seed)
    for k in g.line.unique():
        g.loc[g.line == k, "v"] += float(rng.normal(0, 8))
    return g


def test_separate_missions_with_their_own_ties_form_separate_networks():
    """The trap in flying a big survey as independent blocks."""
    g = two_blocks()
    _, qc = tie.level(g, "v", "lev", order=0, tie_ids=[100, 101, 1100, 1101])
    assert qc["n_components"] == 2
    assert qc["connected"] is False
    assert "disconnected" in qc["component_warning"]


def test_one_tie_crossing_the_boundary_fuses_the_network():
    """A single line spanning both blocks connects the whole adjustment."""
    g = two_blocks()
    e = np.arange(-20.0, 700.0, 10.0)              # spans both blocks
    link = pd.DataFrame({"line": 9000, "e": e, "n": np.full(e.size, 210.0),
                         "t": pd.Timestamp("2026-09-14 22:00:00")
                              + pd.to_timedelta(np.arange(e.size) * 2.0, unit="s"),
                         "v": 0.0, "truth": 0.0})
    g2 = pd.concat([g, link], ignore_index=True)
    _, qc = tie.level(g2, "v", "lev", order=0,
                      tie_ids=[100, 101, 1100, 1101, 9000])
    assert qc["n_components"] == 1
    assert qc["connected"] is True
    assert "component_warning" not in qc


def test_a_connected_survey_reports_one_component():
    _, qc = tie.level(survey(n_trav=12, n_tie=3), "v", "lev", order=0)
    assert qc["connected"] is True
    assert qc["n_components"] == 1


def test_a_split_network_still_levels_each_piece_internally():
    """Well posed per component, even though the pieces are not related."""
    g = two_blocks(seed=5)
    out, qc = tie.level(g, "v", "lev", order=0, tie_ids=[100, 101, 1100, 1101])
    left = out[out.line < 1000]
    resid = (left["lev"] - left["truth"]).values
    assert np.std(resid) < 0.1, "each block should still be internally level"


def test_component_membership_is_reported_so_the_gap_can_be_found():
    g = two_blocks()
    _, qc = tie.level(g, "v", "lev", order=0, tie_ids=[100, 101, 1100, 1101])
    comps = qc["components"]
    assert len(comps) == 2
    assert all(k < 1000 for k in comps[0]) or all(k >= 1000 for k in comps[0])


# ---------------------------------------------- blocks flown as two segments
def _segment(origin_e, origin_n, trav_az, tie_az, n_trav, n_tie, first_line,
             spacing=40.0, length=400.0, step=8.0):
    """One segment: its own traverse azimuth and its own tie network."""
    import numpy as np
    rows = []
    for kind, az, count, sep, ln in (("t", trav_az, n_trav, spacing, length),
                                     ("y", tie_az, n_tie, 200.0, n_trav * spacing)):
        u = np.array([np.sin(np.radians(az)), np.cos(np.radians(az))])
        perp = np.array([u[1], -u[0]])
        for i in range(count):
            s = np.arange(0, ln, step)
            base = np.array([origin_e, origin_n]) + perp * (i * sep) - u * ln / 2
            pts = base + np.outer(s, u)
            lid = first_line + i + (500 if kind == "y" else 0)
            for e_, n_ in pts:
                rows.append({"line": lid, "e": e_, "n": n_, "v": 0.0})
    return pd.DataFrame(rows)


def test_two_segments_each_with_their_own_ties_need_two_tie_groups():
    """A block flown as adjacent segments carries one tie network per segment.

    The two have different headings, so taking only the largest group levels one
    segment and calls the other segment's ties transits - which is what happened
    to Block C segments 1 and 2 (15 of 81 traverses crossed a tie, and tie
    levelling refused outright). Grouping can only separate headings further apart
    than group_tol_deg; where two networks sit closer than that, name them with
    level.tie_ids instead.
    """
    a = _segment(0.0, 0.0, trav_az=90.0, tie_az=0.0, n_trav=8, n_tie=3, first_line=0)
    b = _segment(0.0, 500.0, trav_az=150.0, tie_az=60.0, n_trav=8, n_tie=3,
                 first_line=100)
    g = pd.concat([a, b], ignore_index=True)

    one = tie.classify_lines(g, min_span_frac=0.25, tie_groups=1)
    two = tie.classify_lines(g, min_span_frac=0.25, tie_groups=2)
    assert len(two["ties"]) > len(one["ties"])
    # both headings are represented once two groups are allowed
    az = [two["line_azimuth"][t] for t in two["ties"]]
    assert min(tie.angular_sep(a_, 0.0) for a_ in az) < 10
    assert min(tie.angular_sep(a_, 60.0) for a_ in az) < 10


def test_a_second_heading_with_one_line_on_it_is_not_a_tie_network():
    """One stray crosswise leg is a transit, however far it reaches."""
    a = _segment(0.0, 0.0, trav_az=90.0, tie_az=0.0, n_trav=8, n_tie=3, first_line=0)
    stray = pd.DataFrame({"line": 900, "v": 0.0,
                          "e": np.linspace(0, 300, 40), "n": np.linspace(0, 300, 40)})
    g = pd.concat([a, stray], ignore_index=True)
    c = tie.classify_lines(g, min_span_frac=0.25, tie_groups=3)
    assert 900 not in c["ties"]
