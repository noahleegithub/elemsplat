#!/usr/bin/env python3
"""Geometry-only evaluation: anchor the scale on the documented span, then check everything else.

We have no survey of the VTTI bridge, so nothing here is accuracy against ground truth. What it
does do is remove the two excuses that could otherwise explain away every span error:

  1. "your scale is wrong"  -> the scale is now FIXED by the only documented dimension we have,
     the 150 ft main span, using the piers as the anchor. Piers are the feature we detect
     reliably; the deck ends are the feature we do not, so anchoring on the ends would beg the
     question. The side spans (90 ft each) are then a genuine, independent check: they were not
     used to set the scale.
  2. "one method is off"     -> all measured reconstructions are put through the same test, and
     their agreement is reported as a spread rather than as four separate claims.

Outputs one table: pier separation at the documented scale (=45.72 m by construction, so it
measures how much scale correction each method needed), both side spans against 27.432 m, the
scale-free ratios, deck plane residual, and deck-cell coverage.

    python geom_check.py <measure_dir> [--span 45.72] [--side 27.432] [--cell 2.0]
"""
import argparse
import json
import os

import numpy as np

METHODS = [("3dgs", "3DGS"), ("2dgs", "2DGS"), ("2dgs_mean", "2DGS-ED"), ("pgsr", "PGSR"),
           ("pgsr_tnt", "PGSR-TnT")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("measure_dir")
    ap.add_argument("--span", type=float, default=45.72, help="documented main span (m)")
    ap.add_argument("--side", type=float, default=27.432, help="documented side span (m)")
    ap.add_argument("--cell", type=float, default=2.0, help="coverage cell (m)")
    ap.add_argument("--minpts", type=int, default=50)
    a = ap.parse_args()

    rows = []
    for key, label in METHODS:
        npz = os.path.join(a.measure_dir, f"aligned_{key}.npz")
        js = os.path.join(a.measure_dir, f"measure_{key}.json")
        if not (os.path.exists(npz) and os.path.exists(js)):
            continue
        z = np.load(npz)
        m = json.load(open(js))
        st = z["stations_m"].astype(np.float64)      # ALREADY in metres (see spans_m in measure_*.json)
        kappa = float(z["kappa"])                    # GPS m per SfM unit, reported for reference only
        if len(st) < 4:
            continue
        # scale fixed by the documented main span, anchored on the piers; a ratio, not a new kappa
        sep = st[2] - st[1]
        if sep <= 0:
            print(f"WARNING {label}: non-monotonic stations {st.tolist()} -- pier anchor unusable")
            continue
        corr = a.span / sep
        L1 = (st[1] - st[0]) * corr
        L2 = (st[2] - st[1]) * corr
        L3 = (st[3] - st[2]) * corr
        end_broken = (st[1] - st[0]) <= 0 or (st[3] - st[2]) <= 0

        s, t, h = (z["stha"][:, i].astype(np.float64) for i in range(3))
        hw = float(z["half_width_m"])
        # express stations in the documented frame: pier 1 sits at 27.432 m, so every method is
        # scored on the same grid instead of on its own (possibly broken) span extent
        s_doc = (s - st[1]) * corr + a.side
        total = 2 * a.side + a.span
        on_deck = (np.abs(h) < 0.15) & (np.abs(t) < hw - 0.5) & (s_doc > 0) & (s_doc < total)
        ns = int(np.ceil(total / a.cell))
        nt = int(np.ceil(2 * (hw - 0.5) / a.cell))
        ij = np.floor(s_doc[on_deck] / a.cell).astype(int)
        it = np.floor((t[on_deck] + hw - 0.5) / a.cell).astype(int)
        key_cell = ij * 10000 + it
        uniq, cnt = np.unique(key_cell, return_counts=True)
        filled = int((cnt >= a.minpts).sum())

        dm = m.get("deck_rms_m", {}) or {}
        rows.append({
            "method": label, "kappa_gps": kappa, "scale_corr_pct": 100 * (corr - 1),
            "L1": L1, "L3": L3, "e1": 100 * (L1 / a.side - 1), "e3": 100 * (L3 / a.side - 1),
            "r1": L1 / L2, "r3": L3 / L2, "end_broken": bool(end_broken),
            "deck_rms_mm": None if dm.get("median") is None else 1000 * dm["median"],
            "n_patches": dm.get("n_patches"),
            "cells": f"{filled}/{ns * nt}", "cell_frac": 100 * filled / max(1, ns * nt),
        })

    if not rows:
        raise SystemExit("no aligned_*.npz + measure_*.json pairs found")

    print("Scale fixed by the documented 150 ft main span, anchored on the piers.\n")
    print(f"{'method':<9}{'scale adj':>10}{'L1 (m)':>9}{'e1':>9}{'L3 (m)':>9}{'e3':>9}"
          f"{'L1/L2':>7}{'L3/L2':>7}{'deckRMS':>9}{'patches':>8}{'coverage':>12}")
    print("-" * 100)
    for r in rows:
        dr = f"{r['deck_rms_mm']:.1f}" if r["deck_rms_mm"] else "--"
        flag = " !" if r["end_broken"] else ""
        print(f"{r['method']:<9}{r['scale_corr_pct']:>9.1f}%{r['L1']:>9.2f}{r['e1']:>8.1f}%"
              f"{r['L3']:>9.2f}{r['e3']:>8.1f}%{r['r1']:>7.3f}{r['r3']:>7.3f}"
              f"{dr:>9}{str(r['n_patches']):>8}{r['cells']:>12}{flag}")
    print(f"\nreference: L1 = L3 = {a.side:.3f} m, L2 = {a.span:.3f} m, "
          f"so L1/L2 = L3/L2 = {a.side / a.span:.3f}")
    print("'!' marks a method whose end detection put a deck end on the wrong side of a pier,")
    print("   so its L1/L3 are detector failures, not measurements.")

    L1s = np.array([r["L1"] for r in rows]); L3s = np.array([r["L3"] for r in rows])
    print(f"across methods: L1 {L1s.min():.2f}-{L1s.max():.2f} m (spread {np.ptp(L1s):.2f}), "
          f"L3 {L3s.min():.2f}-{L3s.max():.2f} m (spread {np.ptp(L3s):.2f})")
    out = os.path.join(a.measure_dir, "geom_check.json")
    with open(out, "w") as fh:
        json.dump(rows, fh, indent=2)
    print("wrote", out)


if __name__ == "__main__":
    main()
