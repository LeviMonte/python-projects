#!/usr/bin/env python3
"""
elements.py - which elements are in a flame?  Blind, automatic identification
from a flame emission spectrum.

    python3 elements.py SAMPLE_STACK FLAME_BACKGROUND_STACK [--calib calib_current.json]

The flame-only background (same exposure) is subtracted, emission peaks are found
and located with the wavelength calibration, and every peak is matched against the
line/band library below. The library and the decision rules are fixed in this file
BEFORE any blind sample is run, so the answer cannot be steered afterwards.

What a flame can tell you: the METALS present (atoms, or simple oxide/hydroxide
molecules that form in the flame). It cannot see chloride, carbonate, sulfate or the
oxygen in borate, and it cannot give a chemical formula.

Decision rules (fixed in advance)
  * a peak counts if it stands >= 8 noise-sigma above the local baseline and is
    >= 0.5 % of the strongest peak;
  * an element is DETECTED when its primary feature is matched; secondary features
    raise the confidence, missing secondaries lower it;
  * sodium is reported as MAJOR only if Na D is the strongest feature or >= 25 % of
    it; otherwise as TRACE (sodium contaminates almost everything, so a trace is not
    scored as a false detection);
  * tolerances: atomic lines +/- max(1.2 nm, 3 x calibration RMS); molecular
    bands +/- 4 nm (band positions are approximate at this resolution).
"""

import argparse
import json
import os
import sys

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                  # noqa: E402
from scipy.ndimage import gaussian_filter1d, percentile_filter   # noqa: E402
from scipy.signal import find_peaks                               # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import calibrate as C                                             # noqa: E402

# (element, feature name, air wavelength nm, kind 'atom'|'band', role 'primary'|'secondary')
LIBRARY = [
    ("sodium",    "Na D lines (blend)",   589.2, "atom", "primary"),
    ("lithium",   "Li 670.8",             670.8, "atom", "primary"),
    ("lithium",   "Li 610.4",             610.4, "atom", "secondary"),
    ("potassium", "K 766.5/769.9",        767.5, "atom", "primary"),
    ("potassium", "K 404.4/404.7",        404.5, "atom", "secondary"),
    ("calcium",   "CaOH orange band",     622.0, "band", "primary"),
    ("calcium",   "CaOH green band",      554.0, "band", "secondary"),
    ("calcium",   "Ca 422.7",             422.7, "atom", "secondary"),
    ("strontium", "SrOH/SrCl red band",   606.0, "band", "primary"),
    ("strontium", "SrCl red band",        662.0, "band", "secondary"),
    ("strontium", "Sr 460.7",             460.7, "atom", "secondary"),
    ("barium",    "BaOH green band",      513.0, "band", "primary"),
    ("barium",    "Ba 553.5",             553.5, "atom", "secondary"),
    ("barium",    "BaOH band",            487.0, "band", "secondary"),
    ("boron",     "BO2 green band",       518.0, "band", "primary"),
    ("boron",     "BO2 green band",       548.0, "band", "primary"),
    ("boron",     "BO2 band",             493.0, "band", "secondary"),
    ("boron",     "BO2 band",             580.0, "band", "secondary"),
    ("copper",    "CuOH/CuO green band",  525.0, "band", "primary"),
    ("copper",    "CuCl blue band",       435.0, "band", "secondary"),
]
BAND_TOL = 4.0


def extract(stack, bg, tilt, row_ref, channel="sum"):
    """Background-subtracted, de-tilted spectrum. The tilt is undone about the SAME
    row the calibration used (row_ref), so a flame that lights different rows of the
    slit than the CFL did gets no spurious shift."""
    from scipy.ndimage import shift as ndshift
    meta = C.load_meta(stack)
    order = meta.get("bayer_order") or "RGGB"
    dk = C.master_dark(bg)
    profiles, band = [], None
    for p in C.frame_paths(stack):
        raw = np.load(p).astype(np.float32)
        if raw.shape != dk.shape:
            sys.exit("sample and background frames have different sizes")
        raw -= dk
        plane = C.build_plane(raw, order, channel).astype(np.float32)
        if band is None:
            band = C.find_band(np.clip(plane, 0, None))
        y0, y1 = band
        pl = plane[y0:y1]
        if tilt and abs(tilt * (y1 - y0)) >= 0.5:
            for r in range(pl.shape[0]):
                pl[r] = ndshift(pl[r], -tilt * (y0 + r - row_ref), order=1, mode="nearest")
        profiles.append(pl.sum(axis=0))
    return np.median(np.vstack(profiles), axis=0), band


def load_cal(path):
    cal = json.load(open(path))
    return np.array(cal["coeffs"], float), float(cal.get("rms_nm", 0.2)), cal


def find_emission(spec):
    """Peaks above a smooth baseline, with a robust noise estimate."""
    s = gaussian_filter1d(spec.astype(float), 1.5)
    base = percentile_filter(s, 20, size=151, mode="nearest")
    base = gaussian_filter1d(base, 20)
    net = s - base
    hp = spec - gaussian_filter1d(spec.astype(float), 3)
    noise = 1.4826 * np.median(np.abs(hp - np.median(hp))) + 1e-9
    top = max(net.max(), 1e-9)
    idx, props = find_peaks(net, prominence=max(8 * noise, 0.005 * top), distance=5)
    peaks = []
    x = np.arange(len(spec), dtype=float)
    for k, p in zip(idx, props["prominences"]):
        fit = C.fit_peak(x, net, k, 10)
        mu = fit["centre"] if fit else float(k)
        peaks.append({"px": mu, "height": float(net[k]), "snr": float(p / noise),
                      "fwhm_px": (fit["sigma"] * 2.3548 if fit and np.isfinite(fit["sigma"]) else np.nan)})
    peaks.sort(key=lambda q: -q["height"])
    return peaks, net, noise


def identify(peaks, rms):
    atol = max(1.2, 3 * rms)
    top = peaks[0]["height"] if peaks else 1.0
    feats = {}
    for el, fname, lam, kind, role in LIBRARY:
        tol = atol if kind == "atom" else BAND_TOL
        best = None
        for pk in peaks:
            d = abs(pk["lam"] - lam)
            if d <= tol and (best is None or pk["height"] > best["height"]):
                best = pk
        feats.setdefault(el, []).append({"feature": fname, "lam": lam, "role": role, "tol": tol,
                                         "match": best})
    results = []
    for el, fl in feats.items():
        prim = [f for f in fl if f["role"] == "primary"]
        sec = [f for f in fl if f["role"] == "secondary"]
        hit_p = [f for f in prim if f["match"]]
        hit_s = [f for f in sec if f["match"]]
        if not hit_p:
            status = "possible (secondary feature only - not counted)" if hit_s else "not detected"
        else:
            strongest = max(f["match"]["height"] for f in hit_p)
            if el == "sodium":
                status = "MAJOR" if strongest >= 0.25 * top else "TRACE"
            else:
                status = "DETECTED"
                if sec and not hit_s:
                    status = "DETECTED (weak: no secondary features)"
        results.append({"element": el, "status": status, "features": fl,
                        "n_primary": len(hit_p), "n_secondary": len(hit_s)})
    order = {"MAJOR": 0, "DETECTED": 1}
    results.sort(key=lambda r: (order.get(r["status"].split(" ")[0], 2), r["element"]))
    used = {id(f["match"]) for r in results if r["status"] != "not detected"
            for f in r["features"] if f["match"]}
    unexplained = [pk for pk in peaks if id(pk) not in used]
    return results, unexplained


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sample")
    ap.add_argument("background")
    ap.add_argument("--calib", default=os.path.join(HERE, "calib_current.json"))
    args = ap.parse_args()
    coeffs, rms, cal = load_cal(args.calib)
    ex = cal.get("extraction") or {}
    tilt = float(ex.get("tilt_px_per_row") or 0.0)
    rows = ex.get("rows") or [0, 0]
    spec, band = extract(args.sample, args.background, tilt, 0.5 * (rows[0] + rows[1]))
    lam = np.polyval(coeffs, np.arange(len(spec), dtype=float))
    peaks, net, noise = find_emission(spec)
    for pk in peaks:
        pk["lam"] = float(np.polyval(coeffs, pk["px"]))
    lo, hi = float(lam.min()), float(lam.max())
    results, unexplained = identify(peaks, rms)

    name = os.path.basename(args.sample.rstrip("/"))
    L = []
    P = L.append
    P("=" * 70)
    P(f"ELEMENT IDENTIFICATION - {name}")
    P("=" * 70)
    P(f"calibration {os.path.basename(args.calib)} (RMS {rms:.3f} nm), range {lo:.0f}-{hi:.0f} nm")
    P(f"emission peaks found: {len(peaks)}")
    for pk in peaks[:12]:
        P(f"   {pk['lam']:7.1f} nm   S/N {pk['snr']:7.0f}   rel. height {pk['height'] / peaks[0]['height']:.3f}")
    P("")
    for r in results:
        if r["status"] == "not detected":
            continue
        ev = "; ".join(f"{f['feature']} {f['lam']:.0f} -> {f['match']['lam']:.1f}" for f in r["features"] if f["match"])
        miss = ", ".join(f"{f['lam']:.0f}" for f in r["features"] if not f["match"] and lo + 3 < f["lam"] < hi - 3)
        P(f"  {r['element'].upper():10s} {r['status']}")
        P(f"      matched: {ev}")
        if miss:
            P(f"      expected but not seen: {miss} nm")
    if all(r["status"] == "not detected" for r in results):
        P("  no library element detected")
    if unexplained:
        P("  unexplained peaks: " + ", ".join(f"{pk['lam']:.1f} nm (S/N {pk['snr']:.0f})" for pk in unexplained[:8]))
    if hi < 770:
        P(f"  note: potassium's main lines (766/770 nm) are at or past the red end ({hi:.0f} nm) and behind")
        P("        the camera's infrared filter, so potassium can be missed.")
    txt = "\n".join(L)
    print(txt)
    with open(os.path.join(args.sample, "elements.txt"), "w") as fh:
        fh.write(txt + "\n")

    fig, ax = plt.subplots(figsize=(13, 4.8))
    ax.plot(lam, net, lw=0.8, color="#1f4e79")
    ymax = net.max()
    shown = [r for r in results if not r["status"].startswith(("not", "possible"))]
    for r in shown:
        for f in r["features"]:
            if f["match"]:
                ax.axvline(f["match"]["lam"], color="#c0392b", lw=0.6, alpha=0.6)
                ax.text(f["match"]["lam"], ymax * 1.02, r["element"], rotation=90, fontsize=8,
                        ha="center", va="bottom", color="#c0392b")
    ax.set_ylim(min(0, net.min()), ymax * 1.25)
    ax.set_xlim(lo, hi)
    ax.set_xlabel("wavelength (nm)")
    ax.set_ylabel("flame emission minus flame background")
    ax.set_title(f"{name}: " + (", ".join(f"{r['element']} ({r['status'].split(' ')[0].lower()})" for r in shown)
                                 or "no library element detected"), fontsize=10)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(os.path.join(args.sample, "elements.png"), dpi=120)
    print(f"\nwrote {os.path.join(args.sample, 'elements.txt')} and elements.png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
