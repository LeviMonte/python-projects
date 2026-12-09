#!/usr/bin/env python3
"""
rydberg.py (v3) - the Rydberg constant from the solar Balmer (Fraunhofer) lines.

Inputs (all in ~/spec): data/sun_* and data/sunlo_* stacks from capture.py, the mercury
calibration written by calibrate.py, and the Kitt Peak 2005 solar flux atlas
(solarfluxintwl.asc, kurucz.harvard.edu/sun/fluxatlas2005).

Method
  1. Each stack is dark-subtracted, de-tilted and collapsed to a spectrum (cached).
  2. Wavelength scale: start from the Hg+phosphor calibration, then fit the blurred
     atlas to the spectrum with EVERY hydrogen line masked (only metal lines and the
     continuum shape count), on well-exposed pixels red of 420 nm. Free per stack:
     zero point s and line depth a. Common to all stacks (pass 2): a smooth scale
     correction (polynomial order 1 for the headline; orders 0, 2, 3 are also run
     to measure the model systematic) and the resolution w.
  3. Balmer centres: Gaussian + quadratic baseline on the continuum-normalised
     spectrum. The same fit on the blurred atlas gives the pull of neighbouring
     lines (blend correction); half of it is carried as a systematic.
  4. Per line: slot means -> mean and SEM; systematics = scale model + blend +
     resolution (+/-0.4 nm). Headline lines (rules fixed before the result was seen):
     inside the metal-line-calibrated range, and not H-gamma (G-band blend).
  5. R_n = 1 / (lambda_vac * (1/4 - 1/n^2)), air->vacuum by Morton/Ciddor;
     headline = weighted mean, line scatter inflates the error if chi2/dof > 1.

Usage:  python3 rydberg.py            (outputs in data/rydberg_<time>/)
"""

import argparse
import glob
import json
import os
import re
import sys
import time

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                  # noqa: E402

from scipy.ndimage import percentile_filter, gaussian_filter1d   # noqa: E402
from scipy.ndimage import shift as ndshift                        # noqa: E402
from scipy.optimize import least_squares, curve_fit               # noqa: E402
from scipy.signal import fftconvolve                              # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import calibrate as C                                             # noqa: E402

# --------------------------------------------------------------------------
# constants (CODATA 2018)
# --------------------------------------------------------------------------
R_INF = 10973731.568160          # m^-1
ME_OVER_MP = 1.0 / 1836.15267343
R_H = R_INF / (1.0 + ME_OVER_MP)  # 10967758.34 m^-1

# Balmer lines: n_upper -> (name, nominal air wavelength nm). The nominal value
# is only used to place fit windows and to find the line in the atlas - the
# answer for R comes from the measured positions.
BALMER = {3: ("H-alpha", 656.281), 4: ("H-beta", 486.134),
          5: ("H-gamma", 434.047), 6: ("H-delta", 410.174)}

# regions never used for the metal-line wavelength solution (nm, air)
TELLURIC = [(627.0, 632.0), (686.0, 697.0), (715.0, 736.0), (758.0, 772.0)]
LAMBDA_C = 550.0                 # pivot for the linear scale term


def x_n(n):
    return 0.25 - 1.0 / (n * n)


# --------------------------------------------------------------------------
# air <-> vacuum (Morton 2000 / Ciddor, as used by VALD and the IAU)
# --------------------------------------------------------------------------
def n_air(lam_vac_nm):
    s2 = (1e3 / np.asarray(lam_vac_nm, float)) ** 2
    return 1.0 + 8.34254e-5 + 2.406147e-2 / (130.0 - s2) + 1.5998e-4 / (38.9 - s2)


def air_to_vac(lam_air_nm):
    lam = np.asarray(lam_air_nm, float)
    v = lam * 1.000277
    for _ in range(5):
        v = lam * n_air(v)
    return v


def vac_to_air(lam_vac_nm):
    v = np.asarray(lam_vac_nm, float)
    return v / n_air(v)


def balmer_air(R, n):
    """Air wavelength (nm) of the Balmer line n -> 2 for Rydberg constant R."""
    return vac_to_air(1e9 / (R * x_n(n)))


# --------------------------------------------------------------------------
# small utilities
# --------------------------------------------------------------------------
def stamp_of(path):
    m = re.search(r"(\d{8})_(\d{6})", os.path.basename(path))
    if not m:
        return None
    return time.mktime(time.strptime(m.group(1) + m.group(2), "%Y%m%d%H%M%S"))


def hhmm(path):
    m = re.search(r"_(\d{8})_(\d{2})(\d{2})(\d{2})", os.path.basename(path))
    return f"{m.group(2)}:{m.group(3)}" if m else "?"


def envelope(y, size=61, pct=92, smooth=10.0):
    """Upper continuum envelope. The SAME operator is applied to the data
    and to the template, so its bias cancels when the two are compared."""
    e = percentile_filter(y, pct, size=size, mode="nearest")
    e = gaussian_filter1d(e, smooth, mode="nearest")
    return np.maximum(e, 1e-9)


def wmean(vals, errs):
    v, e = np.asarray(vals, float), np.asarray(errs, float)
    w = 1.0 / e ** 2
    return float(np.sum(w * v) / np.sum(w)), float(np.sqrt(1.0 / np.sum(w)))


def clipped_stats(vals, nsig=3.0):
    """Mean, sample std, SEM, and the kept mask after iterative sigma clipping."""
    v = np.asarray(vals, float)
    keep = np.isfinite(v)
    for _ in range(5):
        if keep.sum() < 3:
            break
        m, s = v[keep].mean(), v[keep].std(ddof=1)
        new = keep & (np.abs(v - m) <= nsig * max(s, 1e-30))
        if new.sum() == keep.sum():
            break
        keep = new
    k = v[keep]
    if len(k) == 0:
        return float("nan"), float("nan"), float("nan"), keep
    m = float(k.mean())
    s = float(k.std(ddof=1)) if len(k) > 1 else float("nan")
    sem = s / np.sqrt(len(k)) if len(k) > 1 else float("nan")
    return m, s, sem, keep


# --------------------------------------------------------------------------
# calibration polynomial
# --------------------------------------------------------------------------
class Wave:
    """lambda(px) = cal(px - s) + k*(cal(px - s) - LAMBDA_C)"""

    def __init__(self, coeffs, npix):
        self.c = np.asarray(coeffs, float)
        self.npix = npix

    def lam(self, px, s=0.0, k=0.0):
        l0 = np.polyval(self.c, np.asarray(px, float) - s)
        return l0 + k * (l0 - LAMBDA_C)

    def px_of(self, lam, s=0.0, k=0.0):
        grid = np.arange(-300.0, self.npix + 300.0, 0.05)
        lg = self.lam(grid, s, k)
        o = np.argsort(lg)
        return np.interp(lam, lg[o], grid[o], left=np.nan, right=np.nan)

    def disp(self, px, s=0.0, k=0.0):
        d = np.polyval(np.polyder(self.c), np.asarray(px, float) - s)
        return d * (1.0 + k)


# --------------------------------------------------------------------------
# solar atlas
# --------------------------------------------------------------------------
class Atlas:
    STEP = 0.01   # nm

    def __init__(self, path, lo=360.0, hi=800.0):
        cache = os.path.splitext(path)[0] + "_reduced.npz"
        if os.path.exists(cache):
            z = np.load(cache)
            self.w, self.f = z["w"], z["f"]
        else:
            print(f"  reading atlas {path} (first time only, ~30-60 s on a Pi)")
            with open(path) as fh:
                rows = []
                for line in fh:
                    parts = line.split()
                    if len(parts) == 2:
                        try:
                            rows.append((float(parts[0]), float(parts[1])))
                            break
                        except ValueError:
                            pass
                data = np.loadtxt(fh, dtype=np.float64)
            data = np.vstack([np.array(rows), data])
            w, f = data[:, 0], data[:, 1]
            m = (w >= lo) & (w < hi)
            w, f = w[m], f[m]
            nb = int(round(self.STEP / np.median(np.diff(w))))
            nb = max(nb, 1)
            n = (len(w) // nb) * nb
            self.w = w[:n].reshape(-1, nb).mean(axis=1)
            self.f = f[:n].reshape(-1, nb).mean(axis=1)
            np.savez(cache, w=self.w, f=self.f)
        self._conv = {}
        # where the atlas itself puts each Balmer line (its own minimum)
        self.h_pos = {}
        for n, (_, nom) in BALMER.items():
            m = (self.w > nom - 0.06) & (self.w < nom + 0.06)
            if m.sum() > 3:
                i = np.argmin(self.f[m])
                # parabolic refine
                ww, ff = self.w[m], self.f[m]
                if 0 < i < len(ff) - 1:
                    d = ff[i - 1] - 2 * ff[i] + ff[i + 1]
                    frac = 0.5 * (ff[i - 1] - ff[i + 1]) / d if abs(d) > 1e-12 else 0
                    self.h_pos[n] = float(ww[i] + frac * self.STEP)
                else:
                    self.h_pos[n] = float(ww[i])
            else:
                self.h_pos[n] = nom

    def conv(self, fwhm_nm):
        key = round(float(fwhm_nm) / 0.002) * 0.002
        if key not in self._conv:
            sig = key / 2.354820045 / self.STEP
            half = int(np.ceil(5 * sig))
            x = np.arange(-half, half + 1)
            ker = np.exp(-0.5 * (x / sig) ** 2)
            ker /= ker.sum()
            pad = np.pad(self.f, half, mode="edge")
            self._conv[key] = fftconvolve(pad, ker, mode="same")[half:-half]
            if len(self._conv) > 40:
                self._conv.pop(next(iter(self._conv)))
        return self._conv[key]

    def at(self, lam, fwhm_nm):
        return np.interp(lam, self.w, self.conv(fwhm_nm), left=np.nan, right=np.nan)


# --------------------------------------------------------------------------
# extraction
# --------------------------------------------------------------------------
_DARK_CACHE = {}


def dark_master(d):
    if d not in _DARK_CACHE:
        _DARK_CACHE.clear()
        paths = C.frame_paths(d)
        acc = None
        for p in paths:
            a = np.load(p).astype(np.float32)
            acc = a if acc is None else acc + a
        _DARK_CACHE[d] = acc / len(paths)
    return _DARK_CACHE[d]


def pick_dark(stack, darks):
    e = C.load_meta(stack).get("exposure_us")
    if not darks or not e:
        return None
    best = min(darks, key=lambda d: abs(np.log(max(C.load_meta(d).get("exposure_us") or 1, 1) / e)))
    return best


def extract(stack, dark, tilt, row_ref, channel="sum", sat_level=4090.0):
    meta = C.load_meta(stack)
    order = meta.get("bayer_order") or "RGGB"
    black = meta.get("black_levels_12bit")
    dk = dark_master(dark) if dark else None
    profiles, band, n_sat = [], None, 0
    for p in C.frame_paths(stack):
        raw = np.load(p).astype(np.float32)
        if band is None:
            pl = C.build_plane(raw - (dk if dk is not None and dk.shape == raw.shape
                                      else float(np.mean(black or [256]))), order, channel)
            band = C.find_band(np.clip(pl, 0, None))
        y0, y1 = band
        # saturation check on the raw Bayer rows that make up the band
        n_hot = int(np.count_nonzero(raw[2 * y0:2 * y1] >= sat_level))
        if n_hot > 30:          # a few hot pixels are fine; a clipped line is not
            n_sat += 1
            continue
        if dk is not None and dk.shape == raw.shape:
            raw -= dk
        else:
            raw -= float(np.mean(black or [256]))
        np.clip(raw, 0, None, out=raw)
        pl = C.build_plane(raw, order, channel)[y0:y1].astype(np.float32)
        if tilt and abs(tilt * (y1 - y0)) >= 0.5:
            for r in range(pl.shape[0]):
                pl[r] = ndshift(pl[r], -tilt * (y0 + r - row_ref), order=1, mode="nearest")
        profiles.append(pl.sum(axis=0))
    if not profiles:
        return None
    P = np.vstack(profiles)
    spec = np.median(P, axis=0)
    if len(profiles) >= 3:
        err = 1.2533 * P.std(axis=0, ddof=1) / np.sqrt(len(profiles))
    else:
        err = np.sqrt(np.maximum(spec, 1.0)) * 2.0
    err = np.maximum(err, 1e-3 * np.median(spec) + 1.0)
    return {"spec": spec, "err": err, "band": band, "n_used": len(profiles),
            "n_saturated": n_sat, "exposure_us": meta.get("exposure_us")}


# --------------------------------------------------------------------------
# smooth continuum (cubic B-spline) x template
# --------------------------------------------------------------------------
def spline_basis(npix, g0, g1, knot_px):
    from scipy.interpolate import BSpline
    nseg = max(4, int(np.ceil((g1 - g0) / float(knot_px))))
    inner = np.linspace(g0, g1 + 1e-6, nseg + 1)
    t = np.r_[[inner[0]] * 3, inner, [inner[-1]] * 3]
    nk = len(t) - 4
    x = np.arange(npix, dtype=float)
    B = np.zeros((npix, nk))
    for j in range(nk):
        c = np.zeros(nk)
        c[j] = 1.0
        B[:, j] = np.nan_to_num(BSpline(t, c, 3, extrapolate=False)(x))
    B[(x < g0) | (x > g1)] = 0.0
    return B


def continuum_solve(S, E, B, M, m, ridge=1e-7):
    """Best smooth continuum C = B@c such that S ~ C*M on pixels m.
    Linear, so it is solved exactly for every trial template."""
    A = B * M[:, None]
    Aw = A[m] / E[m, None]
    ATA = Aw.T @ Aw
    ATA[np.diag_indices_from(ATA)] += ridge * np.trace(ATA) / len(ATA) + 1e-30
    c = np.linalg.solve(ATA, Aw.T @ (S[m] / E[m]))
    return A @ c, B @ c


# --------------------------------------------------------------------------
# line fitting
# --------------------------------------------------------------------------
def _dip(p, c0, c1, c2, A, mu, sig, pc):
    d = p - pc
    return (c0 + c1 * d + c2 * d * d) * (1.0 - A * np.exp(-0.5 * ((p - mu) / sig) ** 2))


def fit_dip(y, e, pc, half):
    """Gaussian absorption on a quadratic baseline around pixel pc.
    Returns (mu, sigma_mu, depth, sigma_px) or None."""
    lo, hi = int(np.floor(pc - half)), int(np.ceil(pc + half)) + 1
    if lo < 2 or hi > len(y) - 2:
        return None
    p = np.arange(lo, hi, dtype=float)
    yy, ee = y[lo:hi], e[lo:hi]
    if not (np.all(np.isfinite(yy)) and np.all(np.isfinite(ee))) or np.max(yy) <= 0:
        return None
    nedge = max(3, len(p) // 6)
    pe = np.r_[p[:nedge], p[-nedge:]]
    ye = np.r_[yy[:nedge], yy[-nedge:]]
    b = np.polyfit(pe - pc, ye, 1)
    base = np.polyval(b, p - pc)
    k = int(np.argmin(yy / base))
    A0 = float(np.clip(1 - yy[k] / base[k], 0.02, 0.95))
    f = lambda pp, c0_, c1_, c2_, A_, mu_, s_: _dip(pp, c0_, c1_, c2_, A_, mu_, s_, pc)  # noqa: E731
    try:
        popt, pcov = curve_fit(f, p, yy, p0=[b[1], b[0], 0.0, A0, p[k], half / 2.5],
                               sigma=ee, absolute_sigma=False, maxfev=20000,
                               bounds=([-np.inf, -np.inf, -np.inf, 0.0, lo, 0.8],
                                       [np.inf, np.inf, np.inf, 1.0, hi, 2.5 * half]))
    except Exception:                                           # noqa: BLE001
        return None
    mu, smu = float(popt[4]), float(np.sqrt(abs(pcov[4, 4])))
    if not (np.isfinite(smu) and abs(mu - pc) < 0.7 * half and popt[3] > 0.01):
        return None
    return mu, smu, float(popt[3]), float(popt[5])




# --------------------------------------------------------------------------
# wavelength solution:  lam(px) = cal(px - s) + sum_i co_i * ((cal(px - s) - 550) / 100)^(i+1)
#   s  = zero point (pixel shift) - free for every stack
#   co = smooth scale correction to the Hg calibration (order 0 = none) - common to all
#        stacks in pass 2, because nothing in the instrument moved during the run
# --------------------------------------------------------------------------
class Sol:
    def __init__(self, cal_c, s, co, npix):
        self.c = np.asarray(cal_c, float)
        self.s = float(s)
        self.co = [float(v) for v in co]
        self.npix = npix
        g = np.arange(-300.0, npix + 300.0, 0.05)
        lg = self.lam(g)
        o = np.argsort(lg)
        self._g, self._lg = g[o], lg[o]

    def lam(self, px):
        l0 = np.polyval(self.c, np.asarray(px, float) - self.s)
        d = (l0 - LAMBDA_C) / 100.0
        out = l0.copy() if isinstance(l0, np.ndarray) else float(l0)
        for i, ci in enumerate(self.co):
            out = out + ci * d ** (i + 1)
        return out

    def px_of(self, lam):
        return float(np.interp(lam, self._lg, self._g, left=np.nan, right=np.nan))

    def disp(self, px):
        return float(abs(self.lam(px + 0.5) - self.lam(px - 0.5)))


def model_spec(cal_c, atlas, s, co, w, a, npix):
    sol = Sol(cal_c, s, co, npix)
    lam = sol.lam(np.arange(npix, dtype=float))
    T = atlas.at(lam, max(w, 0.3))
    T = np.where(np.isfinite(T), T, 1.0)
    return 1.0 - a * (1.0 - T), lam


def metal_mask(lam, good, blue, red, hmask=5.0):
    m = good & (lam >= blue) & (lam <= red)
    for _, nom in BALMER.values():
        m &= np.abs(lam - nom) > hmask
    m &= np.abs(lam - 397.0) > hmask              # H-epsilon on Ca II H
    for a_, b_ in TELLURIC:
        m &= ~((lam > a_) & (lam < b_))
    return m


def fit_stack(S, E, B, good, good_all, cal_c, atlas, order, args, s_start=None, fixed=None):
    """Fit the blurred atlas (H masked) to one stack.
    fixed = None   -> free: s, co[order], w, a
    fixed = (co, w) -> only s and a are free."""
    npix = len(S)
    co0 = list(fixed[0]) if fixed else [0.0] * order
    w0 = fixed[1] if fixed else args.w_guess
    if s_start is None:
        best = (np.inf, 0.0)
        for s in np.arange(-args.max_shift, args.max_shift + 0.5, 1.0):
            M, lam = model_spec(cal_c, atlas, s, co0, w0, 0.85, npix)
            m = metal_mask(lam, good, args.blue_limit, args.red_limit)
            if m.sum() < 200:
                continue
            mod, _ = continuum_solve(S, E, B, M, m)
            chi = float(np.mean(((S[m] - mod[m]) / E[m]) ** 2))
            if chi < best[0]:
                best = (chi, s)
        s_start = best[1]
    _, lam0 = model_spec(cal_c, atlas, s_start, co0, w0, 0.85, npix)
    m = metal_mask(lam0, good, args.blue_limit, args.red_limit)

    def unpack(p):
        if fixed:
            return p[0], co0, w0, p[1]
        return p[0], list(p[1:1 + order]), p[1 + order], p[2 + order]

    def resid(p):
        s, co, w, a = unpack(p)
        M, _ = model_spec(cal_c, atlas, s, co, w, a, npix)
        mod, _ = continuum_solve(S, E, B, M, m)
        return (S[m] - mod[m]) / E[m]

    if fixed:
        x0, lb, ub = [s_start, 0.85], [s_start - 15, 0.05], [s_start + 15, 1.6]
        ds = [1e-3, 1e-3]
    else:
        x0 = [s_start] + co0 + [w0, 0.85]
        lb = [s_start - 15] + [-3.0] * order + [0.5, 0.05]
        ub = [s_start + 15] + [3.0] * order + [9.0, 1.6]
        ds = [1e-3] + [1e-3] * order + [1e-2, 1e-3]
    sol = least_squares(resid, x0, bounds=(lb, ub), loss="soft_l1", f_scale=3.0,
                        diff_step=ds, max_nfev=400)
    s, co, w, a = unpack(sol.x)
    r = resid(sol.x)
    chi2 = float(np.sum(r ** 2)) / max(len(r) - len(sol.x), 1)
    M, lam = model_spec(cal_c, atlas, s, co, w, a, npix)
    # continuum for the Balmer fits: everything usable except telluric bands
    m_all = good_all.copy()
    for a_, b_ in TELLURIC:
        m_all &= ~((lam > a_) & (lam < b_))
    _, cont = continuum_solve(S, E, B, M, m_all)
    mod_m, cont_m = continuum_solve(S, E, B, M, m)
    corr = float(np.corrcoef(S[m] / cont_m[m], M[m])[0, 1])
    return {"s": float(s), "co": [float(v) for v in co], "w": float(w), "a": float(a),
            "chi2": chi2, "corr": corr, "n_px": int(m.sum()),
            "range": [float(lam[m].min()), float(lam[m].max())],
            "cont": cont, "M": M, "lam": lam}


def measure_lines(S, E, good, fit, cal_c, atlas, args, npix):
    """Balmer centres (Gaussian on the continuum-normalised spectrum), with the
    neighbour-blend correction measured on the blurred atlas with the same fit."""
    sol = Sol(cal_c, fit["s"], fit["co"], npix)
    cont = np.where(fit["cont"] > 1e-6 * np.nanmax(fit["cont"]), fit["cont"], np.nan)
    Sn, En = S / cont, E / cont
    sm = gaussian_filter1d(S, 5)
    lines, skip = {}, {}
    for n in args.lines:
        name, nom = BALMER[n]
        pc = sol.px_of(nom)
        if not np.isfinite(pc) or pc < 25 or pc > npix - 26:
            skip[n] = "off sensor"
            continue
        i = int(round(pc))
        disp = sol.disp(pc)
        half = max(8.0, args.window_fwhm * fit["w"] / disp)
        lo, hi = max(i - int(half) - 2, 0), min(i + int(half) + 3, npix)
        if not good[lo:hi].all() or sm[lo:hi].min() < args.min_line_signal * sm.max():
            skip[n] = "too faint"
            continue
        snr = float(np.median(S[i - 3:i + 4] / E[i - 3:i + 4]))
        if snr < args.min_snr:
            skip[n] = f"snr {snr:.0f}"
            continue
        fo = fit_dip(Sn, En, pc, half)
        if fo is None:
            skip[n] = "fit failed"
            continue
        rec = {"name": name, "px": fo[0], "px_err": fo[1], "depth": fo[2], "snr": snr,
               "lam": float(sol.lam(fo[0])), "lam_err": fo[1] * disp,
               "inside": bool(fit["range"][0] + 5 <= nom <= fit["range"][1] - 5)}
        blends = []
        for dw in (0.0, -0.4, 0.4):
            M, _ = model_spec(cal_c, atlas, fit["s"], fit["co"], max(0.5, fit["w"] + dw), fit["a"], npix)
            ft = fit_dip(M, np.full(npix, 1e-5), pc, half)
            blends.append(float(sol.lam(ft[0])) - atlas.h_pos[n] if ft is not None else np.nan)
        rec["blend"] = blends[0]
        rec["lam_corr"] = rec["lam"] - blends[0] if np.isfinite(blends[0]) else np.nan
        rec["lam_corr_wvar"] = [rec["lam"] - b for b in blends[1:]]
        lines[n] = rec
    return lines, skip


# --------------------------------------------------------------------------
# statistics helpers
# --------------------------------------------------------------------------
def slot_groups(items):
    groups = []
    for it in sorted(items, key=lambda q: q["time"] or 0):
        if groups and it["time"] and groups[-1][0]["time"] and it["time"] - groups[-1][0]["time"] < 150:
            groups[-1].append(it)
        else:
            groups.append([it])
    return groups


def R_of(n, lam_air):
    return 1.0 / (float(air_to_vac(lam_air)) * 1e-9 * x_n(n))


def find_calib(datadir):
    pref = os.path.join(datadir, "hg_20261031_154509", "calib.json")
    if os.path.exists(pref):
        return pref
    c = sorted(glob.glob(os.path.join(datadir, "hg_*", "calib.json")))
    return c[-1] if c else None


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------
def load_stacks(args, tilt, row_ref):
    stacks = []
    for pat in args.stacks.split(","):
        stacks += glob.glob(os.path.join(args.data, pat.strip()))
    stacks = sorted(set(d for d in stacks if os.path.isdir(d)), key=lambda d: stamp_of(d) or 0)
    darks = sorted(glob.glob(os.path.join(args.data, "dark_sun_*")))
    out = []
    for d in stacks:
        name = os.path.basename(d)
        dk = pick_dark(d, darks)
        cpath = os.path.join(d, f"ryd_spec_{args.channel}_{tilt:+.5f}_"
                                f"{os.path.basename(dk) if dk else 'nodark'}.npz")
        if os.path.exists(cpath) and not args.no_cache:
            z = np.load(cpath)
            if int(z["n_used"]) == 0:
                print(f"  {name:26s} skipped: every frame saturated")
                continue
            st = {"spec": z["spec"], "err": z["err"], "n_used": int(z["n_used"]),
                  "n_saturated": int(z["n_saturated"]), "exposure_us": int(z["exposure_us"])}
        else:
            st = extract(d, dk, tilt, row_ref, args.channel)
            try:
                if st is None:
                    np.savez(cpath, n_used=0)
                else:
                    np.savez(cpath, spec=st["spec"], err=st["err"], band=np.array(st["band"]),
                             n_used=st["n_used"], n_saturated=st["n_saturated"],
                             exposure_us=st["exposure_us"] or 0)
            except OSError:
                pass
            if st is None:
                print(f"  {name:26s} skipped: every frame saturated")
                continue
        st.update({"name": name, "time": stamp_of(d), "hhmm": hhmm(d)})
        out.append(st)
    return out


def run_order(stacks, cal_c, atlas, order, args, npix, s_starts=None):
    """Pass 1 (everything free per stack) then pass 2 (common scale + resolution)."""
    p1 = []
    for j, st in enumerate(stacks):
        f = fit_stack(st["spec"], st["err"], st["B"], st["good_metal"], st["good"], cal_c, atlas, order, args,
                      s_start=None if s_starts is None else s_starts[j])
        p1.append(f)
    ok = [f for f in p1 if f["corr"] >= 0.95]
    co_c = list(np.median(np.array([f["co"] for f in ok]), axis=0)) if order else []
    w_c = float(np.median([f["w"] for f in ok]))
    p2 = []
    for st, f1 in zip(stacks, p1):
        f = fit_stack(st["spec"], st["err"], st["B"], st["good_metal"], st["good"], cal_c, atlas, order, args,
                      s_start=f1["s"], fixed=(co_c, w_c))
        lines, skip = measure_lines(st["spec"], st["err"], st["good"], f, cal_c, atlas, args, npix)
        f.update({"lines": lines, "skip": skip})
        p2.append(f)
    return {"order": order, "co": co_c, "w": w_c, "pass1": p1, "pass2": p2,
            "co_spread": (list(np.std(np.array([f["co"] for f in ok]), axis=0)) if order else []),
            "w_spread": float(np.std([f["w"] for f in ok])), "n_ok": len(ok)}


def pooled_lines(stacks, res, args, key="lam_corr"):
    """Per line: slot means of `key` -> clipped mean, SEM."""
    items = [{"time": st["time"], "hhmm": st["hhmm"], "fit": f} for st, f in zip(stacks, res["pass2"])]
    groups = slot_groups(items)
    out = {}
    for n in args.lines:
        vals, labels, inside = [], [], []
        for g in groups:
            v = [it["fit"]["lines"][n][key] for it in g
                 if n in it["fit"]["lines"] and np.isfinite(it["fit"]["lines"][n].get(key, np.nan))
                 and it["fit"]["corr"] >= 0.95]
            if v:
                vals.append(float(np.mean(v)))
                labels.append(g[0]["hhmm"])
                inside.append(all(it["fit"]["lines"][n]["inside"] for it in g if n in it["fit"]["lines"]))
        mean, sd, sem, keep = clipped_stats(vals)
        out[n] = {"mean": mean, "sd": sd, "sem": sem, "n": int(keep.sum()), "ntot": len(vals),
                  "vals": vals, "labels": labels, "inside": bool(inside) and all(inside)}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=os.path.join(HERE, "data"))
    ap.add_argument("--calib", default=None)
    ap.add_argument("--atlas", default=os.path.join(HERE, "solarfluxintwl.asc"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--channel", default="sum")
    ap.add_argument("--stacks", default="sun_*,sunlo_*")
    ap.add_argument("--lines", default="3,4,5,6")
    ap.add_argument("--exclude-headline", default="5",
                    help="lines never used in the headline (H-gamma: blended with the G band at ~3 nm)")
    ap.add_argument("--order", type=int, default=1,
                    help="scale-correction polynomial for the headline (1 = linear: the simplest "
                         "model the metal lines support; 2 and 3 are run to measure the model systematic)")
    ap.add_argument("--max-shift", type=float, default=150.0)
    ap.add_argument("--metal-min-signal", type=float, default=0.02)
    ap.add_argument("--blue-limit", type=float, default=420.0,
                    help="no metal-line fitting blue of this (camera sensitivity cliff)")
    ap.add_argument("--red-limit", type=float, default=684.0)
    ap.add_argument("--min-line-signal", type=float, default=0.012)
    ap.add_argument("--min-snr", type=float, default=25.0)
    ap.add_argument("--window-fwhm", type=float, default=0.9)
    ap.add_argument("--knot-px", type=float, default=45.0)
    ap.add_argument("--no-cache", action="store_true")
    args = ap.parse_args()
    args.lines = [int(v) for v in args.lines.split(",") if v.strip()]
    excl = [int(v) for v in args.exclude_headline.split(",") if v.strip()]
    t0 = time.time()

    calib = args.calib or find_calib(args.data)
    if not calib or not os.path.exists(calib):
        sys.exit("no calib.json found - run calibrate.py on the mercury stack first")
    cal = json.load(open(calib))
    ex = cal.get("extraction", {})
    tilt = float(ex.get("tilt_px_per_row") or 0.0)
    rows = ex.get("rows") or [0, 0]
    row_ref = 0.5 * (rows[0] + rows[1])
    cal_c = cal["coeffs"]
    npix = int(cal.get("pixel_range", [0, 2027])[1]) + 1
    args.w_guess = float(np.clip(cal.get("instrumental_fwhm_nm_median") or 3.0, 1.5, 5.0))
    if not (args.atlas and os.path.exists(args.atlas)):
        sys.exit("the solar atlas is required: solarfluxintwl.asc (kurucz.harvard.edu/sun/fluxatlas2005)")
    atlas = Atlas(args.atlas)
    print(f"calibration {calib}: RMS {cal['rms_nm']:.3f} nm, tilt {tilt:+.4f} px/row", flush=True)

    stacks = load_stacks(args, tilt, row_ref)
    if not stacks:
        sys.exit("no usable solar stacks")
    for st in stacks:
        sm = gaussian_filter1d(st["spec"], 5)
        st["good_metal"] = sm > args.metal_min_signal * sm.max()
        st["good"] = sm > min(args.metal_min_signal, args.min_line_signal) * sm.max()
        idx = np.flatnonzero(st["good"])
        st["B"] = spline_basis(npix, idx[0], idx[-1], args.knot_px)
    print(f"{len(stacks)} solar stacks loaded ({time.time() - t0:.0f} s)", flush=True)

    orders = [args.order] + [o for o in (0, 1, 2, 3) if o != args.order]
    runs = {}
    s_starts = None
    for o in orders:
        runs[o] = run_order(stacks, cal_c, atlas, o, args, npix, s_starts=s_starts)
        if s_starts is None:
            s_starts = [f["s"] for f in runs[o]["pass1"]]
        r = runs[o]
        print(f"  scale model order {o}: common correction {np.round(r['co'], 3).tolist()} "
              f"(per-stack spread {np.round(r['co_spread'], 3).tolist()}), resolution {r['w']:.2f} nm "
              f"(spread {r['w_spread']:.2f}), {r['n_ok']}/{len(stacks)} stacks fit well  "
              f"[{time.time() - t0:.0f} s]", flush=True)

    head = runs[args.order]
    for st, f in zip(stacks, head["pass2"]):
        ln = " ".join(f"{BALMER[n][0][2:5]}" for n in f["lines"])
        sk = ", ".join(f"{BALMER[n][0][2:5]}: {r}" for n, r in f["skip"].items())
        print(f"  {st['name']:26s} s={f['s']:+6.2f}px a={f['a']:.2f} corr={f['corr']:.3f} "
              f"range {f['range'][0]:.0f}-{f['range'][1]:.0f} nm  lines: {ln}" + (f"  [{sk}]" if sk else ""))

    P_c = {o: pooled_lines(stacks, runs[o], args, "lam_corr") for o in runs}
    P_raw = pooled_lines(stacks, head, args, "lam")

    # resolution-model variant of the blend correction, per line
    def pooled_wvar(j):
        tmp = {"pass2": []}
        for f in head["pass2"]:
            g = {"lines": {}, "corr": f["corr"]}
            for n, L in f["lines"].items():
                g["lines"][n] = dict(L)
                g["lines"][n]["lam_corr"] = L["lam_corr_wvar"][j]
            tmp["pass2"].append(g)
        return pooled_lines(stacks, tmp, args, "lam_corr")
    P_w = [pooled_wvar(0), pooled_wvar(1)]

    table = {}
    for n in args.lines:
        p = P_c[args.order][n]
        if p["ntot"] == 0 or not np.isfinite(p["mean"]):
            table[n] = None
            continue
        lam = p["mean"]
        stat_nm = p["sem"] if (np.isfinite(p["sem"]) and p["n"] >= 3) else np.nan
        model_nm = max([abs(P_c[o][n]["mean"] - lam) for o in runs if o not in (args.order, 0)
                        and np.isfinite(P_c[o][n]["mean"])] or [0.0])
        blend_nm = 0.5 * abs(lam - P_raw[n]["mean"]) if np.isfinite(P_raw[n]["mean"]) else 0.0
        res_nm = max([abs(w[n]["mean"] - lam) for w in P_w if np.isfinite(w[n]["mean"])] or [0.0])
        sys_nm = float(np.sqrt(model_nm ** 2 + blend_nm ** 2 + res_nm ** 2))
        R = R_of(n, lam)
        use = (n not in excl) and p["inside"] and p["n"] >= 3 and np.isfinite(stat_nm)
        why = ("" if use else ("excluded a priori (G-band blend)" if n in excl else
                               "outside the metal-line-calibrated range" if not p["inside"] else
                               "fewer than 3 slots"))
        table[n] = {"lam": lam, "stat_nm": stat_nm, "model_nm": model_nm, "blend_nm": blend_nm,
                    "res_nm": res_nm, "sys_nm": sys_nm, "R": R, "R_stat": R * stat_nm / lam if np.isfinite(stat_nm) else np.nan,
                    "R_sys": R * sys_nm / lam, "n": p["n"], "ntot": p["ntot"], "use": use, "why": why,
                    "raw": P_raw[n]["mean"], "slots": p["vals"], "labels": p["labels"],
                    "order0": P_c[0][n]["mean"] if 0 in P_c else np.nan}

    used = [(n, t) for n, t in table.items() if t and t["use"]]
    summary = {"calib": calib, "rms_cal_nm": cal["rms_nm"], "R_H": R_H, "R_inf": R_INF,
               "n_stacks": len(stacks), "orders": {o: {"co": r["co"], "w": r["w"], "co_spread": r["co_spread"]}
                                                    for o, r in runs.items()},
               "lines": {BALMER[n][0]: t for n, t in table.items()}}
    if used:
        Rv = np.array([t["R"] for _, t in used])
        st_ = np.array([t["R_stat"] for _, t in used])
        sy_ = np.array([t["R_sys"] for _, t in used])
        w = 1.0 / (st_ ** 2 + sy_ ** 2)
        Rm = float(np.sum(w * Rv) / np.sum(w))
        stat = float(np.sqrt(np.sum(w ** 2 * st_ ** 2)) / np.sum(w))
        sysm = float(np.sum(w * sy_) / np.sum(w))           # treated as fully correlated
        chi2 = float(np.sum(w * (Rv - Rm) ** 2) / max(len(Rv) - 1, 1)) if len(Rv) > 1 else float("nan")
        infl = float(np.sqrt(chi2)) if np.isfinite(chi2) and chi2 > 1 else 1.0
        tot = float(np.hypot(stat, sysm) * infl)
        summary["headline"] = {"R": Rm, "stat": stat, "sys": sysm, "chi2": chi2, "inflate": infl,
                               "total": tot, "lines": [BALMER[n][0] for n, _ in used]}

    # ---------------- report ----------------
    L_ = []
    P = L_.append
    P("=" * 78)
    P("RYDBERG CONSTANT FROM SOLAR BALMER LINES (v3)  -  " + time.strftime("%Y-%m-%d %H:%M"))
    P("=" * 78)
    P(f"calibration: {os.path.relpath(calib, HERE)} (Hg+phosphor RMS {cal['rms_nm']:.3f} nm); "
      f"{len(stacks)} stacks in {len(slot_groups([{'time': s['time']} for s in stacks]))} slots")
    for o, r in runs.items():
        P(f"  scale model order {o}{' (headline)' if o == args.order else ''}: correction "
          f"{np.round(r['co'], 3).tolist()} nm per (100 nm)^k, resolution {r['w']:.2f} nm, "
          f"{r['n_ok']}/{len(stacks)} stacks fit well")
    P("")
    P(f"  {'line':8s} {'slots':>5s} {'lambda (nm)':>11s} {'stat':>6s} {'model':>6s} {'blend':>6s} "
      f"{'res':>5s} {'atlas':>8s} {'R (1e7/m)':>10s} {'vs R_H':>8s}  use")
    for n in args.lines:
        t = table[n]
        if t is None:
            P(f"  {BALMER[n][0]:8s}  not measured")
            continue
        P(f"  {BALMER[n][0]:8s} {t['n']:2d}/{t['ntot']:<2d} {t['lam']:11.3f} {t['stat_nm']:6.3f} "
          f"{t['model_nm']:6.3f} {t['blend_nm']:6.3f} {t['res_nm']:5.3f} {atlas.h_pos[n]:8.3f} "
          f"{t['R']/1e7:10.5f} {(t['R'] - R_H) / R_H * 100:+7.3f}%  {'YES' if t['use'] else 'no: ' + t['why']}")
    P("  (stat = SEM over slots; model = spread of the scale-correction models; blend = half the")
    P("   neighbour-blend correction; res = resolution +/-0.4 nm; all in nm)")
    P("")
    if "headline" in summary:
        h = summary["headline"]
        P(f"HEADLINE  (lines: {', '.join(h['lines'])})")
        P(f"  R = ({h['R']/1e7:.5f} +/- {h['stat']/1e7:.5f} stat +/- {h['sys']/1e7:.5f} sys) x 10^7 m^-1")
        extra = f", stretched x{h['inflate']:.2f} for line-to-line scatter" if h["inflate"] > 1 else ""
        P(f"    = ({h['R']/1e7:.5f} +/- {h['total']/1e7:.5f}) x 10^7 m^-1   [{h['total']/h['R']*100:.3f} %{extra}]")
        P(f"  line-consistency chi2/dof = {h['chi2']:.2f}" if np.isfinite(h["chi2"]) else
          "  only one line in the headline - consistency check not possible")
        P(f"  CODATA R_H   = {R_H/1e7:.5f}  ->  {(h['R']-R_H)/R_H*100:+.3f} %  = {(h['R']-R_H)/h['total']:+.2f} sigma")
        P(f"  CODATA R_inf = {R_INF/1e7:.5f}  ->  {(h['R']-R_INF)/R_INF*100:+.3f} %  = {(h['R']-R_INF)/h['total']:+.2f} sigma")
    else:
        P("HEADLINE: no line passed the rules - nothing to quote.")
    P(f"\n(run time {time.time() - t0:.0f} s)")
    txt = "\n".join(L_)
    print("\n" + txt, flush=True)

    out = args.out or os.path.join(args.data, "rydberg_" + time.strftime("%Y%m%d_%H%M%S"))
    os.makedirs(out, exist_ok=True)
    open(os.path.join(out, "summary.txt"), "w").write(txt + "\n")

    def clean(o):
        if isinstance(o, dict):
            return {str(k): clean(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [clean(v) for v in o]
        if isinstance(o, (np.floating, np.integer, np.bool_)):
            return o.item()
        if isinstance(o, np.ndarray):
            return o.tolist()
        return o
    summary["stacks"] = [{"name": st["name"], "s": f["s"], "a": f["a"], "corr": f["corr"], "chi2": f["chi2"],
                          "range": f["range"], "lines": f["lines"], "skip": f["skip"]}
                         for st, f in zip(stacks, head["pass2"])]
    json.dump(clean(summary), open(os.path.join(out, "result.json"), "w"), indent=1)
    try:
        make_plots(out, stacks, runs, head, table, summary, cal_c, atlas, args, npix)
    except Exception as exc:                                    # noqa: BLE001
        print(f"(plotting failed: {exc})")
    print(f"outputs in {out}")
    return 0


def make_plots(out, stacks, runs, head, table, summary, cal_c, atlas, args, npix):
    # 1. spectrum vs blurred atlas, best-fitting stack
    j = int(np.argmax([f["corr"] for f in head["pass2"]]))
    st, f = stacks[j], head["pass2"][j]
    S = st["spec"]
    cont = np.where(f["cont"] > 1e-6 * np.nanmax(f["cont"]), f["cont"], np.nan)
    lam, M = f["lam"], f["M"]
    g = st["good"]
    fig, ax = plt.subplots(2, 1, figsize=(14, 8), sharex=True, gridspec_kw={"height_ratios": [3, 1]})
    ax[0].plot(lam[g], (S / cont)[g], lw=0.8, color="#1f4e79", label=f"measured ({st['name']})")
    ax[0].plot(lam[g], M[g], lw=0.8, color="#c0392b", alpha=0.85,
               label=f"Kitt Peak atlas blurred to {f['w']:.2f} nm (scale model order {head['order']})")
    ax[0].axvspan(lam[g].min(), args.blue_limit, color="0.85", alpha=0.6, lw=0)
    for n, (nm_, nom) in BALMER.items():
        ax[0].axvline(nom, color="k", lw=0.5, ls=":")
        ax[0].text(nom, 0.47, nm_, rotation=90, fontsize=8, ha="right", va="bottom")
    ax[0].set_ylim(0.45, 1.1)
    ax[0].set_ylabel("normalised flux")
    ax[0].legend(loc="lower right", fontsize=8)
    ax[0].grid(alpha=0.25)
    ax[1].plot(lam[g], (S / cont - M)[g], lw=0.7, color="#333")
    ax[1].axhline(0, color="k", lw=0.5)
    ax[1].set_ylim(-0.12, 0.12)
    ax[1].set_ylabel("data - model")
    ax[1].set_xlabel("air wavelength (nm)  [grey: blue of the fitted range]")
    ax[1].grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "spectrum.png"), dpi=130)
    plt.close(fig)

    # 2. scale correction models
    fig, ax = plt.subplots(figsize=(8, 4.5))
    xx = np.linspace(400, 690, 300)
    for o, r in sorted(runs.items()):
        y = sum(ci * ((xx - LAMBDA_C) / 100) ** (i + 1) for i, ci in enumerate(r["co"])) if r["co"] else 0 * xx
        ax.plot(xx, y, lw=1.6 if o == head["order"] else 0.9, label=f"order {o}" + (" (headline)" if o == head["order"] else ""))
    for n, (nm_, nom) in BALMER.items():
        ax.axvline(nom, color="k", lw=0.5, ls=":")
        ax.text(nom, ax.get_ylim()[1] if False else 0.0, nm_, rotation=90, fontsize=7, va="bottom")
    ax.axvspan(400, args.blue_limit, color="0.85", alpha=0.6, lw=0)
    ax.set_xlabel("wavelength (nm)")
    ax.set_ylabel("correction to the Hg scale (nm)")
    ax.set_title("Scale correction measured from solar metal lines (H masked)", fontsize=10)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "scale_models.png"), dpi=130)
    plt.close(fig)

    # 3. 1/lambda_vac vs x_n
    if "headline" in summary:
        R = summary["headline"]["R"]
        fig, ax = plt.subplots(2, 1, figsize=(7, 7), sharex=True, gridspec_kw={"height_ratios": [3, 1]})
        xx = np.linspace(0, 0.25, 50)
        ax[0].plot(xx, R * xx / 1e6, color="#c0392b", lw=1, label=f"R = {R/1e7:.5f}e7 (through origin)")
        for n, t in table.items():
            if t is None:
                continue
            lv = float(air_to_vac(t["lam"])) * 1e-9
            col = "#1f4e79" if t["use"] else "0.6"
            ax[0].plot(x_n(n), 1 / lv / 1e6, "o", color=col, ms=6)
            ax[0].annotate(BALMER[n][0] + ("" if t["use"] else " (not used)"), (x_n(n), 1 / lv / 1e6),
                           xytext=(6, -10), textcoords="offset points", fontsize=8, color=col)
            tot = np.hypot(np.nan_to_num(t["R_stat"]), t["R_sys"])
            ax[1].errorbar(x_n(n), (t["R"] - R) / R * 100, yerr=tot / R * 100, fmt="o", color=col)
        ax[1].axhline(0, color="k", lw=0.5)
        ax[1].axhline((R_H - R) / R * 100, color="#2e7d32", ls="--", lw=0.8, label="CODATA R_H")
        ax[0].set_xlim(0, 0.25)
        ax[0].set_ylim(0, None)
        ax[0].set_ylabel(r"$1/\lambda_{vac}$ ($\mu$m$^{-1}$)")
        ax[0].legend(fontsize=8)
        ax[1].set_ylabel("R_n vs fit (%)")
        ax[1].set_xlabel(r"$1/4 - 1/n^2$")
        ax[1].legend(fontsize=7)
        for a in ax:
            a.grid(alpha=0.25)
        fig.tight_layout()
        fig.savefig(os.path.join(out, "rydberg_fit.png"), dpi=130)
        plt.close(fig)

    # 4. per-slot R from each headline line
    fig, ax = plt.subplots(figsize=(10, 4.5))
    labs = sorted({l for t in table.values() if t for l in t["labels"]})
    pos = {l: i for i, l in enumerate(labs)}
    for n, t in table.items():
        if not t or not t["use"]:
            continue
        ax.plot([pos[l] for l in t["labels"]], [R_of(n, v) / 1e7 for v in t["slots"]], "o-", ms=4, lw=0.8,
                label=BALMER[n][0])
    ax.axhline(R_H / 1e7, color="#2e7d32", ls="--", lw=1, label="CODATA R_H")
    ax.set_xticks(range(len(labs)))
    ax.set_xticklabels(labs, rotation=60, fontsize=7)
    ax.set_ylabel(r"R ($10^7$ m$^{-1}$)")
    ax.set_xlabel("capture slot (local time)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "per_slot.png"), dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    sys.exit(main())
