#!/usr/bin/env python3
import numpy as np

ARM = 0.225
d   = ARM / np.sqrt(2)

MOTORS = {
    "FR": ( d, -d),
    "RR": (-d, -d),
    "RL": (-d,  d),
    "FL": ( d,  d),
}
NAMES = list(MOTORS)
R = np.array([MOTORS[n] for n in NAMES])

SPIN = np.array([-1, +1, -1, +1])

FIXED = [
    (0.600, 0.000,  0.000),
    (0.070, 0.020,  0.000),
    (0.090, 0.060,  0.000),
]

MOVABLE = [
    ("batt1", 0.330, -0.040,  0.000),
    ("batt2", 0.330, -0.040,  0.050),
    ("batt3", 0.330, -0.040, -0.050),
    ("tank",  0.030,  0.050,  0.000),
]

BOUND = 0.090

G          = 9.81
T_MAX      = 9.0
SPIN_MAX   = 0.949
TARGET_CG  = np.array([0.0, 0.0])

m_fixed = np.array([f[0] for f in FIXED])
r_fixed = np.array([[f[1], f[2]] for f in FIXED])
m_move  = np.array([m[1] for m in MOVABLE])
labels  = [m[0] for m in MOVABLE]
M_TOT   = m_fixed.sum() + m_move.sum()


def centre_of_gravity(P):
    return ((m_fixed[:, None] * r_fixed).sum(0)
            + (m_move[:, None] * P).sum(0)) / M_TOT


def corner_thrusts(cg):
    A = np.vstack([
        np.ones(4),
        R[:, 0] - cg[0],
        R[:, 1] - cg[1],
        SPIN.astype(float),
    ])
    b = np.array([M_TOT * G, 0.0, 0.0, 0.0])
    return np.linalg.solve(A, b)


def duties(T):
    return np.sqrt(np.clip(T, 0, None) / T_MAX)


LAMBDA = 4.0
BETA   = 40.0


def objective(P):
    cg = centre_of_gravity(P)
    T  = corner_thrusts(cg)
    u  = duties(T)
    soft_max = np.log(np.exp(BETA * u).sum()) / BETA
    return float(((cg - TARGET_CG) ** 2).sum() + LAMBDA * soft_max ** 2), cg, u


def gradient(P, h=1e-6):
    g = np.zeros_like(P)
    J0, _, _ = objective(P)
    for i in range(P.shape[0]):
        for k in range(2):
            Pp = P.copy()
            Pp[i, k] += h
            Jp, _, _ = objective(Pp)
            g[i, k] = (Jp - J0) / h
    return g


def descend(P0, lr=0.02, steps=4000, tol=1e-12):
    P = P0.copy()
    hist = []
    for s in range(steps):
        J, cg, u = objective(P)
        hist.append((s, J, cg.copy(), u.copy(), P.copy()))
        g = gradient(P)
        if np.linalg.norm(g) < tol:
            break
        P = np.clip(P - lr * g, -BOUND, BOUND)
    return P, hist


if __name__ == "__main__":
    P0 = np.array([[m[2], m[3]] for m in MOVABLE])

    J0, cg0, u0 = objective(P0)
    print("=" * 62)
    print("BEFORE — where you actually put them by hand")
    print("=" * 62)
    print(f"  total mass      {M_TOT*1000:7.0f} g   ({M_TOT*2.20462:.2f} lb)")
    print(f"  CG offset       x {cg0[0]*1000:+6.1f} mm   y {cg0[1]*1000:+6.1f} mm")
    print(f"  worst corner    {NAMES[u0.argmax()]}  at {u0.max():.3f} "
          f"of {SPIN_MAX:.3f} ceiling")
    print("  duties          " + "  ".join(f"{n} {v:.3f}" for n, v in zip(NAMES, u0)))
    print(f"  objective J     {J0:.6f}")

    Pf, hist = descend(P0)
    Jf, cgf, uf = objective(Pf)

    print()
    print("=" * 62)
    print("AFTER — what the optimiser says")
    print("=" * 62)
    print(f"  CG offset       x {cgf[0]*1000:+6.1f} mm   y {cgf[1]*1000:+6.1f} mm")
    print(f"  worst corner    {NAMES[uf.argmax()]}  at {uf.max():.3f}")
    print("  duties          " + "  ".join(f"{n} {v:.3f}" for n, v in zip(NAMES, uf)))
    print(f"  objective J     {Jf:.6f}   ({len(hist)} steps)")
    print()
    print("  placements:")
    for lab, p0, pf in zip(labels, P0, Pf):
        d_mm = np.linalg.norm(pf - p0) * 1000
        print(f"    {lab:6s} ({p0[0]*1000:+6.1f},{p0[1]*1000:+6.1f}) -> "
              f"({pf[0]*1000:+6.1f},{pf[1]*1000:+6.1f}) mm   moved {d_mm:5.1f} mm")

    print()
    print("=" * 62)
    print("⭐ THE LINE FOR THE VIDEO")
    print("=" * 62)
    moved = np.linalg.norm(Pf - P0, axis=1).mean() * 1000
    print(f"  Hand placement vs optimiser: {moved:.1f} mm average difference.")
    print(f"  CG by hand {np.linalg.norm(cg0)*1000:.1f} mm off centre,")
    print(f"  CG optimised {np.linalg.norm(cgf)*1000:.1f} mm off centre.")
    print()
    print("  If those are close — that is the story. You did it by feel")
    print("  and the math agreed. Say exactly that.")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        n = 140
        xs = np.linspace(-0.05, 0.05, n)
        ys = np.linspace(-0.05, 0.05, n)
        Z = np.zeros((n, n))
        for i, yy in enumerate(ys):
            for j, xx in enumerate(xs):
                T = corner_thrusts(np.array([xx, yy]))
                Z[i, j] = duties(T).max()

        fig, ax = plt.subplots(figsize=(7, 6))
        cf = ax.contourf(xs * 1000, ys * 1000, Z, levels=28, cmap="magma")
        ax.contour(xs * 1000, ys * 1000, Z, levels=[SPIN_MAX],
                   colors="cyan", linewidths=2.5)
        plt.colorbar(cf, ax=ax, label="worst-corner duty")

        path = np.array([np.array(h[2]) * 1000 for h in hist])
        ax.plot(path[:, 0], path[:, 1], "w-", lw=1.6, alpha=.9)
        ax.plot(cg0[0] * 1000, cg0[1] * 1000, "wo", ms=9, label="by hand")
        ax.plot(cgf[0] * 1000, cgf[1] * 1000, "c*", ms=18, label="optimised")
        ax.set_xlabel("CG offset, nose-tail (mm)")
        ax.set_ylabel("CG offset, left-right (mm)")
        ax.set_title("Worst-corner duty vs centre of gravity\n"
                     "cyan line = MOT_SPIN_MAX, the ceiling both fires crossed")
        ax.legend()
        fig.tight_layout()
        fig.savefig("cg_optimisation.png", dpi=200)
        print("\n  → wrote cg_optimisation.png")
    except ImportError:
        print("\n  (matplotlib not installed — skipped the plot)")
