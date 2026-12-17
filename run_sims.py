"""Numerical examples of "A conical behavioral description of uncertainty" (E1-E4).

E1  gap between true and estimated behavior vs noise level, with a priori bounds;
E2  angle of the true behavior along each dominant singular direction vs the cone;
E3  fault detection with the cone and with the gap-based (circular) cones;
E4  (optional) many random systems, plus a near-constant noise sequence.
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

import cone_core as cc

# ---------------------------------------------------------------- constants
SEED = 2027
q, m, p, n, L, T = 2, 1, 1, 4, 10, 500         # main system; L and T also used in E4
d0 = m * L + n                                 # dim B0|_L of the main system
N_REAL = 50                                    # noise realizations per noise level
N_PTS = 1000                                   # random points per sanity check
N_ONLINE = 1000                                # online trajectories per fault case
ETA_GRID = np.logspace(-6, -1, 11)
DELTAS = (0.01, 0.03, 0.1, 0.3)
FAULTS = ("actuator", "sensor", "pole")
RHO_STAR = 0.3                                 # eta* := largest eta with max rho_epsbar <= 0.3
TOL_K = 1e-10                                  # w^T Q w > TOL_K ||w||^2  => outside the cone
N_SYS, N_REAL_MANY = 100, 10

OUT = Path(__file__).resolve().parent / "out"
BLUE, ORANGE, GREEN, GREY = "#0072B2", "#D55E00", "#009E73", "#7F7F7F"
FIGSIZE = (3.5, 2.3)                           # IEEE single column [in]
MS, LW = 2.5, 1.0                              # line-marker size, line width
DOT = dict(s=4, alpha=0.5, linewidths=0, zorder=2)   # per-realization dots
CHECKS: dict[str, int] = {}                    # sanity check name -> number of passes
SECTIONS: list[list[str]] = []                 # summary sections of this run


class SanityError(AssertionError):
    """A sanity check failed: stop and report."""


def check(cond, name: str, msg: str = "") -> None:
    """Assert cond (bool or array); count passes per check name."""
    ok = bool(np.all(cond))
    if not ok:
        raise SanityError(f"[{name}] FAILED {msg}")
    CHECKS[name] = CHECKS.get(name, 0) + 1


def leq(a, b, rtol: float = 1e-12) -> np.ndarray:
    """a <= b up to round-off."""
    a, b = np.asarray(a), np.asarray(b)
    return a <= b * (1 + rtol) + 1e-14

# ---------------------------------------------------------------- systems and data


def d0_of(system: cc.System) -> int:
    """d0 = m L + n = dim B|_L for L >= lag."""
    return system.m * L + system.n


def eta_tag(eta: float) -> int:
    """Nonnegative integer tag of eta for seeding."""
    return int(round(1e6 * np.log10(eta) + 1e8))


def unit_rms_C(system: cc.System, x0, u) -> cc.System:
    """Scale each output row of C so that y has unit RMS on (x0, u)."""
    y = cc.simulate(system, x0, u)[:, system.m:]
    system.C = system.C / np.sqrt(np.mean(y ** 2, axis=0))[:, None]
    return system


def check_system(system: cc.System, tag: str) -> int:
    """Check minimality and L > ell; return the lag ell."""
    check(np.linalg.matrix_rank(cc.ctrb(system)) == system.n, "sys:ctrb", tag)
    check(np.linalg.matrix_rank(cc.obsv(system, system.n)) == system.n, "sys:obsv", tag)
    ell = cc.obs_index(system)
    check(ell < L, "sys:L>ell", tag)
    return ell


def offline_data(system: cc.System, rng):
    """x0 ~ N(0,I), u ~ N(0,1); scale C to unit-RMS y; return (system, wd0)."""
    x0 = rng.standard_normal(system.n)
    u = rng.standard_normal((T, system.m))
    system = unit_rms_C(system, x0, u)
    wd0 = cc.simulate(system, x0, u)
    d0_sys = d0_of(system)
    sv = np.linalg.svd(cc.hankel(wd0, L), compute_uv=False)
    check(sv[d0_sys] / sv[d0_sys - 1] < 1e-10, "data:rank H_L(wd0)=d0",
          f"s_(d0+1)/s_d0 = {sv[d0_sys] / sv[d0_sys - 1]:.2e}")
    return system, wd0


def main_system():
    """Data-generating system of E1-E3 and its fixed offline trajectory wd0."""
    rng = np.random.default_rng(SEED)
    system = cc.random_system(rng, n, m, p)
    ell = check_system(system, "main")
    check(ell == n, "sys:ell=n", f"ell = {ell}")
    return offline_data(system, rng)


def B0_basis(system: cc.System, wd0, V):
    """Orthonormal basis Q0 of B0|_L from noise-free H_L(V . wd0), checked vs state space."""
    d0_sys = d0_of(system)
    Q0 = cc.orth_basis(cc.hankel(cc.normalize(wd0, V), L), d0_sys)
    Q_ss = cc.ss_basis(system, L, V)
    check(Q_ss.shape[1] == d0_sys, "basis:dim")
    check(cc.gap_orth(Q_ss, Q0) < 1e-8, "basis:data==state-space",
          f"gap = {cc.gap_orth(Q_ss, Q0):.2e}")
    return Q0


def noise(eta: float, k: int, shape, base=SEED) -> np.ndarray:
    """Noise realization k: e_j(t) iid uniform on [-eta, eta]."""
    rng = np.random.default_rng([base, eta_tag(eta), k])
    return rng.uniform(-eta, eta, shape)

# ---------------------------------------------------------------- one noisy data set


@dataclass
class Realization:
    """All quantities of one noisy data set, computed on normalized data."""

    H0: np.ndarray          # H_L(wd0), noise-free Hankel matrix
    E: np.ndarray           # H_L(ed), noise Hankel matrix
    H: np.ndarray           # H_L(wd) = H0 + E
    U1t: np.ndarray
    s: np.ndarray           # s_1 >= ... >= s_d0
    V1t: np.ndarray
    F0: np.ndarray          # F0 = E V1t
    eps_bar: float
    norm_E: float
    norm_F0: float
    s_1: float
    s_d0: float
    gap: float              # gap(B0|_L, Bhat)
    rho: float              # a priori bound eps_bar / s_d0
    oracle: float           # ||F0|| / s_d0 (uses the actual noise)
    wedin: float            # a posteriori Wedin bound
    alsalti: float          # Alsalti et al. bound, d = L
    certified: bool         # eps_bar < s_d0
    snr_db: float


def compute_realization(wd0, ed, V, Q0) -> Realization:
    """Normalize the data, take the truncated SVD of H_L(wd), and evaluate all bounds."""
    d0_sys = Q0.shape[1]
    wd0_n, ed_n = cc.normalize(wd0, V), cc.normalize(ed, V)
    H0, E = cc.hankel(wd0_n, L), cc.hankel(ed_n, L)
    H = H0 + E
    est = cc.estimate(H, d0_sys)
    U1t, s, V1t = est.U1t, est.s, est.V1t
    F0 = E @ V1t                                    # identity: H0 V1t = U1t S1t - F0
    eps_bar = cc.eps_bar(L, wd0.shape[0])           # ||F0|| <= ||E|| <= eps_bar
    s_d0 = s[-1]
    wedin = np.sqrt(np.linalg.norm(F0, "fro") ** 2
                    + np.linalg.norm(E.T @ U1t, "fro") ** 2) / s_d0
    return Realization(
        H0=H0, E=E, H=H, U1t=U1t, s=s, V1t=V1t, F0=F0, eps_bar=eps_bar,
        norm_E=np.linalg.norm(E, 2), norm_F0=np.linalg.norm(F0, 2), s_1=s[0], s_d0=s_d0,
        gap=cc.gap_orth(Q0, U1t), rho=eps_bar / s_d0,
        oracle=np.linalg.norm(F0, 2) / s_d0, wedin=wedin,
        alsalti=cc.alsalti_factor(wd0.shape[1], L, d0_sys) * eps_bar / s_d0,
        certified=bool(eps_bar < s_d0),
        snr_db=10 * np.log10(np.sum(wd0 ** 2) / np.sum(ed ** 2)))


def check_realization(rz: Realization, Q0, rng_points) -> None:
    """Sanity checks 1-5 on one noisy data set (see README)."""
    d0_sys, qL = Q0.shape[1], rz.U1t.shape[0]
    U1t, s = rz.U1t, rz.s
    # 1. identity: H_L(wd0) V1t = U1t S1t - F0
    residual = np.linalg.norm(rz.H0 @ rz.V1t - (U1t * s - rz.F0), 2)
    check(residual <= 1e-9 * np.linalg.norm(rz.H, 2), "1:identity", f"res = {residual:.2e}")
    # 2. a priori noise bound: ||F0|| <= ||E|| <= eps_bar
    check(leq(rz.norm_F0, rz.norm_E) and leq(rz.norm_E, rz.eps_bar), "2:F0<=E<=epsbar")
    # 3. certification from noisy data: B0|_L in F_eps_bar, hence gap <= ||F0||/s_d0 <= rho
    if rz.certified:
        check(leq(rz.gap, rz.oracle, 1e-9) and leq(rz.oracle, rz.rho),
              "3:gap<=oracle<=rho", f"{rz.gap:.3e} {rz.oracle:.3e} {rz.rho:.3e}")
        W_B0 = np.hstack([rz.H0, Q0 @ rng_points.standard_normal((d0_sys, N_PTS))])
        check(cc.in_K(U1t, s, rz.eps_bar, W_B0, TOL_K), "3:B0|_L in K_epsbar")
    # 4. quadratic description of the cone: closed form == min over beta (normal equations)
    # 5. gap-based special case: K_eps contained in K^gap with rho_eps = eps / s_d0
    eps_list = [0.5 * rz.s_d0] + ([rz.eps_bar] if rz.certified else [])
    for eps in eps_list:
        W = boundary_points(U1t, s, eps, qL, rng_points)
        value_closed = cc.cone_value(U1t, s, eps, W)
        value_brute = cc.brute_force_value(U1t, s, eps, W)
        norm2 = np.sum(W ** 2, axis=0)
        check(np.abs(value_closed - value_brute) <= 1e-8 * np.maximum(norm2, np.abs(value_closed)),
              "4:quadratic value")
        tie = np.abs(value_closed) <= 1e-8 * norm2
        check(((value_closed <= 0) == (value_brute <= 0)) | tie, "4:quadratic membership")
        inside = value_closed <= 0
        check(cc.in_Kgap(U1t, eps / rz.s_d0 * (1 + 1e-12), W[:, inside]), "5:K_eps in Kgap")


def boundary_points(U1t, s, eps, qL, rng) -> np.ndarray:
    """N_PTS points around the boundary of K_eps: w = U1t c + kappa b r_perp, kappa ~ U[0,2]."""
    c = rng.standard_normal((len(s), N_PTS)) * rng.uniform(0.1, 3.0, (len(s), 1))
    r = rng.standard_normal((qL, N_PTS))
    r -= U1t @ (U1t.T @ r)
    r /= np.linalg.norm(r, axis=0)
    b = np.sqrt(cc.Gamma(s, eps) @ c ** 2)          # distance of the boundary from Bhat
    return U1t @ c + rng.uniform(0, 2, N_PTS) * b * r

# ---------------------------------------------------------------- CSV / summary helpers


def write_csv(path: Path, rows: list[dict]) -> None:
    """Write list of dicts to CSV."""
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path: Path) -> dict[str, np.ndarray]:
    """Read CSV into dict of arrays (numeric where possible)."""
    with open(path) as f:
        rows = list(csv.DictReader(f))
    columns = {}
    for key in rows[0]:
        col = [row[key] for row in rows]
        try:
            columns[key] = np.array(col, dtype=float)
        except ValueError:
            columns[key] = np.array(col)
    return columns


def add_section(lines: list[str]) -> None:
    """Store one summary section of this run and print it."""
    SECTIONS.append(lines)
    print("\n".join(lines))


def write_summary(path: Path) -> None:
    """Write the header and all sections of this run."""
    parts = [f"Summary -- conical behavioral description of uncertainty (SEED = {SEED})\n"]
    parts += ["\n".join(lines) + "\n" for lines in SECTIONS]
    path.write_text("\n".join(parts), encoding="utf-8")


def find_eta_star(e1: dict) -> float:
    """eta* := largest grid eta with max over realizations of rho_epsbar <= RHO_STAR."""
    etas = np.unique(e1["eta"])
    ok = [eta for eta in etas if e1["rho"][e1["eta"] == eta].max() <= RHO_STAR]
    if not ok:
        raise SanityError("no grid eta with max rho_epsbar <= 0.3")
    return float(max(ok))

# ---------------------------------------------------------------- E1


def exp_gap(system, wd0) -> dict:
    """E1: gap(B0|_L, Bhat) vs noise level, with a priori / oracle / Wedin / Alsalti bounds."""
    grid = list(ETA_GRID)
    rows: list[dict] = []
    done: set = set()
    while True:
        for eta in grid:
            if eta in done:
                continue
            V = cc.V_box(eta, q)
            Q0 = B0_basis(system, wd0, V)
            for k in range(N_REAL):
                rng_points = np.random.default_rng([SEED, eta_tag(eta), k, 99])
                rz = compute_realization(wd0, noise(eta, k, (T, q)), V, Q0)
                check_realization(rz, Q0, rng_points)
                rows.append(dict(eta=eta, k=k, snr_db=rz.snr_db, s1=rz.s_1, sd0=rz.s_d0,
                                 epsbar=rz.eps_bar, normE=rz.norm_E, normF0=rz.norm_F0,
                                 gap=rz.gap, rho=rz.rho, oracle=rz.oracle, wedin=rz.wedin,
                                 alsalti=rz.alsalti, cert=int(rz.certified)))
            done.add(eta)
        frac_cert_high = np.mean([r["cert"] for r in rows if r["eta"] == max(grid)])
        frac_cert_low = np.mean([r["cert"] for r in rows if r["eta"] == min(grid)])
        if frac_cert_high > 0:                       # no saturation yet: extend upward
            grid.append(max(grid) * 10 ** 0.5)
            print(f"  [E1] extending eta grid upward to {grid[-1]:.3g} (no saturation)")
            continue
        if frac_cert_low < 1:                        # no certified regime: extend downward
            grid.insert(0, min(grid) / 10 ** 0.5)
            print(f"  [E1] extending eta grid downward to {grid[0]:.3g}")
            continue
        break
    write_csv(OUT / "e1_gap_vs_noise.csv", rows)
    e1 = read_csv(OUT / "e1_gap_vs_noise.csv")
    eta_star = find_eta_star(e1)
    lines = ["== E1: gap vs noise (fig_gap_vs_noise.pdf) ==",
             f"eta grid: {len(grid)} values in [{min(grid):.3g}, {max(grid):.3g}]"
             + ("" if len(grid) == len(ETA_GRID) else " (extended)"),
             f"N_real = {N_REAL}; noise iid U[-eta, eta]; eps_bar = {cc.eps_bar(L, T):.4f}",
             f"{'eta':>9} {'SNR[dB]':>8} {'frac cert':>9} {'max gap':>10} {'min rho':>10}"
             f" {'med rho/gap':>11} {'med orac/gap':>12} {'med wedin/gap':>13}"
             f" {'min Alsalti':>11}"]
    for eta in np.unique(e1["eta"]):
        sel = e1["eta"] == eta
        cert = e1["cert"][sel] > 0
        gap, rho = e1["gap"][sel], e1["rho"][sel]
        med_rho_gap = np.median((rho / gap)[cert]) if cert.any() else np.nan
        lines.append(f"{eta:9.3g} {e1['snr_db'][sel].mean():8.2f} {cert.mean():9.2f}"
                     f" {gap.max():10.3e} {rho.min():10.3e} {med_rho_gap:11.3g}"
                     f" {np.median(e1['oracle'][sel] / gap):12.3g}"
                     f" {np.median(e1['wedin'][sel] / gap):13.3g}"
                     f" {e1['alsalti'][sel].min():11.3g}")
    lines.append(f"eta* (largest grid eta with max rho_epsbar <= {RHO_STAR}) = {eta_star:.4g}")
    add_section(lines)
    return e1


def snr_map(e1: dict):
    """Monotone maps eta <-> SNR [dB], piecewise linear in log10(eta) (mean SNR per eta)."""
    etas = np.unique(e1["eta"])
    log_eta = np.log10(etas)
    snr = np.array([e1["snr_db"][e1["eta"] == eta].mean() for eta in etas])
    check(np.all(np.diff(snr) < 0), "plot:SNR monotone in eta")

    def interp_extrap(x, xp, fp):
        """np.interp with linear extrapolation at both ends."""
        y = np.interp(x, xp, fp)
        below, above = x < xp[0], x > xp[-1]
        y = np.where(below, fp[0] + (x - xp[0]) * (fp[1] - fp[0]) / (xp[1] - xp[0]), y)
        return np.where(above,
                        fp[-1] + (x - xp[-1]) * (fp[-1] - fp[-2]) / (xp[-1] - xp[-2]), y)

    def eta_to_snr(eta):
        return interp_extrap(np.log10(np.clip(eta, 1e-300, None)), log_eta, snr)

    def snr_to_eta(snr_db):
        return 10 ** interp_extrap(np.asarray(snr_db, float), snr[::-1], log_eta[::-1])

    return eta_to_snr, snr_to_eta


def plot_gap(args, usetex: bool = False) -> None:
    """fig_gap_vs_noise.pdf from e1_gap_vs_noise.csv."""
    plt = setup_mpl(usetex)
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FixedLocator, NullLocator, FormatStrFormatter
    e1 = read_csv(OUT / "e1_gap_vs_noise.csv")
    etas = np.unique(e1["eta"])
    fig, ax = plt.subplots(figsize=FIGSIZE, layout="constrained")
    rng = np.random.default_rng(SEED)
    x = e1["eta"] * 10 ** rng.uniform(-0.04, 0.04, len(e1["eta"]))    # jitter
    cert = e1["cert"] > 0
    rho_clipped = np.where(cert, np.minimum(1.0, e1["rho"]), 1.0)    # void certificate -> 1
    ax.scatter(x, e1["gap"], color=BLUE, **DOT)
    ax.scatter(x[cert], rho_clipped[cert], color=ORANGE, **DOT)
    ax.scatter(x[~cert], np.ones((~cert).sum()), facecolors="none", edgecolors=ORANGE,
               s=DOT["s"] + 2, linewidths=0.4, alpha=DOT["alpha"], zorder=2)
    if args.oracle:
        ax.scatter(x, np.minimum(1, e1["oracle"]), color=GREEN, **DOT)
    per_eta = lambda values, f: np.array([f(values[e1["eta"] == eta]) for eta in etas])
    ax.plot(etas, per_eta(e1["gap"], np.max), "-", color=BLUE, lw=LW)
    ax.plot(etas, per_eta(rho_clipped, np.min), "--", color=ORANGE, lw=LW)
    alsalti_clipped = np.minimum(1, np.where(cert, e1["alsalti"], 1.0))
    ax.plot(etas, per_eta(alsalti_clipped, np.min), "-.", color=GREY, lw=LW)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_ylim(top=1.5)
    ax.set_xlabel(r"noise bound $\eta$")
    ax.set_ylabel("sine of angle / bound")
    # secondary axis: SNR [dB] from the eta -> SNR map of summary.txt
    sec = ax.secondary_xaxis("top", functions=snr_map(e1))
    sec.xaxis.set_major_locator(FixedLocator([120, 100, 80, 60, 40]))
    sec.xaxis.set_major_formatter(FormatStrFormatter("%d"))
    sec.xaxis.set_minor_locator(NullLocator())
    sec.set_xlabel("SNR [dB]")
    handles = [Line2D([], [], color=BLUE, marker="o", ms=MS, lw=LW,
                      label=r"$\mathrm{gap}(\mathscr{B}^0|_L,\widehat{\mathscr{B}})$"),
               Line2D([], [], color=ORANGE, marker="o", ms=MS, ls="--", lw=LW,
                      label=r"$\rho_{\bar\varepsilon}$"),
               Line2D([], [], color=GREY, ls="-.", lw=LW, label=r"Alsalti et al. ($d=L$)")]
    if args.oracle:
        handles.append(Line2D([], [], color=GREEN, marker="o", ms=MS, lw=0,
                              label=r"$\|F_0\|/s_{d_0}$"))
    ax.legend(handles=handles, loc="lower right", frameon=True, framealpha=0.9,
              edgecolor="none")
    ax.grid(True, which="major", lw=0.3, alpha=0.5)
    fig.savefig(OUT / "fig_gap_vs_noise.pdf")
    plt.close(fig)

# ---------------------------------------------------------------- E2


def exp_dir(system, wd0, eta_star: float) -> None:
    """E2: direction-wise angle of B0|_L vs the anisotropic and isotropic bounds."""
    V = cc.V_box(eta_star, q)
    Q0 = B0_basis(system, wd0, V)
    rows = []
    for k in range(N_REAL):
        rng_points = np.random.default_rng([SEED, eta_tag(eta_star), k, 99])
        rz = compute_realization(wd0, noise(eta_star, k, (T, q)), V, Q0)
        check_realization(rz, Q0, rng_points)
        check(rz.certified, "E2:certified at eta*")
        s = rz.s
        sin_theta = cc.direction_sines(Q0, rz.U1t)
        sin_col = cc.column_sines(rz.H0 @ rz.V1t, rz.U1t)
        f_over_s = np.linalg.norm(rz.F0, axis=0) / s            # ||f_i|| / s_i
        # B0|_L in F_||F0||, read along each direction u~_i of the cone
        check(leq(sin_theta, rz.norm_F0 / s, 1e-9), "E2:sin theta_i<=||F0||/s_i")
        check(leq(rz.norm_F0 / s, rz.eps_bar / s), "E2:||F0||/s_i<=epsbar/s_i")
        check(leq(rz.eps_bar / s, rz.eps_bar / rz.s_d0), "E2:epsbar/s_i<=epsbar/s_d0")
        check(leq(sin_col, f_over_s, 1e-9) & leq(f_over_s, rz.norm_F0 / s),
              "E2:column sin<=||f_i||/s_i")
        for i in range(d0):
            rows.append(dict(k=k, i=i + 1, s_i=s[i], epsbar_s_i=rz.eps_bar / s[i],
                             epsbar_s_d0=rz.rho, F0_s_i=rz.norm_F0 / s[i],
                             sin_theta=sin_theta[i], sin_col=sin_col[i], f_i_s_i=f_over_s[i],
                             gap=rz.gap, eta=eta_star, snr_db=rz.snr_db))
    write_csv(OUT / "e2_directions.csv", rows)
    e2 = read_csv(OUT / "e2_directions.csv")
    ratio = e2["epsbar_s_i"] / e2["sin_theta"]
    s1_over_sd0 = np.array([e2["s_i"][(e2["k"] == k) & (e2["i"] == 1)][0]
                            / e2["s_i"][(e2["k"] == k) & (e2["i"] == d0)][0]
                            for k in range(N_REAL)])
    lines = ["== E2: directions (fig_directions.pdf) ==",
             f"eta* = {eta_star:.4g}, SNR = {e2['snr_db'].mean():.2f} dB, "
             f"max rho_epsbar = {e2['epsbar_s_d0'].max():.4f}",
             f"s_1/s_d0: median {np.median(s1_over_sd0):.3f} (min {s1_over_sd0.min():.3f}, "
             f"max {s1_over_sd0.max():.3f})",
             f"max gap over realizations = {e2['gap'].max():.3e}",
             f"{'i':>3} {'med s_i':>10} {'med epsb/s_i':>12} {'med F0/s_i':>11}"
             f" {'med sin th_i':>12} {'med sin col':>11} {'med (epsb/s_i)/sin th':>21}"]
    for i in range(1, d0 + 1):
        sel = e2["i"] == i
        lines.append(f"{i:3d} {np.median(e2['s_i'][sel]):10.4g}"
                     f" {np.median(e2['epsbar_s_i'][sel]):12.4e}"
                     f" {np.median(e2['F0_s_i'][sel]):11.4e}"
                     f" {np.median(e2['sin_theta'][sel]):12.4e}"
                     f" {np.median(e2['sin_col'][sel]):11.4e}"
                     f" {np.median(ratio[sel]):21.3g}")
    lines.append(f"median over (i, k) of (epsbar/s_i)/sin theta_i = {np.median(ratio):.3g}")
    lines.append(f"median over (i, k) of (epsbar/s_d0)/sin theta_i = "
                 f"{np.median(e2['epsbar_s_d0'] / e2['sin_theta']):.3g}")
    add_section(lines)


def plot_dir(args, usetex: bool = False) -> None:
    """fig_directions.pdf (or fig_directions_column.pdf) from e2_directions.csv."""
    plt = setup_mpl(usetex)
    e2 = read_csv(OUT / "e2_directions.csv")
    idx = np.arange(1, d0 + 1)
    fig, ax = plt.subplots(figsize=FIGSIZE, layout="constrained")
    rng = np.random.default_rng(SEED)
    jitter = rng.uniform(-0.18, 0.18, len(e2["i"]))                    # horizontal jitter
    med = np.array([np.median(e2["epsbar_s_i"][e2["i"] == i]) for i in idx])
    lo = np.array([np.min(e2["epsbar_s_i"][e2["i"] == i]) for i in idx])
    hi = np.array([np.max(e2["epsbar_s_i"][e2["i"] == i]) for i in idx])
    ax.fill_between(idx, lo, hi, color=ORANGE, alpha=0.2, lw=0)
    ax.plot(idx, med, "-o", color=ORANGE, ms=MS, lw=LW, label=r"$\bar\varepsilon/s_i$")
    ax.axhline(np.median(e2["epsbar_s_d0"]), color=ORANGE, ls="--", lw=LW,
               label=r"$\bar\varepsilon/s_{d_0}$")
    ax.scatter(e2["i"] + jitter, e2["F0_s_i"], marker="x", color=GREEN, s=DOT["s"], lw=0.4,
               alpha=DOT["alpha"], label=r"$\|F_0\|/s_i$")
    if args.direction == "column":
        ax.scatter(e2["i"] + jitter, e2["f_i_s_i"], marker="+", color=GREY, s=DOT["s"],
                   lw=0.4, alpha=DOT["alpha"], label=r"$\|f_i\|/s_i$")
        y_blue, label = e2["sin_col"], r"$\sin\angle(h_i,\tilde u_i)$"
    else:
        y_blue, label = e2["sin_theta"], r"$\sin\theta_i$"
    ax.scatter(e2["i"] + jitter, y_blue, color=BLUE, label=label, **DOT)
    ax.set_yscale("log")
    ax.set_xticks(idx)
    ax.set_xlim(0.4, d0 + 0.6)
    y_lo, y_hi = 0.5 * y_blue.min(), 2.0 * e2["epsbar_s_d0"].max()
    ax.set_ylim(y_lo, y_hi)
    ax.set_xlabel(r"direction $i$")
    ax.set_ylabel("sine of angle / bound")
    # legend in the empty band between eps_bar/s_d0 and eps_bar/s_1
    y_anchor = 0.8 * np.median(e2["epsbar_s_d0"])
    frac = np.log(y_anchor / y_lo) / np.log(y_hi / y_lo)
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, frac), ncol=4, frameon=False,
              handlelength=1.4, columnspacing=0.9, markerscale=1.5, borderaxespad=0.2,
              handletextpad=0.4)
    ax.grid(True, which="major", lw=0.3, alpha=0.5)
    name = "fig_directions.pdf" if args.direction == "graph" else "fig_directions_column.pdf"
    fig.savefig(OUT / name)
    plt.close(fig)

# ---------------------------------------------------------------- E3


def faulty(system: cc.System, kind: str, delta: float) -> tuple[cc.System, float]:
    """Faulty system (same order) and output gain: actuator, sensor or pole fault."""
    A, B, C = system.A.copy(), system.B.copy(), system.C.copy()
    y_gain = 1.0
    blocks = list(system.blocks)
    if kind == "healthy":
        pass
    elif kind == "actuator":                      # B <- (1-delta) B (input 1)
        B[:, 0] *= 1 - delta
    elif kind == "sensor":                        # y <- (1+delta) y
        y_gain = 1 + delta
    elif kind == "pole":                          # slowest complex pair: radius <- (1-delta)
        complex_pairs = [j for j, (_, angle) in enumerate(blocks) if angle is not None]
        j = max(complex_pairs, key=lambda j: abs(blocks[j][0]))
        blocks[j] = ((1 - delta) * blocks[j][0], blocks[j][1])
        A = cc.assemble_A(system.P, blocks)
    else:
        raise ValueError(kind)
    return cc.System(A, B, C, system.P, blocks), y_gain


def online(system: cc.System, kind: str, delta: float, V, rng, N: int) -> np.ndarray:
    """N normalized length-L trajectories (columns, qL x N) of the (faulty) system."""
    faulty_system, y_gain = faulty(system, kind, delta)
    W = np.empty((faulty_system.q * L, N))
    for j in range(N):
        w = cc.simulate(faulty_system, rng.standard_normal(faulty_system.n),
                        rng.standard_normal((L, faulty_system.m)))
        w[:, faulty_system.m:] *= y_gain
        W[:, j] = cc.normalize(w, V).reshape(-1)
    return W


def alarms(rz: Realization, W: np.ndarray, alsalti_factor: float):
    """Alarms of the three fault-detection tests: cone, gap-based, Alsalti et al."""
    alarm_cone = ~cc.in_K(rz.U1t, rz.s, rz.eps_bar, W, TOL_K)
    _, r = cc.coords(rz.U1t, W)
    norm_r, norm_w = np.linalg.norm(r, axis=0), np.linalg.norm(W, axis=0)
    alarm_gap = norm_r > rz.rho * norm_w
    rho_alsalti = alsalti_factor * rz.rho
    alarm_alsalti = (norm_r > rho_alsalti * norm_w if rho_alsalti < 1
                     else np.zeros(W.shape[1], bool))   # radius >= 1: never fires
    check(~alarm_gap | alarm_cone, "E3:alarm gap => alarm ours")
    check(~alarm_alsalti | alarm_gap, "E3:alarm Alsalti => alarm gap")
    return alarm_cone, alarm_gap, alarm_alsalti


def exp_fault(system, wd0, eta_star: float) -> None:
    """E3: fault detection rates of K_epsbar vs gap-based cones."""
    V = cc.V_box(eta_star, q)
    Q0 = B0_basis(system, wd0, V)
    factor = cc.alsalti_factor(q, L, d0)
    cases = [("healthy", 0.0)] + [(f, dl) for f in FAULTS for dl in DELTAS]
    W_cases = {case: online(system, case[0], case[1], V,
                            np.random.default_rng([SEED, 3, case_idx]), N_ONLINE)
               for case_idx, case in enumerate(cases)}
    rows = []
    for k in range(N_REAL):
        rz = compute_realization(wd0, noise(eta_star, k, (T, q)), V, Q0)
        check(rz.certified, "E3:certified at eta*")
        for case in cases:
            a_cone, a_gap, a_als = alarms(rz, W_cases[case], factor)
            if case[0] == "healthy":
                check(a_cone.sum() + a_gap.sum() + a_als.sum() == 0, "E3:no false alarms",
                      f"k={k}: {a_cone.sum()} {a_gap.sum()} {a_als.sum()}")
            rows.append(dict(fault=case[0], delta=case[1], k=k, n_traj=N_ONLINE,
                             alarms_ours=int(a_cone.sum()), alarms_gap=int(a_gap.sum()),
                             alarms_alsalti=int(a_als.sum()), rate_ours=a_cone.mean(),
                             rate_gap=a_gap.mean(), rate_alsalti=a_als.mean(),
                             rho=rz.rho, rho_alsalti=factor * rz.rho))
    write_csv(OUT / "e3_fault_raw.csv", rows)
    aggregated = []
    e3 = read_csv(OUT / "e3_fault_raw.csv")
    for case in cases:
        sel = (e3["fault"] == case[0]) & (e3["delta"] == case[1])
        row = dict(fault=case[0], delta=case[1])
        for test in ("ours", "gap", "alsalti"):
            v = e3[f"rate_{test}"][sel]
            row.update({f"{test}_mean": v.mean(), f"{test}_min": v.min(),
                        f"{test}_max": v.max()})
        row["total_alarms_ours"] = int(e3["alarms_ours"][sel].sum())
        row["total_traj"] = int(e3["n_traj"][sel].sum())
        aggregated.append(row)
    write_csv(OUT / "e3_fault.csv", aggregated)
    lines = ["== E3: fault detection (table_fault.tex) ==",
             f"eta* = {eta_star:.4g}; {N_ONLINE} online trajectories per case, {N_REAL} data sets",
             f"rho_epsbar in [{e3['rho'].min():.4f}, {e3['rho'].max():.4f}];"
             f" Alsalti rho in [{e3['rho_alsalti'].min():.3f}, {e3['rho_alsalti'].max():.3f}]"
             + (" (>= 1: test never fires)" if e3["rho_alsalti"].min() >= 1 else ""),
             f"{'fault':>9} {'delta':>6} {'ours mean [min,max]':>24} {'gap mean [min,max]':>24}"
             f" {'Alsalti mean':>12}"]
    for row in aggregated:
        lines.append(f"{row['fault']:>9} {row['delta']:6.2f}"
                     f" {row['ours_mean']:8.4f} [{row['ours_min']:.4f},{row['ours_max']:.4f}]"
                     f" {row['gap_mean']:8.4f} [{row['gap_min']:.4f},{row['gap_max']:.4f}]"
                     f" {row['alsalti_mean']:12.4f}")
    add_section(lines)


def table_fault() -> None:
    """table_fault.tex (compact: ours / gap, % per delta) and table_fault_long.tex."""
    e3 = read_csv(OUT / "e3_fault.csv")
    name = {"healthy": "none (healthy)", "actuator": "actuator gain",
            "sensor": "sensor gain", "pole": "pole radius"}

    def percent_cell(v):
        """Percent, one decimal; '100' when exactly 100."""
        return "100" if v == 1.0 else f"{100 * v:.1f}"

    # compact: one row per fault, one column per delta, cell "ours / gap"
    tex = ["\\begin{tabular}{l" + "c" * len(DELTAS) + "}", "\\hline",
           "Fault & " + " & ".join(f"$\\delta={dl:g}$" for dl in DELTAS) + " \\\\", "\\hline"]
    for fault in FAULTS:
        cells = []
        for dl in DELTAS:
            j = np.flatnonzero((e3["fault"] == fault) & (e3["delta"] == dl))[0]
            cells.append(f"{percent_cell(e3['ours_mean'][j])} / "
                         f"{percent_cell(e3['gap_mean'][j])}")
        tex.append(f"{name[fault]} & " + " & ".join(cells) + " \\\\")
    tex += ["\\hline", "\\end{tabular}"]
    (OUT / "table_fault.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")
    # long: one row per (fault, delta), with the Alsalti et al. column and false alarms
    percent = lambda v: f"{100 * v:.1f}\\%"
    tex = ["\\begin{tabular}{llccc}", "\\hline",
           "Fault & $\\delta$ & $\\Ks_{\\bar\\varepsilon}$ & $\\Kg_{\\rho_{\\bar\\varepsilon}}$"
           " & Alsalti et al. \\\\", "\\hline"]
    for j in range(len(e3["fault"])):
        fault = e3["fault"][j]
        if fault == "healthy":
            false_alarms = f"0/{int(e3['total_traj'][j])}"
            tex += [f"{name[fault]} & -- & {false_alarms} & {false_alarms} & "
                    f"{false_alarms} \\\\", "\\hline"]
            continue
        first = j == 0 or e3["fault"][j - 1] != fault
        tex.append(f"{name[fault] if first else ''} & {e3['delta'][j]:g} & "
                   f"{percent(e3['ours_mean'][j])} & {percent(e3['gap_mean'][j])} & "
                   f"{percent(e3['alsalti_mean'][j])} \\\\")
        if j + 1 == len(e3["fault"]) or e3["fault"][j + 1] != fault:
            tex.append("\\hline")
    tex.append("\\end{tabular}")
    (OUT / "table_fault_long.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")

# ---------------------------------------------------------------- E4


def exp_many(eta_star: float, main_sys, main_wd0) -> None:
    """E4: many random systems at eta*; plus near-constant noise tightness check."""
    t0 = time.time()
    rows = []
    for sys_idx in range(N_SYS):
        rng = np.random.default_rng(SEED + sys_idx)
        m_sys, p_sys = [(1, 1), (1, 2), (2, 1)][rng.integers(3)]
        n_sys = int(rng.integers(2, 7))
        system = cc.random_system(rng, n_sys, m_sys, p_sys)
        ell = check_system(system, f"sys {sys_idx}")
        system, wd0 = offline_data(system, rng)
        q_sys, d0_sys = system.q, d0_of(system)
        V = cc.V_box(eta_star, q_sys)
        Q0 = B0_basis(system, wd0, V)
        W_healthy = online(system, "healthy", 0.0, V,
                           np.random.default_rng([SEED + sys_idx, 5]), N_ONLINE)
        W_actuator = online(system, "actuator", 0.1, V,
                            np.random.default_rng([SEED + sys_idx, 6]), N_ONLINE)
        for real_idx in range(N_REAL_MANY):
            ed = noise(eta_star, real_idx, (T, q_sys), base=SEED + sys_idx)
            rng_points = np.random.default_rng([SEED + sys_idx, 8, real_idx])
            rz = compute_realization(wd0, ed, V, Q0)
            check_realization(rz, Q0, rng_points)
            row = dict(sys=sys_idx, m=system.m, p=system.p, n=system.n, ell=ell, d0=d0_sys,
                       real=real_idx, snr_db=rz.snr_db, s1_sd0=rz.s_1 / rz.s_d0, rho=rz.rho,
                       gap=rz.gap, cert=int(rz.certified), incl=-1,
                       det_ours=np.nan, det_gap=np.nan)
            if rz.certified:
                # B0|_L in F_epsbar: Img(H_L(wd0) V1t) = B0|_L, ||F0|| <= eps_bar,
                # B0|_L contained in K_epsbar (random points), gap <= rho
                gap_image = cc.gap_orth(Q0, cc.orth_basis(rz.H0 @ rz.V1t, d0_sys))
                B0_in_K = cc.in_K(rz.U1t, rz.s, rz.eps_bar,
                                  Q0 @ rng_points.standard_normal((d0_sys, N_PTS)), TOL_K).all()
                included = ((gap_image < 1e-8) and (rz.norm_F0 <= rz.eps_bar) and B0_in_K
                            and (rz.gap <= rz.rho))
                row["incl"] = int(included)
                check(included, "E4:B0|_L in F_epsbar when certified",
                      f"sys {sys_idx} real {real_idx}")
                factor = cc.alsalti_factor(q_sys, L, d0_sys)
                a_cone, a_gap, a_als = alarms(rz, W_healthy, factor)
                check(a_cone.sum() + a_gap.sum() + a_als.sum() == 0, "E4:no false alarms")
                a_cone, a_gap, _ = alarms(rz, W_actuator, factor)
                row["det_ours"], row["det_gap"] = a_cone.mean(), a_gap.mean()
            rows.append(row)
    write_csv(OUT / "e4_many.csv", rows)
    e4 = read_csv(OUT / "e4_many.csv")
    cert = e4["cert"] > 0
    q25, q50, q75 = np.percentile(e4["s1_sd0"], [25, 50, 75])
    # near-constant noise on the main system (tightness of ||E|| <= eps_bar)
    tightness = near_constant_noise(main_sys, main_wd0, eta_star)
    frac_sys_cert = np.mean([e4["cert"][e4["sys"] == k].all() for k in range(N_SYS)])
    lines = ["== E4: many random systems (table_many.tex) ==",
             f"N_sys = {N_SYS}, N_real = {N_REAL_MANY}, eta* = {eta_star:.4g}, L = {L}, T = {T}",
             f"(m,p) counts: " + ", ".join(
                 f"{mm}{pp}:{int(np.sum((e4['m'] == mm) & (e4['p'] == pp) & (e4['real'] == 0)))}"
                 for mm, pp in [(1, 1), (1, 2), (2, 1)]),
             f"SNR: mean {e4['snr_db'].mean():.2f} dB",
             f"fraction of (system, realization) with eps_bar < s_d0: {cert.mean():.3f}"
             f"  (systems certified in all realizations: {frac_sys_cert:.2f})",
             f"inclusion rate of B0|_L in F_epsbar when certified: "
             f"{e4['incl'][cert].mean() * 100:.1f}% ({int(e4['incl'][cert].sum())}/{cert.sum()})",
             f"s_1/s_d0: median {q50:.3f}, IQR [{q25:.3f}, {q75:.3f}]",
             f"actuator delta = 0.1 (input 1), certified runs: median detection ours "
             f"{np.nanmedian(e4['det_ours']):.4f}, gap-based {np.nanmedian(e4['det_gap']):.4f}"
             f" (means {np.nanmean(e4['det_ours']):.4f} / {np.nanmean(e4['det_gap']):.4f})",
             "near-constant noise (main system, eta*): " + tightness]
    tex = ["\\begin{tabular}{cccccc}", "\\hline",
           "systems & $\\bar\\varepsilon<s_{d_0}$ & $\\mathscr{B}^0|_L\\in\\Fs_{\\bar\\varepsilon}$"
           " & $s_1/s_{d_0}$ median [IQR] & $\\Ks_{\\bar\\varepsilon}$ & "
           "$\\Kg_{\\rho_{\\bar\\varepsilon}}$ \\\\", "\\hline",
           f"{N_SYS} & {100 * cert.mean():.0f}\\% & {100 * e4['incl'][cert].mean():.0f}\\% & "
           f"{q50:.1f} [{q25:.1f}, {q75:.1f}] & {100 * np.nanmedian(e4['det_ours']):.1f}\\% & "
           f"{100 * np.nanmedian(e4['det_gap']):.1f}\\% \\\\", "\\hline", "\\end{tabular}"]
    (OUT / "table_many.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")
    add_section(lines)
    print(f"E4 runtime {time.time() - t0:.1f} s")


def near_constant_noise(system, wd0, eta: float) -> str:
    """e(t) = eta ((1-a) sgn + a drift(t)), |e_j| <= eta; report ||F0||/epsbar, ||E||/epsbar."""
    rng = np.random.default_rng([SEED, 11])
    a = 0.05
    sign = rng.choice([-1.0, 1.0], q)
    phase = rng.uniform(0, 2 * np.pi, q)
    t = np.arange(T)[:, None]
    ed = eta * ((1 - a) * sign + a * np.sin(2 * np.pi * t / T + phase))
    check(np.abs(ed).max() <= eta * (1 + 1e-12), "E4:near-constant noise bounded")
    V = cc.V_box(eta, q)
    Q0 = B0_basis(system, wd0, V)
    rz = compute_realization(wd0, ed, V, Q0)
    check_realization(rz, Q0, np.random.default_rng([SEED, 12]))
    write_csv(OUT / "e4_constant_noise.csv",
              [dict(eta=eta, normE_epsbar=rz.norm_E / rz.eps_bar,
                    normF0_epsbar=rz.norm_F0 / rz.eps_bar, rho=rz.rho, gap=rz.gap,
                    oracle=rz.oracle, cert=int(rz.certified))])
    return (f"||E||/epsbar = {rz.norm_E / rz.eps_bar:.4f}, ||F0||/epsbar = "
            f"{rz.norm_F0 / rz.eps_bar:.4f}, rho_epsbar = {rz.rho:.4f}, "
            f"gap = {rz.gap:.3e}, oracle ||F0||/s_d0 = {rz.oracle:.3e}, "
            f"certified = {rz.certified}")

# ---------------------------------------------------------------- numbers for the text


def write_numbers() -> None:
    """numbers.txt: labelled numbers quoted in the text, recomputed from the CSV files."""
    e1 = read_csv(OUT / "e1_gap_vs_noise.csv")
    etas = np.unique(e1["eta"])
    snr = {eta: e1["snr_db"][e1["eta"] == eta].mean() for eta in etas}
    eta_star = find_eta_star(e1)
    lines = ["# numbers for the text (recomputed from out/*.csv)"]
    for eta in etas:
        lines.append(f"SNR at eta = {eta:.3g}: {snr[eta]:.2f} dB")
    all_cert = [eta for eta in etas if (e1["cert"][e1["eta"] == eta] > 0).all()]
    lines.append(f"largest eta with all realizations certified (eps_bar < s_d0): "
                 f"{max(all_cert):.3g} (SNR {snr[max(all_cert)]:.2f} dB)")
    sel = np.isclose(e1["eta"], 1e-2)
    lines.append(f"fraction certified at eta = 1e-2: {np.mean(e1['cert'][sel] > 0):.2f}"
                 f" ({int(np.sum(e1['cert'][sel] > 0))}/{int(sel.sum())})")
    alsalti_void = [eta for eta in etas if e1["alsalti"][e1["eta"] == eta].min() >= 1]
    lines.append(f"smallest eta with Alsalti et al. bound >= 1 (all realizations): "
                 f"{min(alsalti_void):.3g} (SNR {snr[min(alsalti_void)]:.2f} dB)")
    sel = e1["eta"] == eta_star
    gap, rho, oracle, wedin = e1["gap"][sel], e1["rho"][sel], e1["oracle"][sel], e1["wedin"][sel]
    lines += [f"eta* = {eta_star:.3g} (SNR {snr[eta_star]:.2f} dB)",
              f"at eta*: median rho_epsbar/gap = {np.median(rho / gap):.1f}",
              f"at eta*: median (||F0||/s_d0)/gap = {np.median(oracle / gap):.2f}",
              f"at eta*: median Wedin/gap = {np.median(wedin / gap):.1f}",
              f"at eta*: Wedin/oracle = {np.median(wedin / gap) / np.median(oracle / gap):.1f}"
              f" (ratio of medians); median of per-run ratio = "
              f"{np.median(wedin / oracle):.1f}",
              f"at eta*: rho/oracle = {np.median(rho / gap) / np.median(oracle / gap):.1f}"
              f" (ratio of medians); median of per-run ratio = {np.median(rho / oracle):.1f}"]
    e2 = read_csv(OUT / "e2_directions.csv")
    if np.isclose(e2["eta"][0], eta_star):
        ks = np.unique(e2["k"])
        s1_over_sd0 = [e2["s_i"][(e2["k"] == k) & (e2["i"] == 1)][0]
                       / e2["s_i"][(e2["k"] == k) & (e2["i"] == d0)][0] for k in ks]
        idx = np.arange(1, d0 + 1)
        cone_ratio = [np.median((e2["epsbar_s_i"] / e2["sin_theta"])[e2["i"] == i])
                      for i in idx]
        gap_ratio = [np.median((e2["epsbar_s_d0"] / e2["sin_theta"])[e2["i"] == i])
                     for i in idx]
        lines += [f"at eta*: s_1/s_d0 = {np.median(s1_over_sd0):.1f} (median over realizations)",
                  f"at eta*: min over i of median (eps_bar/s_i)/sin theta_i = "
                  f"{min(cone_ratio):.1f} (i = {idx[np.argmin(cone_ratio)]})",
                  f"at eta*: max over i of median (eps_bar/s_i)/sin theta_i = "
                  f"{max(cone_ratio):.1f} (i = {idx[np.argmax(cone_ratio)]})",
                  f"at eta*: max over i of median (eps_bar/s_d0)/sin theta_i = "
                  f"{max(gap_ratio):.0f} (i = {idx[np.argmax(gap_ratio)]})"]
    e3 = read_csv(OUT / "e3_fault.csv")
    healthy = e3["fault"] == "healthy"
    lines.append(f"E3: false alarms (healthy) = {int(e3['total_alarms_ours'][healthy][0])}"
                 f"/{int(e3['total_traj'][healthy][0])}")
    path = OUT / "e4_many.csv"
    if path.exists():
        e4 = read_csv(path)
        cert = e4["cert"] > 0
        q25, q50, q75 = np.percentile(e4["s1_sd0"], [25, 50, 75])
        lines += [f"E4: fraction certified = {cert.mean():.2f} ({int(cert.sum())}/{cert.size})",
                  f"E4: inclusion count = {int(e4['incl'][cert].sum())}/{int(cert.sum())}",
                  f"E4: s_1/s_d0 median = {q50:.1f}, IQR = [{q25:.1f}, {q75:.1f}]",
                  f"E4: mean detection (actuator, delta = 0.1): ours = "
                  f"{100 * np.nanmean(e4['det_ours']):.1f}%, gap = "
                  f"{100 * np.nanmean(e4['det_gap']):.1f}%"]
    path = OUT / "e4_constant_noise.csv"
    if path.exists():
        const = read_csv(path)
        lines += [f"near-constant noise: ||E||/eps_bar = {const['normE_epsbar'][0]:.2f}",
                  f"near-constant noise: ||F0||/eps_bar = {const['normF0_epsbar'][0]:.2f}"]
    (OUT / "numbers.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

# ---------------------------------------------------------------- plotting setup


def setup_mpl(usetex: bool = False):
    """IEEE single-column style: mathtext with STIX fonts, or LaTeX if usetex is True."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rc = {"font.size": 8, "axes.labelsize": 8, "legend.fontsize": 7, "xtick.labelsize": 7,
          "ytick.labelsize": 7, "pdf.fonttype": 42, "ps.fonttype": 42,
          "axes.linewidth": 0.6, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
          "savefig.bbox": "tight", "savefig.pad_inches": 0.01}
    if usetex:
        rc.update({"text.usetex": True, "font.family": "serif",
                   "text.latex.preamble": r"\usepackage{amsmath,mathrsfs}"})
    else:
        rc.update({"text.usetex": False, "mathtext.fontset": "stix",
                   "font.family": "serif", "font.serif": ["STIXGeneral"]})
    plt.rcParams.update(rc)
    return plt


def make_figure(plot_fn, args) -> None:
    """Draw one figure; with --usetex, fall back to mathtext if LaTeX rendering fails."""
    if args.usetex:
        checks_before = dict(CHECKS)                 # a failed attempt must not count twice
        try:
            plot_fn(args, usetex=True)
            return
        except SanityError:
            raise
        except Exception as err:                     # e.g. latex, dvipng or a font missing
            import matplotlib.pyplot as plt
            plt.close("all")
            CHECKS.clear()
            CHECKS.update(checks_before)
            reason = (str(err).strip().splitlines() or [""])[0][:120]
            print(f"  [plot] WARNING: usetex rendering failed ({type(err).__name__}: "
                  f"{reason}); falling back to mathtext for all figures", file=sys.stderr)
            args.usetex = False
    plot_fn(args, usetex=False)

# ---------------------------------------------------------------- main


def describe_system(system: cc.System, wd0) -> None:
    """Summary section on the data-generating system."""
    poles = np.linalg.eigvals(system.A)
    sv = np.linalg.svd(cc.hankel(wd0, L), compute_uv=False)
    lines = ["== Data-generating system ==",
             f"q = {q}, m = {m}, p = {p}, n = {n}, ell = {cc.obs_index(system)}, L = {L}, "
             f"d0 = {d0}, qL = {q * L}, T = {T}, eps_bar = {cc.eps_bar(L, T):.4f}",
             "poles: " + ", ".join(f"{abs(z):.3f}*exp(+-{abs(np.angle(z)) / np.pi:.3f}i pi)"
                                   for z in poles if z.imag > 0),
             f"y RMS = {np.sqrt(np.mean(wd0[:, 1] ** 2)):.4f}, u RMS = "
             f"{np.sqrt(np.mean(wd0[:, 0] ** 2)):.4f}",
             f"noise-free H_L(wd0) (unnormalized): s_1 = {sv[0]:.4g}, s_d0 = {sv[d0 - 1]:.4g},"
             f" s_(d0+1)/s_d0 = {sv[d0] / sv[d0 - 1]:.2e}"]
    add_section(lines)


def main() -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--exp", choices=["gap", "dir", "fault", "many", "all"], default="all")
    parser.add_argument("--eta", type=float, default=None, help="override eta* (E2-E4)")
    parser.add_argument("--replot", action="store_true",
                        help="figures, tables and numbers.txt from the CSV files only")
    parser.add_argument("--oracle", action="store_true", help="E1: also plot ||F0||/s_d0")
    parser.add_argument("--direction", choices=["graph", "column"], default="graph",
                        help="E2 figure variant (column only with --exp dir)")
    parser.add_argument("--usetex", action="store_true",
                        help="typeset figures with LaTeX (needs latex, mathrsfs, cm-super); "
                             "falls back to mathtext if rendering fails")
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    exps = ["gap", "dir", "fault", "many"] if args.exp == "all" else [args.exp]
    if args.exp != "dir":
        args.direction = "graph"                 # column variant only with --exp dir
    if args.replot:
        if "gap" in exps and (OUT / "e1_gap_vs_noise.csv").exists():
            make_figure(plot_gap, args)
        if "dir" in exps and (OUT / "e2_directions.csv").exists():
            make_figure(plot_dir, args)
        if "fault" in exps and (OUT / "e3_fault.csv").exists():
            table_fault()
        if args.exp == "all" and all((OUT / f).exists() for f in
                                     ("e1_gap_vs_noise.csv", "e2_directions.csv", "e3_fault.csv")):
            write_numbers()
        print("replot done")
        return
    t0 = time.time()
    system, wd0 = main_system()
    describe_system(system, wd0)
    eta_star = args.eta
    if "gap" in exps:
        exp_gap(system, wd0)
        make_figure(plot_gap, args)
    if eta_star is None and set(exps) & {"dir", "fault", "many"}:
        path = OUT / "e1_gap_vs_noise.csv"
        if not path.exists():
            exp_gap(system, wd0)
            make_figure(plot_gap, args)
        eta_star = find_eta_star(read_csv(path))
    if eta_star is not None:
        print(f"eta* = {eta_star:.4g}" + (" (from --eta)" if args.eta else ""))
    if "dir" in exps:
        exp_dir(system, wd0, eta_star)
        make_figure(plot_dir, args)
    if "fault" in exps:
        exp_fault(system, wd0, eta_star)
        table_fault()
    if "many" in exps:
        exp_many(eta_star, system, wd0)
    if args.exp == "all" and args.eta is None:
        write_numbers()
    lines = ["== Sanity checks (this run; all passed, count = number of assertions) =="]
    lines += [f"  {name}: {count}" for name, count in sorted(CHECKS.items())]
    add_section(lines)
    # complete runs -> summary.txt; single experiments -> summary_<exp>.txt
    write_summary(OUT / ("summary.txt" if args.exp == "all" else f"summary_{args.exp}.txt"))
    print(f"total runtime {time.time() - t0:.1f} s")


if __name__ == "__main__":
    try:
        main()
    except SanityError as err:
        print(f"\nSANITY CHECK FAILED -> STOP\n{err}", file=sys.stderr)
        sys.exit(2)
