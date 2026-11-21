#!/usr/bin/env python3
"""Concept sheets for module 04 (portfolio mathematics).

One page per notebook that summarizes its central idea. Every number is computed here from
the same parameters, data and random seeds the notebook uses (same order of rng draws), and is
checked against the notebook's printed outputs with asserts.
Images are written to modules/04_portfolio_mathematics/img/.

Run from anywhere:  python scripts/make_module_04_concept_images.py
"""
import warnings
from functools import partial

import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import FuncFormatter
from scipy.optimize import minimize

from viz_style import (REPO, SURFACE, INK, INK2, MUTED, BLUE, BLUE_LIGHT, ORANGE, AQUA, GRID,
                       new_figure, grid, heat, panel)
from viz_style import save as _save

MODULE = REPO / "modules" / "04_portfolio_mathematics"
save = partial(_save, folder=MODULE / "img")

ORANGE_LIGHT = "#f8c9b3"
PURPLE = "#7d5ba6"
# diverging map for signed values in [-1, 1]: blue (negative) - surface - orange (positive)
DIVERGING = LinearSegmentedColormap.from_list("div", ["#1c5cab", "#86b6ef", SURFACE, "#f2a07c", "#c4481a"])

# the three-asset CHF universe shared by notebooks 01, 03, 04 and 05 (annual, decimals)
ASSETS = ["Swiss equities", "Global equities", "Swiss bonds"]
SHORT = ["Swiss eq.", "Global eq.", "Swiss bonds"]
VOLS = np.array([0.16, 0.17, 0.05])
CORR = np.array([[1.0, 0.8, 0.1], [0.8, 1.0, 0.0], [0.1, 0.0, 1.0]])
MU = np.array([0.065, 0.07, 0.02])
SIGMA = np.diag(VOLS) @ CORR @ np.diag(VOLS)
RF = 0.005


# ================================================================ helpers
def pct_axis(ax, axis="y", decimals=0):
    fmt = FuncFormatter(lambda v, _: f"{v:.{decimals}%}".replace("-", "−"))
    (ax.yaxis if axis == "y" else ax.xaxis).set_major_formatter(fmt)


def chf(amount):
    return f"CHF {amount:,.0f}"


def gmv_weights(Sigma):
    x = np.linalg.solve(Sigma, np.ones(Sigma.shape[0]))
    return x / x.sum()


def gmv_variance(Sigma):
    ones = np.ones(Sigma.shape[0])
    return 1.0 / (ones @ np.linalg.solve(Sigma, ones))


def tangency_weights(mu, Sigma, rf):
    x = np.linalg.solve(Sigma, mu - rf)
    return x / x.sum()


def signed_heat(fig, ax, matrix, labels, title):
    """Correlation-style heatmap in [-1, 1] with value labels."""
    image = ax.imshow(matrix, cmap=DIVERGING, vmin=-1, vmax=1)
    n = matrix.shape[0]
    for i in range(n):
        for j in range(n):
            v = matrix[i, j]
            ax.text(j, i, f"{v:+.2f}".replace("-", "−") if i != j else "1", ha="center", va="center", fontsize=12,
                    color="white" if abs(v) > 0.6 else INK)
    ax.set_xticks(range(n), labels)
    ax.set_yticks(range(n), labels)
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    cbar = fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("correlation")
    cbar.outline.set_visible(False)
    ax.set_title(title)


# ================================================================ notebook 01
def sheet_01_portfolio_variance():
    Sigma, mu = SIGMA, MU
    assert np.round(Sigma, 5).tolist() == [[0.0256, 0.02176, 0.0008], [0.02176, 0.0289, 0.0],
                                           [0.0008, 0.0, 0.0025]]
    w = np.array([0.4, 0.3, 0.3])
    port_mu, port_var = w @ mu, w @ Sigma @ w
    port_vol = np.sqrt(port_var)
    assert f"{port_mu:.2%}" == "5.30%" and f"{port_var:.6f}" == "0.012336" and f"{port_vol:.2%}" == "11.11%"

    contrib = np.outer(w, w) * Sigma
    share = contrib / port_var
    assert np.round(share, 3).tolist() == [[0.332, 0.212, 0.008], [0.212, 0.211, 0.0], [0.008, 0.0, 0.018]]
    row_share = share.sum(axis=1)
    assert np.round(row_share, 3).tolist() == [0.551, 0.423, 0.026]
    eq_eq_cov = share[0, 1] + share[1, 0]

    # the notebook's rng(42) sequence: 200,000 months, then 10 years of daily returns
    rng = np.random.default_rng(42)
    periods_per_year = 12
    r = rng.multivariate_normal(mu / periods_per_year, Sigma / periods_per_year, size=200_000)
    sim_var = (r @ w).var(ddof=1) * periods_per_year
    assert f"{sim_var:.6f}" == "0.012392"
    b = np.array([0.3, 0.4, 0.3])
    active = w - b
    te = np.sqrt(active @ Sigma @ active)
    cov_wb = w @ Sigma @ b
    assert f"{te:.2%}" == "1.05%" and f"{cov_wb:.6f}" == "0.012373"
    assert f"{(r @ active).std(ddof=1) * np.sqrt(periods_per_year):.2%}" == "1.05%"
    daily_r = rng.multivariate_normal(np.zeros(3), Sigma / 252, size=10 * 252)
    vols_hat = np.sqrt(np.diag(np.cov(daily_r, rowvar=False) * 252))
    assert np.round(vols_hat, 4).tolist() == [0.1630, 0.1727, 0.0507]

    sigma_stock, rho_stock = 0.30, 0.3

    def eq_vol(n, rho, sigma=sigma_stock):
        return np.sqrt(sigma**2 / n + (1 - 1 / n) * rho * sigma**2)

    printed = {1: "30.00%", 2: "24.19%", 5: "19.90%", 10: "18.25%", 30: "17.06%", 100: "16.62%", 500: "16.47%"}
    for n, text in printed.items():
        assert f"{eq_vol(n, rho_stock):.2%}" == text
    floor = sigma_stock * np.sqrt(rho_stock)
    assert f"{floor:.2%}" == "16.43%"
    weighted_avg_vol = w @ VOLS

    fig = new_figure("Portfolio variance is one quadratic form: σ²ₚ = wᵀΣw",
                     "wᵀΣw = Σᵢ Σⱼ wᵢwⱼΣᵢⱼ with Σ = DCD.   n variance terms, n(n−1) covariance terms: "
                     "the covariances dominate and set a floor no diversification removes.")
    gs = grid(fig, top=0.82, wspace=0.32, hspace=0.55)

    ax = fig.add_subplot(gs[0, 0].subgridspec(2, 1, height_ratios=[0.1, 1], hspace=0)[1])
    labels = [[f"{share[i, j]:.1%}" for j in range(3)] for i in range(3)]
    heat(ax, share, ["Swiss\neq.", "Global\neq.", "Swiss\nbonds"], SHORT, "Share of wᵀΣw from each term wᵢwⱼΣᵢⱼ", "", "",
         labels=labels, vmax=share.max(), highlight_cells=[(0, 1), (1, 0)], fontsize=12)
    ax.set_title("Share of wᵀΣw from each term wᵢwⱼΣᵢⱼ", pad=28)
    ax.text(1.5, 3.2, f"equity–equity covariance: {eq_eq_cov:.0%} of the total",
            ha="center", va="top", fontsize=10.5, color=ORANGE, weight="bold")

    ax = fig.add_subplot(gs[0, 1])
    pos = np.arange(3)
    width = 0.38
    ax.bar(pos - width / 2, w, width=width - 0.04, color=BLUE_LIGHT, label="capital weight wᵢ", zorder=2)
    ax.bar(pos + width / 2, row_share, width=width - 0.04, color=BLUE, label="share of variance", zorder=2)
    for p, v in zip(pos, w):
        ax.text(p - width / 2, v + 0.012, f"{v:.0%}", ha="center", va="bottom", fontsize=10)
    for p, v in zip(pos, row_share):
        ax.text(p + width / 2, v + 0.012, f"{v:.1%}", ha="center", va="bottom", fontsize=10, weight="bold")
    ax.set_xticks(pos, SHORT)
    ax.set_ylim(0, 0.68)
    pct_axis(ax)
    ax.grid(axis="y", zorder=0)
    ax.legend(loc="upper right", fontsize=9.5)
    ax.set_title("Capital is not risk: row sums of the table")

    panel(fig.add_subplot(gs[0, 2]), "11.11% on CHF 1,000,000", [
        "w = (0.4, 0.3, 0.3), annual returns, decimals:",
        f"E[Rₚ] = wᵀμ = {port_mu:.2%},   wᵀΣw = {port_var:.6f}",
        f"σₚ = √{port_var:.6f} = {port_vol:.2%} per year",
        "",
        f"Expected gain {chf(port_mu * 1e6)} a year;",
        f"a one-sigma year is ±{chf(port_vol * 1e6)} around it.",
        f"Monthly: Σ/12, so σ = {port_vol / np.sqrt(12):.2%} per month.",
        "",
        f"Check: 200,000 simulated months give {sim_var:.6f}",
        "annualized (theory 0.012336).",
    ], spacing=0.083)

    ax = fig.add_subplot(gs[1, 0])
    n_grid = np.arange(1, 101)
    colors = {0.0: AQUA, 0.1: BLUE_LIGHT, 0.3: BLUE, 0.6: ORANGE}
    for rho_value, color in colors.items():
        ax.plot(n_grid, eq_vol(n_grid, rho_value), color=color, linewidth=2.2 if rho_value == 0.3 else 1.6,
                label=f"ρ = {rho_value}")
        ax.axhline(sigma_stock * np.sqrt(rho_value), color=color, linestyle=":", linewidth=1.2)
    for n in [1, 10, 30]:
        v = eq_vol(n, rho_stock)
        ax.plot(n, v, "o", color=INK, markersize=5, zorder=4)
        ax.annotate(f"n = {n}: {v:.1%}", (n, v), textcoords="offset points", xytext=(6, 9), fontsize=9.5)
    ax.text(99, floor - 0.015, f"floor σ√ρ = {floor:.2%}", ha="right", fontsize=9.5, color=BLUE)
    ax.set_ylim(0, 0.32)
    ax.set_xlabel("number of stocks n (equal weights, σ = 30% each)")
    ax.set_ylabel("portfolio volatility (annual)")
    pct_axis(ax)
    ax.grid(True)
    ax.legend(loc="upper right", fontsize=9, ncol=2)
    ax.set_title("σ²/n vanishes, ρσ² stays")

    ax = fig.add_subplot(gs[1, 1])
    rho_grid = np.linspace(-1, 1, 201)
    s1, s2 = VOLS[0], VOLS[1]
    te_curve = 0.1 * np.sqrt(s1**2 + s2**2 - 2 * rho_grid * s1 * s2)
    ax.plot(rho_grid, te_curve, color=BLUE, linewidth=2.2)
    ax.plot(0.8, te, "o", color=ORANGE, markersize=8, zorder=4)
    ax.annotate(f"ρ = 0.8 (the notebook): TE = {te:.2%}", (0.8, te), textcoords="data",
                xytext=(-0.95, 0.006), ha="left", fontsize=10, color=ORANGE, weight="bold",
                arrowprops=dict(arrowstyle="-", color=ORANGE))
    te_zero = 0.1 * np.sqrt(s1**2 + s2**2)
    ax.plot(0, te_zero, "o", color=INK2, markersize=6, zorder=4)
    ax.annotate(f"ρ = 0: {te_zero:.2%}", (0, te_zero), textcoords="offset points", xytext=(8, 6), fontsize=9.5)
    ax.axhline(0.02, color=INK2, linestyle="--", linewidth=1.1)
    ax.text(-0.98, 0.0205, "a 2% tracking-error budget", fontsize=9.5, color=INK2, va="bottom")
    ax.set_ylim(0, 0.036)
    ax.set_xlabel("correlation of Swiss and global equities")
    ax.set_ylabel("tracking error (annual)")
    pct_axis(ax, decimals=1)
    ax.grid(True)
    ax.set_title("TE² = (w−b)ᵀΣ(w−b): 10 pp global → Swiss")

    panel(fig.add_subplot(gs[1, 2]), "The usual misreadings", [
        "“σₚ is the weighted average of the σᵢ.”",
        f"  0.4·16% + 0.3·17% + 0.3·5% = {weighted_avg_vol:.1%},",
        f"  but σₚ = {port_vol:.2%}: true only when every ρ = 1.",
        "",
        "“Many stocks make a portfolio safe.”",
        f"  500 stocks, σ = 30%, ρ = 0.3: still {eq_vol(500, rho_stock):.2%}.",
        "  Only stock-specific risk goes; market risk stays.",
        "",
        "Bets between correlated assets are cheap in TE;",
        f"  Cov(w, b) = wᵀΣb = {cov_wb:.6f}, corr {cov_wb / np.sqrt(port_var * (b @ Sigma @ b)):.4f}.",
    ], spacing=0.083)
    save(fig, name="01_portfolio_variance.png")


# ================================================================ notebook 02
def min_eigenvalue(matrix):
    return np.linalg.eigvalsh(matrix)[0]


def has_cholesky(matrix):
    try:
        np.linalg.cholesky(matrix)
        return True
    except np.linalg.LinAlgError:
        return False


def sheet_02_psd():
    good_corr = CORR
    bad_corr = np.array([[1.0, 0.9, 0.9], [0.9, 1.0, -0.9], [0.9, -0.9, 1.0]])
    assert np.round(np.linalg.eigvalsh(good_corr), 3).tolist() == [0.194, 1.0, 1.806]
    bad_eigs = np.linalg.eigvalsh(bad_corr)
    assert np.round(bad_eigs, 3).tolist() == [-0.8, 1.9, 1.9]
    assert f"{np.linalg.det(bad_corr):+.3f}" == "-2.888" and not has_cholesky(bad_corr)

    w_start, d = np.array([1.0, 0.0, 0.0]), np.array([-2.0, 1.0, 1.0])
    assert f"{d @ bad_corr @ d:+.2f}" == "-3.00"
    t_grid = np.linspace(0, 3, 301)
    var_path = np.array([(w_start + t * d) @ bad_corr @ (w_start + t * d) for t in t_grid])
    w_neg = w_start + d
    assert f"{w_neg @ bad_corr @ w_neg:+.2f}" == "-2.40"

    # the notebook's rng(42) sequence
    rng = np.random.default_rng(42)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        draws = rng.multivariate_normal(np.zeros(3), bad_corr, size=100_000)
    assert np.round(np.corrcoef(draws, rowvar=False), 2).tolist() == [[1.0, 0.24, 0.24], [0.24, 1.0, -0.24],
                                                                      [0.24, -0.24, 1.0]]

    rho_12, rho_13 = 0.9, 0.9
    half_width = np.sqrt((1 - rho_12**2) * (1 - rho_13**2))
    lo, hi = rho_12 * rho_13 - half_width, rho_12 * rho_13 + half_width
    assert f"{lo:.2f}" == "0.62" and f"{hi:.2f}" == "1.00"
    rho_23_grid = np.linspace(-1, 1, 401)
    min_eigs = np.array([min_eigenvalue(np.array([[1, rho_12, rho_13], [rho_12, 1, r23], [rho_13, r23, 1]]))
                         for r23 in rho_23_grid])

    regime_corrs = [
        np.array([[1, 0.9, 0.5], [0.9, 1, 0.5], [0.5, 0.5, 1]]),
        np.array([[1, 0.5, 0.9], [0.5, 1, 0.4], [0.9, 0.4, 1]]),
        np.array([[1, 0.0, 0.0], [0.0, 1, -0.9], [0.0, -0.9, 1]]),
    ]
    blocks = []
    for C_regime, miss in zip(regime_corrs, [2, 1, 0]):
        block = rng.multivariate_normal(np.zeros(3), 0.01**2 * C_regime, size=250)
        block[:, miss] = np.nan
        blocks.append(block)
    daily = np.vstack(blocks)
    pairwise = np.eye(3)
    for i in range(3):
        for j in range(i + 1, 3):
            both = ~np.isnan(daily[:, i]) & ~np.isnan(daily[:, j])
            pairwise[i, j] = pairwise[j, i] = np.corrcoef(daily[both, i], daily[both, j])[0, 1]
    assert np.round(pairwise, 2).tolist() == [[1.0, 0.88, 0.9], [0.88, 1.0, -0.9], [0.9, -0.9, 1.0]]
    pairwise_eigs = np.linalg.eigvalsh(pairwise)
    assert np.round(pairwise_eigs, 3).tolist() == [-0.778, 1.875, 1.903]

    n_assets, n_months, periods_per_year = 50, 36, 12
    C_true = np.full((n_assets, n_assets), 0.3)
    np.fill_diagonal(C_true, 1.0)
    Sigma_true = (0.25**2 / periods_per_year) * C_true
    monthly_r = rng.multivariate_normal(np.zeros(n_assets), Sigma_true, size=n_months)
    Sigma_hat = np.cov(monthly_r, rowvar=False)
    eigvals_hat, eigvecs_hat = np.linalg.eigh(Sigma_hat)
    assert np.linalg.matrix_rank(Sigma_hat) == 35 and np.sum(eigvals_hat < 1e-12) == 15
    null_space = eigvecs_hat[:, eigvals_hat < 1e-12]
    q = null_space[:, np.argmax(np.abs(null_space.sum(axis=0)))]
    w_fake = q / q.sum()
    gross = np.abs(w_fake).sum()
    in_sample_vol = np.sqrt(max(w_fake @ Sigma_hat @ w_fake, 0) * periods_per_year)
    true_vol = np.sqrt(w_fake @ Sigma_true @ w_fake * periods_per_year)
    assert f"{gross:.1f}" == "9.1" and f"{in_sample_vol:.2%}" == "0.00%" and f"{true_vol:.2%}" == "37.87%"

    spectra = {}
    for T in [36, 120, 600]:
        sample = rng.multivariate_normal(np.zeros(n_assets), Sigma_true, size=T)
        spectra[T] = np.sort(np.linalg.eigvalsh(np.cov(sample, rowvar=False)))[::-1] * periods_per_year
    eig_true = np.sort(np.linalg.eigvalsh(Sigma_true))[::-1] * periods_per_year

    eigvals, eigvecs = np.linalg.eigh(bad_corr)
    C_psd = eigvecs @ np.diag(np.maximum(eigvals, 1e-6)) @ eigvecs.T
    dd = np.sqrt(np.diag(C_psd))
    C_rep = C_psd / np.outer(dd, dd)
    assert np.round(C_rep, 3).tolist() == [[1.0, 0.5, 0.5], [0.5, 1.0, -0.5], [0.5, -0.5, 1.0]]
    assert f"{min_eigenvalue(C_rep):+.2e}" == "+7.89e-07" and has_cholesky(C_rep)

    fig = new_figure("Σ must be positive semi-definite: wᵀΣw ≥ 0 for every w",
                     "wᵀΣw = Σₖ λₖ (qₖᵀw)²: each eigenvector qₖ is a portfolio and λₖ its variance.   "
                     "One λₖ < 0 is a portfolio with negative variance.")
    gs = grid(fig, top=0.82, wspace=0.42, hspace=0.55)

    ax = fig.add_subplot(gs[0, 0])
    ax.axvspan(lo, hi, color=AQUA, alpha=0.15, linewidth=0)
    ax.plot(rho_23_grid, min_eigs, color=BLUE, linewidth=2.2)
    ax.axhline(0, color=INK2, linewidth=1)
    ax.axvline(-0.9, color=ORANGE, linestyle="--", linewidth=1.4)
    ax.plot(-0.9, bad_eigs[0], "o", color=ORANGE, markersize=8, zorder=4)
    ax.annotate(f"ρ₂₃ = −0.9: λ_min = {bad_eigs[0]:.1f}".replace("-", "−"), (-0.9, bad_eigs[0]), textcoords="offset points",
                xytext=(10, -4), fontsize=10, color=ORANGE, weight="bold")
    ax.text(lo - 0.04, -0.62, f"PSD only for\nρ₂₃ ∈ [{lo:.2f}, {hi:.2f}]", ha="right", fontsize=10, color=AQUA,
            weight="bold")
    ax.set_xlabel("ρ₂₃ (with ρ₁₂ = ρ₁₃ = 0.9)")
    ax.set_ylabel("smallest eigenvalue of C")
    ax.grid(True)
    ax.set_title("Correlations constrain each other")

    ax = fig.add_subplot(gs[0, 1])
    ax.plot(t_grid, var_path, color=BLUE, linewidth=2.2)
    ax.axhline(0, color=INK2, linewidth=1)
    ax.fill_between(t_grid, var_path, 0, where=var_path < 0, color=ORANGE, alpha=0.25, linewidth=0)
    ax.plot(1, w_neg @ bad_corr @ w_neg, "o", color=ORANGE, markersize=8, zorder=4)
    ax.annotate("t = 1: w = (−1, 1, 1), sums to 1,\nvariance −2.40", (1, -2.4), textcoords="offset points",
                xytext=(-20, -62), fontsize=10, color=ORANGE, weight="bold")
    ax.text(0.05, -21, "dᵀCd = −3: variance → −∞,\nan optimizer levers it",
            ha="left", va="center", fontsize=10, color=INK2)
    ax.set_xlabel("step t along w = (1, 0, 0) + t·(−2, 1, 1)")
    ax.set_ylabel("portfolio variance (correlation units)")
    ax.grid(True)
    ax.set_title("The bad matrix has a negative-variance portfolio")

    panel(fig.add_subplot(gs[0, 2]), "Each entry valid, the set impossible", [
        "C with ρ₁₂ = ρ₁₃ = 0.9, ρ₂₃ = −0.9:",
        "  det C = −2.888, eigenvalues (−0.8, 1.9, 1.9).",
        "  No Cholesky factor; NumPy only warns, and",
        "  its draws have correlations ±0.24.",
        "",
        "Admissible ρ₂₃ = ρ₁₂ρ₁₃ ± √((1−ρ₁₂²)(1−ρ₁₃²))",
        "  = 0.81 ± 0.19 = [0.62, 1]",
        "",
        "Eigenvalue clipping: every 0.9 → 0.5,",
        "  λ_min −0.800 → +7.89e−07.",
        "  A repair this big means: fix the inputs.",
    ], spacing=0.083)

    ax = fig.add_subplot(gs[1, 0])
    signed_heat(fig, ax, pairwise, ["asset 1", "asset 2", "asset 3"],
                f"Pairwise windows: λ_min = {pairwise_eigs[0]:.3f}".replace("-", "−"))

    ax = fig.add_subplot(gs[1, 1])
    ranks = np.arange(1, n_assets + 1)
    for T, color in [(36, ORANGE), (120, BLUE_LIGHT), (600, BLUE)]:
        ax.semilogy(ranks, np.maximum(spectra[T], 1e-20), marker=".", markersize=4, color=color,
                    linewidth=1.4, label=f"T = {T} months")
    ax.semilogy(ranks, eig_true, color=INK, linestyle="--", linewidth=1.3, label="true Σ")
    ax.text(25, 1e-18, "15 zero eigenvalues →", ha="center", va="bottom", fontsize=9.5, color=ORANGE)
    ax.set_ylim(1e-20, 10)
    ax.set_xlabel("eigenvalue rank (50 stocks)")
    ax.set_ylabel("eigenvalue, annualized (log)")
    ax.grid(True, which="major")
    ax.legend(loc="center left", fontsize=9)
    ax.set_title("n > T: the sample Σ is singular")

    panel(fig.add_subplot(gs[1, 2]), "The optimizer finds the hole", [
        "50 stocks, 36 months: rank 35, 15 zero λ.",
        f"Null-space portfolio, sum 1, gross {gross:.1f}x:",
        f"  in-sample vol {in_sample_vol:.2%}, true {true_vol:.2%} p.a.",
        "On CHF 1,000,000 the model says riskless;",
        f"  a one-sigma year is ±{chf(true_vol * 1e6)}.",
        "",
        "Non-PSD: hand-set stress correlations,",
        "  pairwise windows, patched model blocks.",
        "Singular: redundant funds, n ≥ T.",
        "Misreading: “all |ρ| ≤ 1, so Σ is fine.”",
    ], spacing=0.083)
    save(fig, name="02_why_sigma_must_be_positive_semi_definite.png")


# ================================================================ notebook 03
def sheet_03_gmv():
    Sigma, mu = SIGMA, MU
    w_gmv = gmv_weights(Sigma)
    lam = gmv_variance(Sigma)
    assert [f"{v:+.2%}" for v in w_gmv] == ["-1.87%", "+9.36%", "+92.51%"]
    assert f"{lam:.6f}" == "0.002298" and f"{np.sqrt(lam):.2%}" == "4.79%" and f"{w_gmv @ mu:.2%}" == "2.38%"
    cov_gmv = Sigma @ w_gmv
    cov_eq = Sigma @ np.full(3, 1 / 3)
    assert np.allclose(cov_gmv, lam) and np.round(cov_eq, 6).tolist() == [0.016053, 0.016887, 0.0011]

    # three-asset volatility over the budget plane (the notebook's grid)
    g = np.linspace(-0.3, 1.0, 1301)
    W1, W2 = np.meshgrid(g, g)
    W = np.stack([W1, W2, 1 - W1 - W2], axis=-1)
    vol_grid = np.sqrt(np.einsum("...i,ij,...j->...", W, Sigma, W))

    # two-asset Lagrange picture: Swiss equities and Swiss bonds, rho = 0.1
    s_a, s_b, r_ab = 0.16, 0.05, 0.1
    Sigma_2 = np.array([[s_a**2, r_ab * s_a * s_b], [r_ab * s_a * s_b, s_b**2]])
    w_star = gmv_weights(Sigma_2)
    var_star = w_star @ Sigma_2 @ w_star
    assert f"{w_star[0]:.1%}" == "6.4%"

    # the notebook's rng(42) sequence: ten one-factor stocks, then 1,000 estimation trials
    rng = np.random.default_rng(42)
    n = 10
    betas = rng.uniform(0.5, 1.5, size=n)
    idio_vols = rng.uniform(0.08, 0.30, size=n)
    Sigma_10 = 0.16**2 * np.outer(betas, betas) + np.diag(idio_vols**2)
    w_unc = gmv_weights(Sigma_10)
    budget = {"type": "eq", "fun": lambda x: x.sum() - 1}
    res_lo = minimize(lambda x: x @ Sigma_10 @ x, x0=np.full(n, 1 / n), constraints=[budget],
                      bounds=[(0.0, 1.0)] * n, method="SLSQP", options={"ftol": 1e-14, "maxiter": 500})
    w_lo = np.where(res_lo.x < 1e-6, 0.0, res_lo.x)
    assert np.round(w_unc, 3).tolist() == [0.052, 0.095, -0.005, 0.041, 0.446, -0.144, 0.039, 0.127, 0.196, 0.154]
    assert np.round(w_lo, 3).tolist() == [0.025, 0.09, 0.0, 0.032, 0.444, 0.0, 0.022, 0.047, 0.194, 0.146]
    vol_unc, vol_lo = np.sqrt(w_unc @ Sigma_10 @ w_unc), np.sqrt(w_lo @ Sigma_10 @ w_lo)
    stock_vols = np.sqrt(np.diag(Sigma_10))
    assert f"{vol_unc:.2%}" == "15.87%" and f"{vol_lo:.2%}" == "16.02%" and f"{stock_vols.min():.2%}" == "20.14%"

    promised, actual = [], []
    for _ in range(1_000):
        r = rng.multivariate_normal(np.zeros(n), Sigma_10 / 12, size=60)
        Sigma_hat = np.cov(r, rowvar=False) * 12
        w_hat = gmv_weights(Sigma_hat)
        promised.append(np.sqrt(w_hat @ Sigma_hat @ w_hat))
        actual.append(np.sqrt(w_hat @ Sigma_10 @ w_hat))
    promised, actual = np.array(promised), np.array(actual)
    assert f"{promised.mean():.2%}" == "14.57%" and f"{actual.mean():.2%}" == "17.26%"

    fig = new_figure("Minimum variance: every asset has the same covariance with the GMV",
                     "min ½wᵀΣw s.t. 1ᵀw = 1  →  Σw = λ1,   w_gmv = Σ⁻¹1 / 1ᵀΣ⁻¹1,   "
                     "σ²_gmv = λ = 1 / 1ᵀΣ⁻¹1.   No expected returns needed.")
    gs = grid(fig, top=0.82, wspace=0.45, hspace=0.55)

    ax = fig.add_subplot(gs[0, 0])
    g1, g2 = np.meshgrid(np.linspace(-0.4, 1.2, 400), np.linspace(-0.2, 1.6, 400))
    V = Sigma_2[0, 0] * g1**2 + 2 * Sigma_2[0, 1] * g1 * g2 + Sigma_2[1, 1] * g2**2
    cs = ax.contour(g1, g2, V, levels=var_star * np.array([2.0, 4.0, 8.0]), colors=MUTED, linewidths=1)
    ax.clabel(cs, fmt=lambda v: f"σ = {np.sqrt(v):.1%}", fontsize=8.5)
    cs_star = ax.contour(g1, g2, V, levels=[var_star], colors=ORANGE, linewidths=2.2)
    ax.clabel(cs_star, fmt=lambda v: f"σ = {np.sqrt(v):.2%}", fontsize=9)
    line = np.linspace(-0.4, 1.2, 2)
    ax.plot(line, 1 - line, color=INK, linewidth=1.8, label="budget w₁ + w₂ = 1")
    ax.plot(*w_star, "o", color=ORANGE, markersize=8, zorder=5,
            label=f"GMV ({w_star[0]:.1%}, {w_star[1]:.1%})")
    grad_f = Sigma_2 @ w_star
    ax.annotate("", xy=w_star + 0.3 * grad_f / np.linalg.norm(grad_f), xytext=w_star,
                arrowprops=dict(arrowstyle="-|>", color=ORANGE, lw=2.2, mutation_scale=14))
    ax.text(w_star[0] + 0.27, w_star[1] + 0.27, "∇f = Σw ∥ ∇g = (1, 1)", fontsize=10, color=ORANGE)
    ax.set_xlim(-0.4, 1.2)
    ax.set_ylim(-0.2, 1.6)
    ax.set_aspect("equal")
    ax.set_xlabel("w₁ Swiss equities (σ = 16%)")
    ax.set_ylabel("w₂ Swiss bonds (σ = 5%)")
    ax.grid(True)
    ax.legend(loc="upper right", fontsize=9)
    ax.set_title("Lagrange: the lowest ellipse touches the line")

    ax = fig.add_subplot(gs[0, 1])
    cf = ax.contourf(W1, W2, vol_grid, levels=np.linspace(0.045, vol_grid.max(), 26),
                     cmap=LinearSegmentedColormap.from_list("rev", ["#0d366b", "#3987e5", "#cde2fb", "#f3f7fc"]))
    cbar = fig.colorbar(cf, ax=ax, fraction=0.046, pad=0.04, format=FuncFormatter(lambda v, _: f"{v:.0%}"))
    cbar.set_label("annual volatility")
    cbar.outline.set_visible(False)
    ax.plot([0, 1, 0, 0], [0, 0, 1, 0], color=INK, linewidth=1.4, label="long-only")
    ax.plot(w_gmv[0], w_gmv[1], "o", color=ORANGE, markersize=9, markeredgecolor="white", zorder=5,
            label=f"GMV, σ = {np.sqrt(lam):.2%}")
    ax.annotate("(−1.9%, 9.4%, 92.5%):\nshorts Swiss equities", (w_gmv[0], w_gmv[1]), textcoords="offset points",
                xytext=(14, 28), fontsize=9.5, color=INK,
                bbox=dict(boxstyle="round,pad=0.3", facecolor=SURFACE, edgecolor="none", alpha=0.9),
                arrowprops=dict(arrowstyle="-", color=SURFACE))
    ax.set_xlabel("w₁ Swiss equities")
    ax.set_ylabel("w₂ global equities  (w₃ bonds = 1 − w₁ − w₂)")
    ax.legend(loc="upper right", fontsize=9, frameon=True, facecolor=SURFACE, edgecolor="none")
    ax.set_title("Three asset classes: the bowl's lowest point")

    ax = fig.add_subplot(gs[0, 2])
    pos = np.arange(3)
    width = 0.38
    ax.bar(pos - width / 2, cov_eq * 1e3, width=width - 0.04, color=BLUE_LIGHT, label="vs equal weights", zorder=2)
    ax.bar(pos + width / 2, cov_gmv * 1e3, width=width - 0.04, color=ORANGE, label="vs GMV", zorder=2)
    for p, v in zip(pos, cov_eq * 1e3):
        ax.text(p - width / 2, v + 0.3, f"{v:.2f}", ha="center", fontsize=9.5)
    for p, v in zip(pos, cov_gmv * 1e3):
        ax.text(p + width / 2, v + 0.3, f"{v:.2f}", ha="center", fontsize=9.5, weight="bold", color=ORANGE)
    ax.set_xticks(pos, SHORT)
    ax.set_ylim(0, 19.5)
    ax.set_ylabel("Cov(Rᵢ, portfolio)  ×10⁻³")
    ax.grid(axis="y", zorder=0)
    ax.legend(loc="upper right", fontsize=9.5)
    ax.set_title(f"Σw_gmv = λ1: all equal λ = {lam:.6f}")

    ax = fig.add_subplot(gs[1, 0])
    pos = np.arange(n)
    ax.bar(pos - 0.2, w_unc, width=0.38, color=BLUE, label=f"unconstrained: σ = {vol_unc:.2%}", zorder=2)
    ax.bar(pos + 0.2, w_lo, width=0.38, color=AQUA, label=f"long-only: σ = {vol_lo:.2%}", zorder=2)
    ax.axhline(0, color=INK2, linewidth=1)
    for k in np.where(w_unc < 0)[0]:
        ax.text(k - 0.2, w_unc[k] - 0.015, f"β {betas[k]:.2f}", ha="center", va="top", fontsize=9, color=BLUE)
    ax.set_xticks(pos, [str(k + 1) for k in pos])
    ax.set_ylim(-0.22, 0.62)
    ax.set_xlabel(f"stock (lowest single-stock vol {stock_vols.min():.2%})")
    ax.set_ylabel("weight")
    pct_axis(ax)
    ax.grid(axis="y", zorder=0)
    ax.legend(loc="upper right", fontsize=9.5)
    ax.set_title("Ten stocks: shorts the high-beta names")

    ax = fig.add_subplot(gs[1, 1])
    bins = np.linspace(0.10, 0.24, 50)
    ax.hist(promised, bins=bins, color=BLUE, alpha=0.75, label=f"in-sample: mean {promised.mean():.2%}")
    ax.hist(actual, bins=bins, color=ORANGE, alpha=0.65, label=f"true Σ: mean {actual.mean():.2%}")
    ax.axvline(np.sqrt(gmv_variance(Sigma_10)), color=INK, linestyle="--", linewidth=1.4,
               label=f"true GMV {np.sqrt(gmv_variance(Sigma_10)):.2%}")
    ax.set_xlabel("annual volatility")
    ax.set_ylim(0, 255)
    ax.set_ylabel("trials (of 1,000)")
    pct_axis(ax, axis="x")
    ax.grid(axis="y")
    ax.legend(loc="upper left", fontsize=9, frameon=True, facecolor=SURFACE, edgecolor="none", framealpha=1)
    ax.set_title("Σ estimated from 60 months: risk understated")

    panel(fig.add_subplot(gs[1, 2]), "The GMV for a CHF portfolio", [
        "CHF 1,000,000 in the three-asset GMV:",
        f"  Swiss equities  −{chf(-w_gmv[0] * 1e6)} (a short)",
        f"  global equities  {chf(w_gmv[1] * 1e6)}",
        f"  Swiss bonds      {chf(w_gmv[2] * 1e6)}",
        f"σ = {np.sqrt(lam):.2%} p.a., below bonds alone (5%):",
        "  the short hedges global equity risk.",
        "λ = shadow price: d(½σ²)/dc = 0.002298.",
        "",
        "Misreading: “GMV = the lowest-vol asset.”",
        "Misreading: “minimum variance = safe.”",
        "  Estimation error and fat tails are not in Σ.",
    ], spacing=0.077)
    save(fig, name="03_global_minimum_variance_portfolio.png")


# ================================================================ notebook 04
def sheet_04_frontier_tangency():
    Sigma, mu, rf = SIGMA, MU, RF
    ones = np.ones(3)
    X = np.linalg.solve(Sigma, np.column_stack([ones, mu]))
    s1, smu = X[:, 0], X[:, 1]
    A, B, C = ones @ s1, ones @ smu, mu @ smu
    D = A * C - B**2
    assert (f"{A:.2f}", f"{B:.4f}", f"{C:.4f}", f"{D:.3f}") == ("435.20", "10.3742", "0.3334", "37.483")

    def frontier_vol(m):
        return np.sqrt((A * m**2 - 2 * B * m + C) / D)

    assert f"{frontier_vol(0.05):.4%}" == "10.1216%"
    w_tan = tangency_weights(mu, Sigma, rf)
    mu_tan, vol_tan = w_tan @ mu, np.sqrt(w_tan @ Sigma @ w_tan)
    sr_tan = (mu_tan - rf) / vol_tan
    assert [f"{v:+.2%}" for v in w_tan] == ["+8.52%", "+21.02%", "+70.46%"]
    assert (f"{mu_tan:.2%}", f"{vol_tan:.2%}", f"{sr_tan:.3f}") == ("3.43%", "5.98%", "0.490")
    single_sr = (mu - rf) / VOLS
    assert np.round(single_sr, 3).tolist() == [0.375, 0.382, 0.3]
    a = (0.05 - rf) / (mu_tan - rf)
    assert f"{a:.3f}" == "1.534" and f"{a * vol_tan:.2%}" == "9.17%"

    rows = [("base", w_tan)]
    for i, name in enumerate(SHORT):
        for shift in [-0.005, 0.005]:
            mu_shift = mu.copy()
            mu_shift[i] += shift
            rows.append((f"μ {name} {shift * 100:+.1f} pp".replace("-", "−"), tangency_weights(mu_shift, Sigma, rf)))
    sens = np.array([r[1] for r in rows])

    # the notebook's rng(42) sequence: 600 simulated months, then 3,000 random portfolios
    rng = np.random.default_rng(42)
    r = rng.multivariate_normal(mu / 12, Sigma / 12, size=600)
    r_tan = r @ w_tan
    sr_monthly = (r_tan.mean() - rf / 12) / r_tan.std(ddof=1)
    assert f"{sr_monthly:.3f}" == "0.147" and f"{sr_monthly * np.sqrt(12):.3f}" == "0.509"
    m_grid = np.linspace(0.0, 0.09, 400)
    vol_grid = frontier_vol(m_grid)
    efficient = m_grid >= B / A
    m_long = np.linspace(mu.min(), mu.max(), 40)
    vol_long = []
    for m in m_long:
        cons_m = [{"type": "eq", "fun": lambda x: x.sum() - 1},
                  {"type": "eq", "fun": lambda x, m=m: x @ mu - m}]
        r_m = minimize(lambda x: x @ Sigma @ x, x0=np.full(3, 1 / 3), constraints=cons_m,
                       bounds=[(0, 1)] * 3, method="SLSQP", options={"ftol": 1e-14})
        vol_long.append(np.sqrt(r_m.fun))
    vol_long = np.array(vol_long)
    random_w = rng.dirichlet(np.ones(3), size=3_000)
    random_mu = random_w @ mu
    random_vol = np.sqrt(np.einsum("ij,jk,ik->i", random_w, Sigma, random_w))

    fig = new_figure("Add cash and one risky portfolio wins: the tangency, max Sharpe",
                     "Frontier σ²(m) = (Am² − 2Bm + C)/D, a hyperbola.   w_tan ∝ Σ⁻¹(μ − r_f1),   "
                     "SR²_tan = (μ − r_f1)ᵀΣ⁻¹(μ − r_f1).   CML: μₚ = r_f + SR_tan σₚ.")
    gs = grid(fig, top=0.82, wspace=0.32, hspace=0.55)

    ax = fig.add_subplot(gs[0, :2])
    ax.scatter(random_vol, random_mu, s=4, color=GRID, label="3,000 random long-only portfolios", zorder=1)
    ax.plot(vol_grid[efficient], m_grid[efficient], color=BLUE, linewidth=2.4,
            label="efficient frontier (shorts allowed)", zorder=3)
    ax.plot(vol_grid[~efficient], m_grid[~efficient], color=BLUE, linewidth=1.4, linestyle="--", zorder=3)
    ax.plot(vol_long, m_long, color=INK2, linewidth=1.6, linestyle=":", label="long-only frontier", zorder=2)
    sigma_line = np.linspace(0, 0.18, 100)
    ax.plot(sigma_line, rf + sr_tan * sigma_line, color=AQUA, linewidth=2.2,
            label=f"capital market line, slope SR = {sr_tan:.3f}", zorder=3)
    ax.scatter(VOLS, mu, color=INK, s=30, zorder=4)
    for name, x, y in zip(ASSETS, VOLS, mu):
        ax.annotate(f"{name} (SR {(y - rf) / x:.2f})", (x, y), textcoords="offset points", xytext=(7, -4),
                    fontsize=9.5)
    ax.plot(np.sqrt(1 / A), B / A, "o", color=PURPLE, markersize=8, zorder=5, label="GMV (2.38%, 4.79%)")
    ax.plot(vol_tan, mu_tan, "*", color=ORANGE, markersize=18, zorder=5,
            label=f"tangency ({mu_tan:.2%}, {vol_tan:.2%})")
    ax.plot(0, rf, "o", color=AQUA, markersize=7, zorder=5)
    ax.annotate("r_f = 0.5% (CHF)", (0, rf), textcoords="offset points", xytext=(8, -12), fontsize=9.5)
    ax.plot([a * vol_tan, frontier_vol(0.05)], [0.05, 0.05], color=ORANGE, linewidth=1.6, zorder=4)
    ax.plot([a * vol_tan, frontier_vol(0.05)], [0.05, 0.05], "o", color=ORANGE, markersize=5, zorder=4)
    ax.annotate(f"5% target: CML {a * vol_tan:.2%} (1.534× tangency, borrow 53%)\n"
                f"vs risky frontier {frontier_vol(0.05):.2%}", (frontier_vol(0.05), 0.05),
                textcoords="data", xytext=(0.112, 0.022), fontsize=9.5, color=ORANGE,
                arrowprops=dict(arrowstyle="-", color=ORANGE))
    ax.set_xlim(0, 0.2)
    ax.set_xticks(np.arange(0, 0.201, 0.02))
    ax.set_ylim(0, 0.09)
    ax.set_xlabel("annual volatility")
    ax.set_ylabel("annual expected return")
    pct_axis(ax, "x")
    pct_axis(ax, "y")
    ax.grid(True)
    ax.legend(loc="upper left", fontsize=9.5, frameon=True, facecolor=SURFACE, edgecolor="none")
    ax.set_title("Frontier, tangency portfolio and capital market line (CHF universe, annual)")

    panel(fig.add_subplot(gs[0, 2]), "The numbers (annual, decimals)", [
        f"A = 1ᵀΣ⁻¹1 = {A:.2f},  B = 1ᵀΣ⁻¹μ = {B:.4f},",
        f"C = μᵀΣ⁻¹μ = {C:.4f},  D = AC − B² = {D:.3f}",
        f"GMV: μ = B/A = {B / A:.2%},  σ = 1/√A = {np.sqrt(1 / A):.2%}",
        "",
        "Tangency (Swiss eq., global eq., bonds):",
        f"  ({w_tan[0]:.1%}, {w_tan[1]:.1%}, {w_tan[2]:.1%})",
        f"  μ = {mu_tan:.2%},  σ = {vol_tan:.2%},  SR = {sr_tan:.3f}",
        f"  best single asset: SR = {single_sr.max():.3f}",
        "",
        "Every investor holds this mix; risk aversion only",
        "sets the cash share: w = Σ⁻¹(μ − r_f1)/γ.",
    ], spacing=0.083)

    ax = fig.add_subplot(gs[1, 0])
    m_eff = m_grid[efficient]
    sr_along = (m_eff - rf) / frontier_vol(m_eff)
    ax.plot(m_eff, sr_along, color=BLUE, linewidth=2.2)
    ax.axvline(mu_tan, color=ORANGE, linestyle="--", linewidth=1.3)
    ax.axhline(sr_tan, color=INK2, linestyle=":", linewidth=1.2)
    ax.plot(mu_tan, sr_tan, "*", color=ORANGE, markersize=15, zorder=4)
    ax.annotate(f"max SR {sr_tan:.3f} at μ = {mu_tan:.2%}", (mu_tan, sr_tan), textcoords="offset points",
                xytext=(10, -22), fontsize=10, color=ORANGE, weight="bold")
    ax.set_xlabel("target expected return m (efficient branch)")
    ax.set_ylabel("Sharpe ratio (annual)")
    pct_axis(ax, "x")
    ax.grid(True)
    ax.set_title("Sharpe ratio along the frontier")

    ax = fig.add_subplot(gs[1, 1].subgridspec(1, 2, width_ratios=[0.33, 1], wspace=0)[1])
    labels = [[f"{v:.1%}" for v in row] for row in sens]
    heat(ax, sens, [r[0] for r in rows], SHORT, "", "", "", labels=labels, vmax=1.0,
         highlight_rows=[0], fontsize=10)
    ax.set_title("Tangency weights, one μ moved ±0.5 pp", pad=28)
    ax.tick_params(axis="y", labelsize=9.5)

    panel(fig.add_subplot(gs[1, 2]), "Finance reading and pitfalls", [
        "SR = (μₚ − r_f)/σₚ, in the returns' periodicity.",
        f"Monthly {sr_monthly:.3f} × √12 = {sr_monthly * np.sqrt(12):.3f} annual",
        f"  (50 simulated years; true {sr_tan:.3f}).",
        "  √12 assumes independent months.",
        "",
        "Fragile: ±0.5 pp on the bond μ moves the",
        f"  bond weight from {w_tan[2]:.1%} to {sens[5, 2]:.1%} or {sens[6, 2]:.1%}.",
        "Misreading: “tangency = the optimal portfolio.”",
        "  Only given μ, Σ and r_f, which are estimates.",
        "Smoothed or option-like returns inflate SR.",
    ], spacing=0.083)
    save(fig, name="04_efficient_frontier_tangency_sharpe.png")


# ================================================================ notebook 05
def sheet_05_capm():
    rf = RF
    rng = np.random.default_rng(42)
    n = 30
    beta_f = rng.uniform(0.4, 1.6, size=n)
    idio_vols = rng.uniform(0.10, 0.35, size=n)
    Sigma = 0.16**2 * np.outer(beta_f, beta_f) + np.diag(idio_vols**2)
    caps = rng.lognormal(mean=0.0, sigma=1.0, size=n)
    w_m = caps / caps.sum()
    var_m = w_m @ Sigma @ w_m
    premium = 0.05
    delta = premium / var_m
    Pi = delta * Sigma @ w_m
    mu = rf + Pi
    betas = Sigma @ w_m / var_m
    assert f"{np.sqrt(var_m):.2%}" == "17.44%" and f"{delta:.2f}" == "1.64"
    assert np.allclose(tangency_weights(mu, Sigma, rf), w_m) and np.allclose(Pi, betas * premium)
    total_var = np.diag(Sigma)
    systematic_var = betas**2 * var_m
    sharpe_i = (mu - rf) / np.sqrt(total_var)
    market_sr = premium / np.sqrt(var_m)
    assert f"{market_sr:.3f}" == "0.287" and f"{sharpe_i.max():.3f}" == "0.244"
    assert f"{np.sqrt(total_var[28]):.3f}" == "0.164" and f"{systematic_var[28] / total_var[28]:.3f}" == "0.312"

    # Examples 2-4
    sys_var2 = 1.2**2 * 0.16**2
    assert f"{np.sqrt(sys_var2):.1%}" == "19.2%" and f"{np.sqrt(0.09 - sys_var2):.1%}" == "23.1%"
    assert f"{1 - sys_var2 / 0.09:.0%}" == "59%"
    w_m3 = np.array([0.25, 0.45, 0.30])
    var_m3 = w_m3 @ SIGMA @ w_m3
    Pi_3 = 0.04 / var_m3 * SIGMA @ w_m3
    beta_3 = SIGMA @ w_m3 / var_m3
    assert np.round(Pi_3, 4).tolist() == [0.0518, 0.0581, 0.003] and f"{np.sqrt(var_m3):.2%}" == "11.27%"

    # simulated test: one decade, then 500 decades
    ppy, n_months = 12, 120
    r = rng.multivariate_normal(mu / ppy, Sigma / ppy, size=n_months)
    excess = r - rf / ppy
    excess_m = r @ w_m - rf / ppy
    beta_hat = np.array([np.cov(excess[:, i], excess_m)[0, 1] for i in range(n)]) / np.var(excess_m, ddof=1)
    avg_excess = excess.mean(axis=0) * ppy
    slope, intercept = np.polyfit(beta_hat, avg_excess, deg=1)
    r2 = np.corrcoef(beta_hat, avg_excess)[0, 1] ** 2
    assert (f"{intercept:+.2%}", f"{slope:.2%}", f"{r2:.2f}") == ("-0.99%", "6.30%", "0.10")
    slopes = np.empty(500)
    for k in range(500):
        r_k = rng.multivariate_normal(mu / ppy, Sigma / ppy, size=n_months)
        ex_k = r_k - rf / ppy
        ex_m_k = r_k @ w_m - rf / ppy
        b_k = np.array([np.cov(ex_k[:, i], ex_m_k)[0, 1] for i in range(n)]) / np.var(ex_m_k, ddof=1)
        slopes[k] = np.polyfit(b_k, ex_k.mean(axis=0) * ppy, deg=1)[0]
    assert (f"{slopes.mean():.2%}", f"{slopes.std():.2%}", f"{np.mean(slopes < 0):.0%}") == ("3.97%", "6.50%", "28%")
    years_needed = (2 * 0.06 / 0.02) ** 2
    assert f"{years_needed:.0f}" == "36"

    fig = new_figure("CAPM: only beta is priced, so every asset sits on the SML",
                     "μᵢ − r_f = βᵢ (μ_M − r_f),  βᵢ = Cov(Rᵢ, R_M)/σ²_M.    σᵢ² = βᵢ²σ²_M + σ²_ε: "
                     "the systematic part earns the premium, the idiosyncratic part earns nothing.")
    gs = grid(fig, top=0.82, wspace=0.32, hspace=0.55)

    stock_vols = np.sqrt(total_var)
    ax = fig.add_subplot(gs[0, 0])
    sigma_line = np.linspace(0, stock_vols.max() * 1.05, 100)
    ax.plot(sigma_line, rf + market_sr * sigma_line, color=AQUA, linewidth=2.2,
            label=f"CML, slope = market SR {market_sr:.3f}")
    ax.scatter(stock_vols, mu, s=24, color=BLUE, label="30 stocks", zorder=3)
    ax.plot(np.sqrt(var_m), rf + premium, "*", color=ORANGE, markersize=17, zorder=4,
            label=f"market (σ = {np.sqrt(var_m):.2%})")
    ax.set_xlabel("annual volatility σ")
    ax.set_ylabel("expected return (annual)")
    pct_axis(ax, "x")
    pct_axis(ax, "y")
    ax.grid(True)
    ax.legend(loc="upper left", fontsize=9.5)
    ax.set_title("CML: single stocks lie below it")

    ax = fig.add_subplot(gs[0, 1])
    beta_line = np.linspace(0, betas.max() * 1.1, 100)
    ax.plot(beta_line, rf + premium * beta_line, color=BLUE, linewidth=2.2, label="SML, slope = premium 5%")
    ax.scatter(betas, mu, s=24, color=BLUE, zorder=3, label="30 stocks")
    ax.plot(1.0, rf + premium, "*", color=ORANGE, markersize=17, zorder=4, label="market (β = 1)")
    ax.plot(0, rf, "o", color=AQUA, markersize=7, zorder=4)
    ax.annotate("r_f = 0.5% (CHF)", (0, rf), textcoords="offset points", xytext=(8, -4), fontsize=9.5)
    ax.set_xlabel("beta vs the market portfolio")
    ax.set_ylabel("expected return (annual)")
    pct_axis(ax, "y")
    ax.grid(True)
    ax.legend(loc="upper left", fontsize=9.5)
    ax.set_title("SML: every stock is on it (CAPM world)")

    ax = fig.add_subplot(gs[0, 2])
    order = np.argsort(betas)
    pos = np.arange(n)
    ax.bar(pos, systematic_var[order], color=BLUE, width=0.75, label="systematic β²σ²_M (paid)", zorder=2)
    ax.bar(pos, (total_var - systematic_var)[order], bottom=systematic_var[order], color=ORANGE_LIGHT,
           width=0.75, label="idiosyncratic σ²_ε (not paid)", zorder=2)
    ax.set_xticks([0, n - 1], [f"β = {betas[order[0]]:.2f}", f"β = {betas[order[-1]]:.2f}"])
    ax.set_ylim(0, 0.2)
    ax.set_xlabel("30 stocks, sorted by beta")
    ax.set_ylabel("variance (annual)")
    ax.grid(axis="y", zorder=0)
    ax.legend(loc="upper left", fontsize=9.5)
    ax.set_title("Variance split: only the blue part earns")

    ax = fig.add_subplot(gs[1, 0])
    ax.scatter(beta_hat, avg_excess, s=24, color=BLUE, zorder=3, label="stocks, 10 simulated years")
    bl = np.linspace(0, beta_hat.max() * 1.05, 50)
    ax.plot(bl, premium * bl, color=INK, linestyle="--", linewidth=1.5, label="true SML: 0% + 5%·β")
    ax.plot(bl, intercept + slope * bl, color=ORANGE, linewidth=2.2,
            label=f"fitted: {intercept:+.2%} + {slope:.2%}·β,  R² = {r2:.2f}".replace("-", "−"))
    ax.axhline(0, color=INK2, linewidth=0.8)
    ax.set_ylim(-0.16, 0.27)
    ax.set_xlabel("estimated beta")
    ax.set_ylabel("average excess return (annual)")
    pct_axis(ax, "y")
    ax.grid(True)
    ax.legend(loc="upper left", fontsize=9)
    ax.set_title("Testing a true CAPM with one decade")

    ax = fig.add_subplot(gs[1, 1])
    neg = slopes < 0
    bins = np.linspace(-0.18, 0.24, 43)
    assert slopes.min() > bins[0] and slopes.max() < bins[-1]
    ax.hist(slopes[~neg], bins=bins, color=BLUE, alpha=0.85, label="slope ≥ 0")
    ax.hist(slopes[neg], bins=bins, color=ORANGE, alpha=0.85, label=f"slope < 0: {np.mean(neg):.0%} of decades")
    ax.axvline(premium, color=INK, linestyle="--", linewidth=1.4, label="true slope 5%")
    ax.axvline(slopes.mean(), color=AQUA, linewidth=2, label=f"mean {slopes.mean():.2%} (beta noise)")
    ax.set_ylim(0, 54)
    ax.set_xlabel("estimated SML slope (annual market premium)")
    ax.set_ylabel("decades (of 500)")
    pct_axis(ax, "x")
    ax.grid(axis="y")
    ax.legend(loc="upper left", fontsize=9)
    ax.set_title(f"500 simulated decades: std {slopes.std():.2%}")

    panel(fig.add_subplot(gs[1, 2]), "Finance reading (annual, CHF)", [
        "r_f = 0.5%, premium 5%. Cost of equity at",
        "  β = 1.2: 6.5%, whatever its σ (here 30%,",
        "  59% of its variance unpaid).",
        "Fund with β = 1.1 expected at 8%: α = 2.0%.",
        "  Proving it (σ_ε = 6%, t = 2) takes 36 years.",
        "",
        "Implied returns Π = δΣw_M, market 25/45/30:",
        f"  ({Pi_3[0]:.2%}, {Pi_3[1]:.2%}, {Pi_3[2]:.2%}); bond β = {beta_3[2]:.2f}.",
        "Misreading: “riskier stocks earn more.”",
        "  Only beta is paid, not volatility.",
    ], spacing=0.083)
    save(fig, name="05_capm_and_security_market_line.png")


if __name__ == "__main__":
    sheet_01_portfolio_variance()
    sheet_02_psd()
    sheet_03_gmv()
    sheet_04_frontier_tangency()
    sheet_05_capm()
