#!/usr/bin/env python3
"""Concept sheets for modules 09 (time series and volatility) and 10 (stochastic processes and pricing).

One page per notebook that summarizes its central idea, the math result and its finance reading.
Every number is computed here from the same parameters and random seeds the notebook uses (same
order of random draws), and is checked against the notebook's printed outputs with asserts.
Images are written to modules/<module>/img/<notebook stem>.png.

Run from anywhere:  python scripts/make_modules_09_10_concept_images.py
"""
from functools import partial

import numpy as np
from matplotlib.patches import FancyBboxPatch
from matplotlib.ticker import FuncFormatter
from scipy import stats
from scipy.optimize import brentq, minimize
from scipy.signal import lfilter
from scipy.special import gammaln

from viz_style import (REPO, SURFACE, INK, INK2, MUTED, BLUE, BLUE_LIGHT, ORANGE, AQUA, GRID,
                       new_figure, grid, panel)
from viz_style import save as _save

MOD09 = REPO / "modules" / "09_time_series_and_volatility"
MOD10 = REPO / "modules" / "10_stochastic_processes_and_pricing"
save09 = partial(_save, folder=MOD09 / "img")
save10 = partial(_save, folder=MOD10 / "img")

ORANGE_LIGHT = "#f8c9b3"
AQUA_LIGHT = "#a9e3cd"


# ================================================================ helpers
def check(value, fmt, expected):
    """Assert that value, formatted like the notebook printed it, equals the printed text."""
    got = format(value, fmt)
    assert got == expected, f"expected {expected}, got {got}"


def pct_axis(ax, axis="y", decimals=0):
    formatter = FuncFormatter(lambda v, _: f"{v:.{decimals}%}")
    (ax.yaxis if axis == "y" else ax.xaxis).set_major_formatter(formatter)


def legend(ax, **kw):
    params = dict(fontsize=9, framealpha=0.92, frameon=True, facecolor=SURFACE, edgecolor="none")
    params.update(kw)
    ax.legend(**params)


# ================================================================ 09/01
def acf(x, max_lag):
    x = np.asarray(x) - np.mean(x)
    denom = x @ x
    return np.array([x[k:] @ x[:-k] / denom for k in range(1, max_lag + 1)])


def ljung_box(x, m):
    n = len(x)
    r = acf(x, m)
    Q = n * (n + 2) * np.sum(r**2 / (n - np.arange(1, m + 1)))
    return Q, stats.chi2.sf(Q, m)


def variance_ratio(x, q):
    x = np.asarray(x) - np.mean(x)
    n = len(x)
    var1 = x @ x / (n - 1)
    sums = np.convolve(x, np.ones(q), mode="valid")
    varq = sums @ sums / (len(sums) - 1)
    vr = varq / (q * var1)
    se = np.sqrt(2 * (2 * q - 1) * (q - 1) / (3 * q * n))
    return vr, (vr - 1) / se


def ar1_series(phi_, n_, rng_):
    e = rng_.standard_normal(n_)
    x = np.empty(n_)
    x[0] = e[0] / np.sqrt(1 - phi_**2)
    for t in range(1, n_):
        x[t] = phi_ * x[t - 1] + e[t]
    return x


def sheet_0901_random_walk():
    rng = np.random.default_rng(42)
    trading_days = 252
    n = 10 * trading_days
    sig_d = 0.16 / np.sqrt(trading_days)
    r_iid = sig_d * rng.standard_normal(n)
    phi = 0.1
    r_ar = np.empty(n)
    r_ar[0] = sig_d * rng.standard_normal()
    for t in range(1, n):
        r_ar[t] = phi * r_ar[t - 1] + sig_d * np.sqrt(1 - phi**2) * rng.standard_normal()
    omega, alpha_g, beta_g = sig_d**2 * (1 - 0.09 - 0.90), 0.09, 0.90
    h = np.empty(n)
    r_garch = np.empty(n)
    h[0] = sig_d**2
    for t in range(n):
        if t > 0:
            h[t] = omega + alpha_g * r_garch[t - 1] ** 2 + beta_g * h[t - 1]
        r_garch[t] = np.sqrt(h[t]) * rng.standard_normal()
    band = 1.96 / np.sqrt(n)
    check(band, ".3f", "0.039")
    series = {"i.i.d.": r_iid, "AR(1)": r_ar, "GARCH": r_garch}
    printed = {"i.i.d.": ("0.0464", "0.0300", "-0.0067", "0.7889"),
               "AR(1)": ("0.1033", "0.0001", "-0.0263", "0.4278"),
               "GARCH": ("-0.0256", "0.6132", "0.1821", "0.0000")}
    lb = {}
    for name, x in series.items():
        rho1, p = acf(x, 5)[0], ljung_box(x, 10)[1]
        rho1_sq, p_sq = acf(x**2, 5)[0], ljung_box(x**2, 10)[1]
        for value, expected in zip((rho1, p, rho1_sq, p_sq), printed[name]):
            check(value, ".4f", expected)
        lb[name] = (p, p_sq)

    rej = {"i.i.d. normal": np.mean([ljung_box(rng.standard_normal(500), 10)[1] < 0.05 for _ in range(1_000)]),
           "i.i.d. t(3)": np.mean([ljung_box(rng.standard_t(3, 500), 10)[1] < 0.05 for _ in range(1_000)])}
    for ph in [0.05, 0.1, 0.2]:
        rej[ph] = np.mean([ljung_box(ar1_series(ph, 500, rng), 10)[1] < 0.05 for _ in range(1_000)])
    for key, expected in zip(rej, ["6.4%", "5.3%", "8.6%", "25.0%", "89.2%"]):
        check(rej[key], ".1%", expected)

    qs = [2, 5, 10, 21, 63]
    vr = {name: np.array([variance_ratio(x, q)[0] for q in qs]) for name, x in series.items()}
    assert [f"{v:.3f}" for v in vr["AR(1)"]] == ["1.103", "1.144", "1.172", "1.209", "1.287"]
    assert [f"{v:.3f}" for v in vr["GARCH"]] == ["0.975", "0.925", "0.917", "0.968", "1.022"]
    assert [f"{v:.3f}" for v in vr["i.i.d."]] == ["1.046", "1.079", "1.070", "1.045", "1.008"]
    check(variance_ratio(r_ar, 2)[1], ".3f", "5.193")
    vr_theory = lambda q, ph: 1 + 2 * sum((1 - k / q) * ph**k for k in range(1, q))
    check(vr_theory(21, phi), ".3f", "1.210")

    n_m, theta = 360, 0.6
    r_true = 0.05 / 12 + 0.12 / np.sqrt(12) * rng.standard_normal(n_m)
    r_obs = np.empty(n_m)
    r_obs[0] = r_true[0]
    for t in range(1, n_m):
        r_obs[t] = (1 - theta) * r_true[t] + theta * r_obs[t - 1]
    theta_hat = acf(r_obs, 1)[0]
    r_unsm = (r_obs[1:] - theta_hat * r_obs[:-1]) / (1 - theta_hat)
    ann = {}
    for name, x in [("true", r_true), ("observed", r_obs), ("unsmoothed", r_unsm)]:
        m_, s_ = x.mean() * 12, x.std(ddof=1) * np.sqrt(12)
        ann[name] = (m_, s_, m_ / s_, acf(x, 1)[0])
    assert [f"{v:.2%}" for v in ann["true"][:2]] == ["6.08%", "12.35%"]
    assert [f"{v:.2%}" for v in ann["observed"][:2]] == ["6.16%", "6.41%"]
    assert [f"{v:.2%}" for v in ann["unsmoothed"][:2]] == ["6.06%", "13.63%"]
    assert [f"{ann[k][2]:.2f}" for k in ann] == ["0.49", "0.96", "0.44"]
    assert [f"{ann[k][3]:.2f}" for k in ann] == ["0.08", "0.64", "0.04"]
    check(theta_hat, ".3f", "0.637")

    r2_lev, r2_ret, sig_lev = [], [], []
    for _ in range(1_000):
        a_ = rng.standard_normal(120)
        b_ = rng.standard_normal(120)
        la, lb_ = np.cumsum(a_), np.cumsum(b_)
        res_l = stats.linregress(la, lb_)
        r2_lev.append(res_l.rvalue**2)
        sig_lev.append(res_l.pvalue < 0.05)
        r2_ret.append(stats.linregress(a_, b_).rvalue ** 2)
    check(np.median(r2_lev), ".2f", "0.18")
    check(np.mean(sig_lev), ".0%", "80%")
    check(np.median(r2_ret), ".3f", "0.004")

    years = np.arange(1, n + 1) / trading_days
    walks = [np.cumsum(sig_d * rng.standard_normal(n)) for _ in range(20)]

    fig = new_figure("Random walk or not: test the autocorrelations before scaling risk by √T",
                     "Random walk: Var(h-period return) = hσ².   Sample ρ̂ₖ ≈ N(0, 1/n) under i.i.d.;   "
                     "VR(q) = 1 + 2 Σ (1 − k/q) ρₖ,  and σ√q is off by √VR(q).")
    gs = grid(fig, top=0.84, wspace=0.3)

    ax = fig.add_subplot(gs[0, 0])
    for w in walks:
        ax.plot(years, w, color=BLUE_LIGHT, linewidth=0.7, alpha=0.8)
    ax.plot(years, 1.96 * 0.16 * np.sqrt(years), color=ORANGE, linewidth=2, label="±1.96 · 16% · √t")
    ax.plot(years, -1.96 * 0.16 * np.sqrt(years), color=ORANGE, linewidth=2)
    ax.plot([], [], color=BLUE_LIGHT, label="20 simulated log prices")
    ax.axhline(0, color=INK2, linewidth=0.8)
    pct_axis(ax)
    ax.set_xlabel("years")
    ax.set_ylabel("cumulative log return")
    ax.grid(True)
    legend(ax, loc="upper left")
    ax.set_title("Random walk: the spread grows like √t")

    ax = fig.add_subplot(gs[0, 1])
    lags = np.arange(1, 11)
    width = 0.27
    for k, (lab, x, color) in enumerate([
            (f"AR(1) φ = 0.1 returns (LB p = {lb['AR(1)'][0]:.4f})", r_ar, BLUE),
            (f"GARCH returns (LB p = {lb['GARCH'][0]:.2f})", r_garch, AQUA),
            (f"GARCH squared returns (LB p = {lb['GARCH'][1]:.4f})", r_garch**2, ORANGE)]):
        ax.bar(lags + (k - 1) * width, acf(x, 10), width=width * 0.92, color=color, label=lab, zorder=2)
    ax.axhspan(-band, band, color=GRID, alpha=0.7, zorder=1, label=f"95% band ±1.96/√n = ±{band:.3f}")
    ax.axhline(0, color=INK2, linewidth=0.8)
    ax.set_xticks(lags)
    ax.set_xlabel("lag k (days)")
    ax.set_ylabel("sample autocorrelation ρ̂ₖ")
    ax.set_ylim(-0.06, 0.42)
    ax.grid(axis="y", zorder=0)
    legend(ax, loc="upper right", fontsize=8.5)
    ax.set_title("10 years of daily returns: who is dependent?")

    ax = fig.add_subplot(gs[0, 2])
    q_grid = np.arange(2, 64)
    ax.plot(q_grid, [vr_theory(q, 0.1) for q in q_grid], color=BLUE, linestyle="--", linewidth=1.5,
            label="AR(1) φ = 0.1 theory")
    for name, color, marker in [("AR(1)", BLUE, "o"), ("i.i.d.", MUTED, "s"), ("GARCH", AQUA, "^")]:
        ax.plot(qs, vr[name], marker=marker, color=color, linewidth=1.2, markersize=6, label=f"{name} sample")
    ax.axhline(1, color=INK2, linewidth=1, label="random walk: VR = 1")
    ax.set_xscale("log")
    ax.set_xticks(qs, [str(q) for q in qs])
    ax.set_xlabel("horizon q (days)")
    ax.set_ylabel("VR(q)")
    ax.set_ylim(0.85, 1.45)
    ax.grid(True)
    legend(ax, loc="upper left", fontsize=8.5)
    ax.set_title(f"Variance ratio: AR(1) gives {vr['AR(1)'][3]:.2f} at 21 days")

    ax = fig.add_subplot(gs[1, 0])
    months = np.arange(1, 49)
    ax.plot(months, r_true[:48], "o-", color=BLUE, markersize=3, linewidth=1.1,
            label=f"true: vol {ann['true'][1]:.1%}, Sharpe {ann['true'][2]:.2f}")
    ax.plot(months, r_obs[:48], "o-", color=ORANGE, markersize=3, linewidth=1.6,
            label=f"reported: vol {ann['observed'][1]:.1%}, Sharpe {ann['observed'][2]:.2f}")
    ax.axhline(0, color=INK2, linewidth=0.8)
    pct_axis(ax)
    ax.set_xlabel("month")
    ax.set_ylabel("monthly return")
    ax.set_ylim(-0.11, 0.15)
    ax.grid(True)
    legend(ax, loc="upper right", fontsize=8.5)
    ax.set_title("Appraisal smoothing θ = 0.6 hides half the risk")

    ax = fig.add_subplot(gs[1, 1])
    bins = np.linspace(0, 1, 41)
    ax.hist(r2_ret, bins=bins, color=BLUE, alpha=0.85, label=f"returns: median R² {np.median(r2_ret):.3f}",
            zorder=2)
    ax.hist(r2_lev, bins=bins, color=ORANGE, alpha=0.6,
            label=f"levels: median R² {np.median(r2_lev):.2f},\n'significant' in {np.mean(sig_lev):.0%}",
            zorder=3)
    ax.set_yscale("log")
    ax.set_xlabel("R² of the regression")
    ax.set_ylabel("count of 1,000 pairs (log)")
    ax.grid(axis="y", zorder=0)
    legend(ax, loc="upper right", fontsize=9)
    ax.set_title("Independent walks: levels 'fit', returns don't")

    panel(fig.add_subplot(gs[1, 2]), "Reading it for a CHF portfolio", [
        "√T scaling needs ρ = 0. Daily AR(1) φ = 0.1:",
        f"21-day vol is understated by √{vr_theory(21, 0.1):.2f} − 1 = {np.sqrt(vr_theory(21, 0.1)) - 1:.0%}.",
        "",
        "CHF 10m in property, true vol 12.4%:",
        f"reported 1σ year CHF {1e7 * ann['observed'][1] / 1e6:.2f}m, true CHF {1e7 * ann['true'][1] / 1e6:.2f}m.",
        f"Unsmoothed (θ̂ = {theta_hat:.2f}): vol {ann['unsmoothed'][1]:.1%}, Sharpe {ann['unsmoothed'][2]:.2f}.",
        "",
        "Ljung–Box power, n = 500 days: φ = 0.05 →",
        f"{rej[0.05]:.0%}, φ = 0.1 → {rej[0.1]:.0%}, φ = 0.2 → {rej[0.2]:.0%}.",
        "Misreading: 'no autocorrelation, so",
        "independent'. GARCH: ρ̂₁ of r² is 0.18.",
    ], fontsize=12, spacing=0.078)
    save09(fig, name="01_random_walk_and_autocorrelation.png")


# ================================================================ 09/02
def rolling_vol(r, M):
    out = np.full(len(r), np.nan)
    c = np.concatenate([[0.0], np.cumsum(r**2)])
    for t in range(M, len(r)):
        out[t] = np.sqrt((c[t] - c[t - M]) / M)
    return out


def ewma_vol(r, lam, init=None):
    s2 = np.empty(len(r))
    s2[0] = np.mean(r[:20] ** 2) if init is None else init
    for t in range(1, len(r)):
        s2[t] = lam * s2[t - 1] + (1 - lam) * r[t - 1] ** 2
    return np.sqrt(s2)


def sheet_0902_ewma():
    rng = np.random.default_rng(42)
    trading_days = 252
    n = 20 * trading_days
    alpha_g, beta_g, nu = 0.08, 0.90, 5
    var_long = (0.16 / np.sqrt(trading_days)) ** 2
    omega = var_long * (1 - alpha_g - beta_g)
    z = rng.standard_t(nu, n) / np.sqrt(nu / (nu - 2))
    h = np.empty(n)
    r = np.empty(n)
    h[0] = var_long
    for t in range(n):
        if t > 0:
            h[t] = omega + alpha_g * r[t - 1] ** 2 + beta_g * h[t - 1]
        r[t] = np.sqrt(h[t]) * z[t]
    sigma_true = np.sqrt(h)
    check(r.std() * np.sqrt(trading_days), ".2%", "15.41%")
    check(sigma_true.min() * np.sqrt(252), ".1%", "8.4%")
    check(sigma_true.max() * np.sqrt(252), ".1%", "46.4%")
    check(stats.kurtosis(r, fisher=False), ".2f", "9.02")

    est = {f"rolling {M}d": rolling_vol(r, M) for M in [21, 63, 252]}
    est.update({f"EWMA {lam}": ewma_vol(r, lam) for lam in [0.94, 0.97]})
    start = 252
    rmse = {k: np.sqrt(np.mean((v[start:] - sigma_true[start:]) ** 2)) * np.sqrt(252) for k, v in est.items()}
    assert [f"{v:.2%}" for v in rmse.values()] == ["2.26%", "3.67%", "5.09%", "1.51%", "2.47%"]

    lams = np.round(np.arange(0.80, 0.996, 0.005), 3)
    mse, qlike = [], []
    for lam in lams:
        s2 = ewma_vol(r, lam)[start:] ** 2
        mse.append(np.mean((r[start:] ** 2 - s2) ** 2))
        qlike.append(np.mean(np.log(s2) + r[start:] ** 2 / s2))
    lam_mse, lam_ql = lams[np.argmin(mse)], lams[np.argmin(qlike)]
    assert (lam_mse, lam_ql) == (0.935, 0.94)

    s_ewma = ewma_vol(r, 0.94)
    V = 1_000_000
    z99 = stats.norm.ppf(0.99)
    var_const = z99 * rolling_vol(r, 252) * V
    var_ewma = z99 * s_ewma * V
    loss = -r * V

    def backtest(var_series):
        ok = ~np.isnan(var_series)
        ok[:start] = False
        exc = loss[ok] > var_series[ok]
        p_after = exc[1:][exc[:-1]].mean()
        return exc.mean(), p_after, exc.reshape(-1, 252).sum(axis=1)

    bt_const, bt_ewma = backtest(var_const), backtest(var_ewma)
    assert [f"{v:.4f}" for v in bt_const[:2]] == ["0.0223", "0.0467"]
    assert [f"{v:.4f}" for v in bt_ewma[:2]] == ["0.0192", "0.0109"]
    assert (bt_const[2].max(), bt_const[2].min(), bt_ewma[2].max(), bt_ewma[2].min()) == (13, 0, 9, 2)

    target = 0.10 / np.sqrt(252)
    expo = np.minimum(target / s_ewma, 2.0)
    r_vt = expo * r
    yr_raw = r[start:].reshape(-1, 252).std(axis=1) * np.sqrt(252)
    yr_vt = r_vt[start:].reshape(-1, 252).std(axis=1) * np.sqrt(252)
    assert [f"{v:.1%}" for v in (yr_raw.min(), yr_raw.max(), yr_vt.min(), yr_vt.max())] == \
        ["9.7%", "27.6%", "9.8%", "11.5%"]
    var_ewma_range = var_ewma[start:].min(), var_ewma[start:].max()

    fig = new_figure("Volatility clusters: weight recent returns more and the risk estimate keeps up",
                     "EWMA:  σ̂²ₜ = λ σ̂²ₜ₋₁ + (1 − λ) r²ₜ₋₁  =  (1 − λ) Σ λᵏ⁻¹ r²ₜ₋ₖ.   "
                     "Half-life ln 0.5 / ln λ = 11.2 days at λ = 0.94 (RiskMetrics).")
    gs = grid(fig, top=0.84, wspace=0.3)

    ax = fig.add_subplot(gs[0, 0])
    yrs = np.arange(n) / 252
    ax.plot(yrs, r, color=MUTED, linewidth=0.35, label="daily return")
    ax.plot(yrs, 2.33 * sigma_true, color=ORANGE, linewidth=0.9, label="±2.33 × true conditional vol")
    ax.plot(yrs, -2.33 * sigma_true, color=ORANGE, linewidth=0.9)
    pct_axis(ax)
    ax.set_xlabel("years")
    ax.set_ylabel("daily return")
    ax.set_ylim(-0.095, 0.095)
    ax.grid(True)
    legend(ax, loc="lower left", fontsize=8.5, ncol=2)
    ax.set_title("20 simulated years: calm and turbulent spells")

    ax = fig.add_subplot(gs[0, 1])
    peak = int(np.argmax(sigma_true))
    win = slice(peak - 250, peak + 250)
    d = np.arange(n)[win] - peak
    ax.plot(d, sigma_true[win] * np.sqrt(252), color=INK, linewidth=1.8, label="true")
    ax.plot(d, est["rolling 252d"][win] * np.sqrt(252), color=MUTED, linewidth=1.5,
            label=f"rolling 252 days (RMSE {rmse['rolling 252d'] * 100:.1f} pts)")
    ax.plot(d, est["rolling 63d"][win] * np.sqrt(252), color=BLUE, linewidth=1.3,
            label=f"rolling 63 days (RMSE {rmse['rolling 63d'] * 100:.1f} pts)")
    ax.plot(d, est["EWMA 0.94"][win] * np.sqrt(252), color=ORANGE, linewidth=1.3,
            label=f"EWMA 0.94 (RMSE {rmse['EWMA 0.94'] * 100:.1f} pts)")
    pct_axis(ax)
    ax.set_xlabel("days from the volatility peak")
    ax.set_ylabel("annualized volatility")
    ax.set_ylim(0, 0.62)
    ax.grid(True)
    legend(ax, loc="upper left", fontsize=8.5)
    ax.set_title("Around the peak: EWMA tracks, windows lag")

    ax = fig.add_subplot(gs[0, 2])
    k = np.arange(1, 121)
    for lam, color in [(0.94, ORANGE), (0.97, AQUA)]:
        ax.plot(k, (1 - lam) * lam ** (k - 1), color=color, linewidth=2,
                label=f"EWMA {lam}: half-life {np.log(0.5) / np.log(lam):.1f} days")
    ax.plot(k, np.where(k <= 63, 1 / 63, 0), color=BLUE, linewidth=2, label="rolling 63 days: cliff at 63")
    pct_axis(ax, decimals=1)
    ax.set_xlabel("lag k (days)")
    ax.set_ylabel("weight on r²ₜ₋ₖ")
    ax.grid(True)
    legend(ax, loc="upper right", fontsize=9)
    ax.set_title("Weights: geometric decay vs a cliff (ghost)")

    ax = fig.add_subplot(gs[1, 0])
    yrs_lab = np.arange(len(yr_raw)) + 2
    ax.bar(yrs_lab - 0.2, yr_raw, width=0.4, color=BLUE_LIGHT, label="unscaled", zorder=2)
    ax.bar(yrs_lab + 0.2, yr_vt, width=0.4, color=BLUE, label="scaled to 10% with EWMA", zorder=2)
    ax.axhline(0.10, color=ORANGE, linewidth=1.5, label="target 10%")
    pct_axis(ax)
    ax.set_xticks(yrs_lab[::3])
    ax.set_xlabel("year")
    ax.set_ylabel("realized annual volatility")
    ax.set_ylim(0, 0.36)
    ax.grid(axis="y", zorder=0)
    legend(ax, loc="upper left", fontsize=8.5, ncol=3, handlelength=1.2, columnspacing=0.8)
    ax.set_title(f"Vol targeting: {yr_raw.min():.1%}–{yr_raw.max():.1%} becomes {yr_vt.min():.1%}–{yr_vt.max():.1%}")

    ax = fig.add_subplot(gs[1, 1])
    ax.bar(yrs_lab - 0.2, bt_const[2], width=0.4, color=MUTED, zorder=2,
           label=f"252-day constant vol: {bt_const[0]:.1%} of days")
    ax.bar(yrs_lab + 0.2, bt_ewma[2], width=0.4, color=ORANGE, zorder=2,
           label=f"EWMA 0.94: {bt_ewma[0]:.1%} of days")
    ax.axhline(2.52, color=INK, linestyle="--", linewidth=1, label="expected 1% = 2.5 a year")
    ax.set_xticks(yrs_lab[::3])
    ax.set_xlabel("year")
    ax.set_ylabel("days with loss > VaR")
    ax.set_ylim(0, 16)
    ax.grid(axis="y", zorder=0)
    legend(ax, loc="upper left", fontsize=8.5)
    ax.set_title("99% VaR breaches per year (CHF 1m position)")

    panel(fig.add_subplot(gs[1, 2]), "What the numbers mean", [
        "99% one-day VaR of CHF 1,000,000 (normal z):",
        f"EWMA VaR moved from CHF {var_ewma_range[0]:,.0f}",
        f"to CHF {var_ewma_range[1]:,.0f} with no trade.",
        "Breach right after a breach:",
        f"  constant {bt_const[1]:.1%},  EWMA {bt_ewma[1]:.1%}  (ideal 1%).",
        "Both breach > 1%: the normal z is too small",
        "for t₅ shocks; EWMA fixes timing, not tails.",
        "",
        f"λ by QLIKE {lam_ql}, by MSE {lam_mse}.",
        "Misreading: 'VaR doubled, so we hold more",
        "risk'. Positions are unchanged; the vol",
        "estimate moved (half-life 11 days).",
    ], fontsize=12, spacing=0.072)
    save09(fig, name="02_volatility_clustering_ewma_volatility.png")


# ================================================================ 09/03
def simulate_garch(omega, alpha, beta, n_, rng_, nu=None):
    z_ = rng_.standard_normal(n_) if nu is None else rng_.standard_t(nu, n_) / np.sqrt(nu / (nu - 2))
    s2 = np.empty(n_)
    r_ = np.empty(n_)
    s2[0] = omega / (1 - alpha - beta)
    for t in range(n_):
        if t > 0:
            s2[t] = omega + alpha * r_[t - 1] ** 2 + beta * s2[t - 1]
        r_[t] = np.sqrt(s2[t]) * z_[t]
    return r_, s2


def garch_variance(params, r_):
    omega, alpha, beta = params
    x = np.empty_like(r_)
    x[0] = r_.var()
    x[1:] = omega + alpha * r_[:-1] ** 2
    return lfilter([1.0], [1.0, -beta], x)


def loglik_normal(params, r_):
    s2 = garch_variance(params, r_)
    return -0.5 * np.sum(np.log(2 * np.pi) + np.log(s2) + r_**2 / s2)


def loglik_t(params, nu, r_):
    s2 = garch_variance(params, r_)
    return np.sum(gammaln((nu + 1) / 2) - gammaln(nu / 2) - 0.5 * np.log(np.pi * (nu - 2) * s2)
                  - (nu + 1) / 2 * np.log1p(r_**2 / ((nu - 2) * s2)))


def to_params(u):
    e = np.exp([u[1], u[2], 0.0])
    return np.array([np.exp(u[0]), e[0] / e.sum(), e[1] / e.sum()])


def from_params(p):
    omega, alpha, beta = p
    rest = 1 - alpha - beta
    return np.array([np.log(omega), np.log(alpha / rest), np.log(beta / rest)])


def fit_garch(r_, dist="normal"):
    start = from_params([r_.var() * 0.05, 0.05, 0.90])
    if dist == "normal":
        res = minimize(lambda u: -loglik_normal(to_params(u), r_), start, method="BFGS")
        return to_params(res.x), -res.fun
    res = minimize(lambda u: -loglik_t(to_params(u[:3]), 2 + np.exp(u[3]), r_), np.r_[start, np.log(4.0)],
                   method="BFGS")
    return np.r_[to_params(res.x[:3]), 2 + np.exp(res.x[3])], -res.fun


def numerical_hessian(f, x):
    x = np.asarray(x, dtype=float)
    k = x.size
    eps = 1e-4 * np.maximum(np.abs(x), 1e-6)
    H = np.empty((k, k))
    for i in range(k):
        for j in range(i, k):
            ei, ej = np.zeros(k), np.zeros(k)
            ei[i], ej[j] = eps[i], eps[j]
            H[i, j] = H[j, i] = (f(x + ei + ej) - f(x + ei - ej) - f(x - ei + ej) + f(x - ei - ej)) / (4 * eps[i] * eps[j])
    return H


def ewma_variance(r_, lam):
    x = np.empty_like(r_)
    x[0] = r_.var()
    x[1:] = (1 - lam) * r_[:-1] ** 2
    return lfilter([1.0], [1.0, -lam], x)


def sheet_0903_garch():
    rng = np.random.default_rng(42)
    omega0, alpha0, beta0, nu0 = 2e-6, 0.08, 0.90, 6
    n = 20 * 252
    r, s2_true = simulate_garch(omega0, alpha0, beta0, n, rng, nu0)
    check(r.std() * np.sqrt(252), ".2%", "15.48%")
    check(stats.kurtosis(r, fisher=False), ".2f", "8.04")

    p_norm, ll_norm = fit_garch(r, "normal")
    p_t, ll_t = fit_garch(r, "t")
    assert [f"{v:.6f}" for v in p_norm[1:]] == ["0.080539", "0.900051"]
    assert [f"{v:.6f}" for v in p_t[1:]] == ["0.075232", "0.905578", "5.415412"]
    check(ll_norm, ".6f", "16708.986294")
    check(ll_t, ".6f", "16875.786267")
    lr_vol = lambda p: np.sqrt(p[0] / (1 - p[1] - p[2]) * 252)
    assert [f"{lr_vol(p):.6f}" for p in (p_norm, p_t)] == ["0.158380", "0.159096"]

    H = numerical_hessian(lambda p: loglik_t(p[:3], p[3], r), p_t)
    cov_t = np.linalg.inv(-H)
    se_t = np.sqrt(np.diag(cov_t))
    corr_ab = cov_t[1, 2] / (se_t[1] * se_t[2])
    se_sum = np.sqrt(cov_t[1, 1] + cov_t[2, 2] + 2 * cov_t[1, 2])
    assert [f"{v:.6f}" for v in se_t[1:]] == ["0.009066", "0.010951", "0.414984"]
    check(corr_ab, ".2f", "-0.86")
    check(se_sum, ".4f", "0.0056")

    s2_fit = garch_variance(p_t[:3], r)
    z_hat = r / np.sqrt(s2_fit)
    check(stats.kurtosis(z_hat, fisher=False), "5.2f", " 5.59")

    ll_ewma = np.sum(gammaln((p_t[3] + 1) / 2) - gammaln(p_t[3] / 2)
                     - 0.5 * np.log(np.pi * (p_t[3] - 2) * ewma_variance(r, 0.94))
                     - (p_t[3] + 1) / 2 * np.log1p(r**2 / ((p_t[3] - 2) * ewma_variance(r, 0.94))))
    check(ll_t - ll_ewma, ".1f", "39.2")
    rmse = lambda s2: np.sqrt(np.mean((np.sqrt(s2) - np.sqrt(s2_true)) ** 2)) * np.sqrt(252)
    check(rmse(s2_fit), ".2%", "0.13%")
    check(rmse(ewma_variance(r, 0.94)), ".2%", "1.42%")

    H_max = 252
    t_hi, t_lo = int(np.argmax(s2_fit)), int(np.argmin(s2_fit[252:])) + 252
    ts, s2_next = {}, {}
    v_bar = p_t[0] / (1 - p_t[1] - p_t[2])
    hh = np.arange(1, H_max + 1)
    for lab, t0 in [("turbulent", t_hi), ("calm", t_lo)]:
        s2_next[lab] = p_t[0] + p_t[1] * r[t0] ** 2 + p_t[2] * s2_fit[t0]
        daily = v_bar + (p_t[1] + p_t[2]) ** (hh - 1) * (s2_next[lab] - v_bar)
        ts[lab] = np.sqrt(np.cumsum(daily) / hh * 252)
    assert [f"{v:.1%}" for v in (np.sqrt(s2_next["turbulent"] * 252), ts["turbulent"][20], ts["turbulent"][-1])] == \
        ["45.5%", "42.0%", "25.0%"]
    assert [f"{v:.1%}" for v in (np.sqrt(s2_next["calm"] * 252), ts["calm"][20], ts["calm"][-1])] == \
        ["8.6%", "10.2%", "14.7%"]

    nu_hat = p_t[3]
    q_t = stats.t.ppf(0.01, nu_hat) * np.sqrt((nu_hat - 2) / nu_hat)
    q_n = stats.norm.ppf(0.01)
    exc_garch = r[252:] < q_t * np.sqrt(s2_fit[252:])
    exc_ewma = r[252:] < q_n * np.sqrt(ewma_variance(r, 0.94)[252:])
    check(exc_garch.mean(), ".2%", "1.15%")
    check(exc_ewma.mean(), ".2%", "1.80%")
    var_turb = -q_t * np.sqrt(s2_next["turbulent"]) * 1_000_000
    var_calm = -q_t * np.sqrt(s2_next["calm"]) * 1_000_000

    lam_grid = np.linspace(0.85, 0.995, 59)
    ll_e = [-0.5 * np.sum(np.log(2 * np.pi) + np.log(ewma_variance(r, l)) + r**2 / ewma_variance(r, l))
            for l in lam_grid]
    LR = 2 * (ll_norm - max(ll_e))
    check(LR, ".1f", "120.5")

    a_grid = np.linspace(0.02, 0.16, 50)
    b_grid = np.linspace(0.80, 0.97, 50)
    LL = np.full((b_grid.size, a_grid.size), np.nan)
    var_s = r.var()
    for i, b in enumerate(b_grid):
        for j, a in enumerate(a_grid):
            if a + b < 0.999:
                LL[i, j] = loglik_normal([var_s * (1 - a - b), a, b], r)
    persistence = p_t[1] + p_t[2]
    half_life = np.log(0.5) / np.log(persistence)

    fig = new_figure("GARCH(1,1): volatility reverts to a long-run level, and the data pick the parameters",
                     "σ²ₜ = ω + α r²ₜ₋₁ + β σ²ₜ₋₁,   σ̄² = ω / (1 − α − β),   "
                     "Eₜ[σ²ₜ₊ₕ] = σ̄² + (α + β)ʰ⁻¹ (σ²ₜ₊₁ − σ̄²);   fit by maximizing Σ log-density.")
    gs = grid(fig, top=0.84, wspace=0.3)

    ax = fig.add_subplot(gs[0, 0])
    levels = [-200, -100, -50, -20, -10, -5, -2]
    cs = ax.contour(a_grid, b_grid, LL - np.nanmax(LL), levels=levels,
                    colors=[BLUE_LIGHT, BLUE_LIGHT, "#86b6ef", "#86b6ef", BLUE, BLUE, "#1c5cab"], linewidths=1.2)
    ax.clabel(cs, levels=[-200, -100, -50, -20], fontsize=8, fmt="%d")
    ax.plot(a_grid, 1 - a_grid, color=MUTED, linestyle=":", linewidth=1.5, label="α + β = 1 (EWMA)")
    ax.plot(alpha0, beta0, marker="*", color=INK, markersize=15, linestyle="none", label="true (0.08, 0.90)")
    ax.plot(p_norm[1], p_norm[2], "o", color=ORANGE, markersize=8, label="Gaussian QMLE")
    ax.set_xlim(a_grid[0], a_grid[-1])
    ax.set_ylim(b_grid[0], b_grid[-1])
    ax.set_xlabel("α (reaction to yesterday's shock)")
    ax.set_ylabel("β (memory of yesterday's variance)")
    legend(ax, loc="lower left", fontsize=8.5)
    ax.set_title("Log-likelihood minus its max: a long ridge")

    ax = fig.add_subplot(gs[0, 1])
    yrs = np.arange(n) / 252
    ax.plot(yrs, np.sqrt(s2_true * 252), color=INK, linewidth=1.1, label="true")
    ax.plot(yrs, np.sqrt(s2_fit * 252), color=ORANGE, linewidth=0.8, alpha=0.85,
            label=f"fitted GARCH-t (RMSE {rmse(s2_fit) * 100:.2f} pts)")
    ax.axhline(lr_vol(p_t), color=BLUE, linestyle="--", linewidth=1.2, label=f"long-run {lr_vol(p_t):.1%}")
    pct_axis(ax)
    ax.set_xlabel("years")
    ax.set_ylabel("annualized conditional vol")
    ax.grid(True)
    legend(ax, loc="upper left", fontsize=8.5)
    ax.set_title("Conditional volatility: true vs fitted")

    panel(fig.add_subplot(gs[0, 2]), "Maximum likelihood finds the truth", [
        "`               true  Gauss  Student-t`",
        f"`alpha         0.080  {p_norm[1]:.3f}   {p_t[1]:.3f}`",
        f"`beta          0.900  {p_norm[2]:.3f}   {p_t[2]:.3f}`",
        f"`alpha + beta  0.980  {p_norm[1] + p_norm[2]:.3f}   {persistence:.3f}`",
        f"`nu            6        -     {p_t[3]:.1f}`",
        f"`long-run vol  15.9%  {lr_vol(p_norm):.1%}   {lr_vol(p_t):.1%}`",
        f"`log-lik         -  {ll_norm:.0f}   {ll_t:.0f}`",
        "",
        f"t innovations add {ll_t - ll_norm:.0f} log-lik points. Hessian:",
        f"corr(α̂, β̂) = {corr_ab:.2f}, SE(α̂ + β̂) = {se_sum:.4f}:",
        "the sum is precise, the split is not.",
    ], fontsize=12, spacing=0.078)

    ax = fig.add_subplot(gs[1, 0])
    for lab, color in [("turbulent", ORANGE), ("calm", BLUE)]:
        ax.plot(hh, ts[lab], color=color, linewidth=2.2, label=f"GARCH from the {lab} day")
        ax.axhline(ts[lab][0], color=color, linestyle=":", linewidth=1.4)
    ax.plot([], [], color=MUTED, linestyle=":", label="flat EWMA-style forecast")
    ax.axhline(lr_vol(p_t), color=INK, linewidth=1, label=f"long-run {lr_vol(p_t):.1%}")
    for lab, color in [("turbulent", ORANGE), ("calm", BLUE)]:
        for H_ in (21, 252):
            ax.annotate(f"{ts[lab][H_ - 1]:.1%}", (H_, ts[lab][H_ - 1]), textcoords="offset points",
                        xytext=(-4, 7 if lab == "turbulent" else -15), ha="right" if H_ == 252 else "left",
                        fontsize=9.5, color=color)
    pct_axis(ax)
    ax.set_xlabel("horizon H (trading days)")
    ax.set_ylabel("average annualized vol over H days")
    ax.set_ylim(0, 0.62)
    ax.grid(True)
    legend(ax, loc="upper right", fontsize=8.5)
    ax.set_title("Term structure: forecasts revert to σ̄")

    ax = fig.add_subplot(gs[1, 1])
    zs = np.sort(z_hat)
    pp = (np.arange(1, zs.size + 1) - 0.5) / zs.size
    ax.plot(stats.norm.ppf(pp), zs, ".", color=BLUE, markersize=2.5, label="vs normal")
    ax.plot(stats.t.ppf(pp, nu_hat) * np.sqrt((nu_hat - 2) / nu_hat), zs, ".", color=ORANGE, markersize=2.5,
            label=f"vs standardized t({nu_hat:.1f})")
    ax.plot([-6, 6], [-6, 6], color=INK2, linestyle=":")
    ax.set_xlim(-6, 6)
    ax.set_ylim(-6, 6)
    ax.set_aspect("equal")
    ax.set_xlabel("theoretical quantile")
    ax.set_ylabel("standardized residual quantile")
    ax.grid(True)
    legend(ax, loc="upper left", fontsize=9, markerscale=4)
    ax.set_title("Residuals rₜ/σ̂ₜ: fat tails remain, t fits")

    panel(fig.add_subplot(gs[1, 2]), "For a CHF 1,000,000 position", [
        "99% one-day VaR with GARCH-t:",
        f"  CHF {var_turb:,.0f} after the most turbulent day,",
        f"  CHF {var_calm:,.0f} after the calmest day.",
        f"Breaches: GARCH-t {exc_garch.mean():.2%}, EWMA-normal {exc_ewma.mean():.2%}",
        "(target 1%).",
        "",
        f"Shocks halve in ln 0.5 / ln {persistence:.3f} = {half_life:.0f} days;",
        f"1-year average vol from the peak: {ts['turbulent'][-1]:.1%}.",
        f"LR test vs EWMA: {LR:.1f} (χ²₂ 99% quantile 9.2).",
        "Misreading: 'α + β = 0.99 is a random walk'.",
        "Half-life 69 days, but still a long-run level.",
    ], fontsize=12, spacing=0.078)
    save09(fig, name="03_garch_1_1_by_maximum_likelihood.png")


# ================================================================ 10/01
def binomial_price(S, K, T, r, sigma, n, kind="call", american=False):
    dt = T / n
    u_, d_ = np.exp(sigma * np.sqrt(dt)), np.exp(-sigma * np.sqrt(dt))
    R_ = np.exp(r * dt)
    q_ = (R_ - d_) / (u_ - d_)
    k = np.arange(n + 1)
    ST = S * u_**k * d_ ** (n - k)
    V = np.maximum(ST - K, 0) if kind == "call" else np.maximum(K - ST, 0)
    boundary = []
    for step in range(n - 1, -1, -1):
        k = np.arange(step + 1)
        S_nodes = S * u_**k * d_ ** (step - k)
        V = (q_ * V[1:] + (1 - q_) * V[:-1]) / R_
        if american:
            ex = np.maximum(S_nodes - K, 0) if kind == "call" else np.maximum(K - S_nodes, 0)
            early = ex > V
            if kind == "put" and early.any():
                boundary.append((step * dt, S_nodes[early].max()))
            V = np.maximum(V, ex)
    return (V[0], boundary) if american else V[0]


def black_scholes(S, K, T, r, sigma, kind="call"):
    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    if kind == "call":
        return S * stats.norm.cdf(d1) - K * np.exp(-r * T) * stats.norm.cdf(d2)
    return K * np.exp(-r * T) * stats.norm.cdf(-d2) - S * stats.norm.cdf(-d1)


def replicate_path(S, K, T, r, sigma, n, p_real, rng_):
    dt = T / n
    u_, d_ = np.exp(sigma * np.sqrt(dt)), np.exp(-sigma * np.sqrt(dt))
    R_ = np.exp(r * dt)
    q_ = (R_ - d_) / (u_ - d_)
    values = [None] * (n + 1)
    k = np.arange(n + 1)
    values[n] = np.maximum(S * u_**k * d_ ** (n - k) - K, 0)
    for step in range(n - 1, -1, -1):
        values[step] = (q_ * values[step + 1][1:] + (1 - q_) * values[step + 1][:-1]) / R_
    k_up = 0
    port = values[0][0]
    for step in range(n):
        S_now = S * u_**k_up * d_ ** (step - k_up)
        Vu, Vd = values[step + 1][k_up + 1], values[step + 1][k_up]
        delta_ = (Vu - Vd) / (S_now * (u_ - d_))
        bond = port - delta_ * S_now
        up = rng_.random() < p_real
        k_up += up
        S_next = S * u_**k_up * d_ ** (step + 1 - k_up)
        port = delta_ * S_next + bond * R_
    ST = S * u_**k_up * d_ ** (n - k_up)
    return port, max(ST - K, 0), ST


def sheet_1001_binomial():
    rng = np.random.default_rng(42)
    S0, u, d, R, K = 100.0, 1.2, 0.9, 1.05, 100.0
    Cu, Cd = max(u * S0 - K, 0), max(d * S0 - K, 0)
    delta = (Cu - Cd) / ((u - d) * S0)
    B = (u * Cd - d * Cu) / ((u - d) * R)
    q = (R - d) / (u - d)
    C1 = delta * S0 + B
    check(delta, ".4f", "0.6667")
    check(B, ".2f", "-57.14")
    check(C1, ".4f", "9.5238")
    naive = {p: (p * Cu + (1 - p) * Cd) / R for p in (0.3, 0.5, 0.8)}
    assert [f"{v:.4f}" for v in naive.values()] == ["5.7143", "9.5238", "15.2381"]

    S, T, r, sigma = 100.0, 1.0, 0.01, 0.20
    bs_price = black_scholes(S, K, T, r, sigma)
    check(bs_price, ".4f", "8.4333")
    for n_, expected in [(1, "10.4147"), (2, "7.5305"), (10, "8.2377"), (100, "8.4135"), (1000, "8.4313")]:
        check(binomial_price(S, K, T, r, sigma, n_), ".4f", expected)

    # two-period tree of Example 3 and Example 4
    S_nodes = {(2, 2): 144.0, (2, 1): 108.0, (2, 0): 81.0, (1, 1): 120.0, (1, 0): 90.0, (0, 0): 100.0}
    C_nodes = {(2, k): max(S_nodes[(2, k)] - K, 0) for k in range(3)}
    P_nodes = {(2, k): max(K - S_nodes[(2, k)], 0) for k in range(3)}
    PA_nodes = dict(P_nodes)
    for k in range(2):
        C_nodes[(1, k)] = (q * C_nodes[(2, k + 1)] + (1 - q) * C_nodes[(2, k)]) / R
        P_nodes[(1, k)] = (q * P_nodes[(2, k + 1)] + (1 - q) * P_nodes[(2, k)]) / R
        PA_nodes[(1, k)] = max((q * PA_nodes[(2, k + 1)] + (1 - q) * PA_nodes[(2, k)]) / R, K - S_nodes[(1, k)])
    C_nodes[(0, 0)] = (q * C_nodes[(1, 1)] + (1 - q) * C_nodes[(1, 0)]) / R
    P_nodes[(0, 0)] = (q * P_nodes[(1, 1)] + (1 - q) * P_nodes[(1, 0)]) / R
    PA_nodes[(0, 0)] = max((q * PA_nodes[(1, 1)] + (1 - q) * PA_nodes[(1, 0)]) / R, K - S0)
    check(C_nodes[(0, 0)], ".3f", "13.605")
    check(P_nodes[(0, 0)], ".3f", "4.308")
    check(PA_nodes[(0, 0)], ".3f", "4.762")
    check(C_nodes[(0, 0)] - P_nodes[(0, 0)], ".3f", "9.297")
    delta_root = (C_nodes[(1, 1)] - C_nodes[(1, 0)]) / ((u - d) * S0)

    n_am = 500
    put_eu = binomial_price(S, K, T, r, sigma, n_am, "put")
    put_am, boundary = binomial_price(S, K, T, r, sigma, n_am, "put", american=True)
    call_am, _ = binomial_price(S, K, T, r, sigma, n_am, "call", american=True)
    call_eu = binomial_price(S, K, T, r, sigma, n_am, "call")
    assert [f"{v:.4f}" for v in (put_eu, put_am, call_eu, call_am)] == ["7.4343", "7.5106", "8.4294", "8.4294"]
    put_eu_hi = binomial_price(S, K, T, 0.05, sigma, n_am, "put")
    put_am_hi, boundary_hi = binomial_price(S, K, T, 0.05, sigma, n_am, "put", american=True)
    assert [f"{v:.4f}" for v in (put_eu_hi, put_am_hi)] == ["5.5695", "6.0888"]

    paths = [replicate_path(S, K, T, r, sigma, 50, 0.6, rng) for _ in range(3)]
    assert [f"{p[1]:.3f}" for p in paths] == ["5.820", "66.382", "76.065"]
    assert all(f"{p[0]:.3f}" == f"{p[1]:.3f}" for p in paths)

    ns = np.arange(1, 201)
    prices = np.array([binomial_price(S, K, T, r, sigma, n_) for n_ in ns])

    fig = new_figure("An option's price is the cost of replicating it; the real up-probability never enters",
                     r"q = (R − d)/(u − d),   C = [q $C_u$ + (1 − q) $C_d$] / R,   Δ = ($C_u$ − $C_d$) / ((u − d) S);   "
                     "under q the stock earns the risk-free rate.")
    gs = grid(fig, top=0.84, wspace=0.3)

    ax = fig.add_subplot(gs[0, 0])
    for (step, k), s_val in S_nodes.items():
        y = 2 * k - step
        if step < 2:
            for dy, lab in ((1, "q"), (-1, "1 − q")):
                ax.plot([step, step + 1], [y, y + dy], color=MUTED, linewidth=1, zorder=1)
            ax.text(step + 0.5, y + 0.62, "q = 0.5", fontsize=8.5, color=INK2, ha="center", rotation=0)
        is_ex = step > 0 and PA_nodes[(step, k)] > P_nodes[(step, k)] + 1e-9
        am_note = ""
        ax.add_patch(FancyBboxPatch((step - 0.3, y - 0.42), 0.6, 0.84, boxstyle="round,pad=0.02",
                                    facecolor=ORANGE_LIGHT if is_ex else SURFACE,
                                    edgecolor=ORANGE if is_ex else BLUE, linewidth=1.3, zorder=2))
        ax.text(step, y + 0.2, f"S {s_val:.0f}", ha="center", va="center", fontsize=9.5, zorder=3, weight="bold")
        ax.text(step, y - 0.05, f"C {C_nodes[(step, k)]:.2f}", ha="center", va="center", fontsize=9, zorder=3,
                color=BLUE)
        ax.text(step, y - 0.27, f"P {P_nodes[(step, k)]:.2f}" + (f"→{PA_nodes[(step, k)]:.0f}" if is_ex else am_note),
                ha="center", va="center", fontsize=8.5, zorder=3, color=ORANGE if is_ex else INK2)
    ax.text(0, -1.25, f"Δ = {delta_root:.3f} shares\nAmerican put {PA_nodes[(0, 0)]:.3f}", ha="center", fontsize=9,
            color=INK2)
    ax.text(0.98, -2.55, "orange: American put exercised early\n(P 9.05 → 10)", ha="center", fontsize=8.5,
            color=ORANGE)
    ax.set_xlim(-0.45, 2.45)
    ax.set_ylim(-2.9, 2.6)
    ax.set_xticks([0, 1, 2])
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("step  (u = 1.2, d = 0.9, R = 1.05, K = 100 CHF)")
    ax.set_title(f"Two steps: call {C_nodes[(0, 0)]:.3f}, put {P_nodes[(0, 0)]:.3f}")

    ax = fig.add_subplot(gs[0, 1])
    p_grid = np.linspace(0, 1, 101)
    ax.plot(p_grid, (p_grid * Cu + (1 - p_grid) * Cd) / R, color=ORANGE, linewidth=2,
            label="real-p expectation discounted at R (wrong)")
    ax.axhline(C1, color=BLUE, linewidth=2.5, label=f"replication cost = q-price {C1:.2f}")
    for p, v in naive.items():
        ax.plot(p, v, "o", color=ORANGE, markersize=7, zorder=3)
        ax.annotate(f"p = {p}: {v:.2f}", (p, v), textcoords="offset points", xytext=(6, -14), fontsize=9.5)
    ax.axvline(q, color=MUTED, linestyle=":", linewidth=1.2)
    ax.text(q + 0.01, 18.5, "p = q = 0.5", fontsize=9, color=INK2)
    ax.set_xlabel("real probability p of the up-move")
    ax.set_ylabel("call value (CHF)")
    ax.set_ylim(0, 20)
    ax.grid(True)
    legend(ax, loc="upper left", fontsize=8.5)
    ax.set_title("One step (S 100 → 120 or 90): p is irrelevant")

    panel(fig.add_subplot(gs[0, 2]), "Replicate, then price", [
        "Call strike 100 on a CHF 100 stock, one step:",
        f"buy Δ = {delta:.3f} shares (CHF {delta * S0:.2f}),",
        f"borrow CHF {-B:.2f} at R = 1.05:  cost {C1:.2f}.",
        "Pays 0.667·120 − 60 = 20 in the up state,",
        "0.667·90 − 60 = 0 in the down state.",
        "",
        "Call quoted at 11? Sell it, buy the portfolio,",
        f"keep CHF {11 - C1:.2f} with no risk: arbitrage.",
        "",
        "Misreading: 'analysts see 80% up, so the call",
        "is cheap'. The view is already in S; the call",
        "is still worth its hedge cost relative to S.",
    ], fontsize=12, spacing=0.078)

    ax = fig.add_subplot(gs[1, 0])
    ax.plot(ns, prices, color=BLUE, linewidth=0.9, label="CRR tree, n steps")
    ax.axhline(bs_price, color=ORANGE, linestyle="--", linewidth=1.8, label=f"Black–Scholes {bs_price:.4f}")
    ax.set_ylim(7.5, 9.5)
    ax.set_xlabel("number of steps n")
    ax.set_ylabel("call price (CHF)")
    ax.grid(True)
    legend(ax, loc="upper right", fontsize=9)
    ax.set_title("u = e^{σ√Δt}: tree → Black–Scholes".replace("e^{σ√Δt}", "exp(σ√Δt)"))

    ax = fig.add_subplot(gs[1, 1])
    for b, lab, color in [(boundary, "r = 1%", BLUE), (boundary_hi, "r = 5%", ORANGE)]:
        tb, sb = np.array(b).T
        order = np.argsort(tb)
        ax.plot(tb[order][::2], sb[order][::2], color=color, linewidth=2, label=f"exercise boundary, {lab}")
    ax.axhline(K, color=INK, linewidth=0.8, label="strike 100")
    ax.set_xlabel("time (years)")
    ax.set_ylabel("stock price (CHF)")
    ax.set_xlim(0, 1)
    ax.grid(True)
    legend(ax, loc="upper left", bbox_to_anchor=(0, 0.95), fontsize=9)
    ax.set_title("American put: exercise below the boundary")

    panel(fig.add_subplot(gs[1, 2]), "Early exercise and the hedge in CHF", [
        "S = K = 100, σ = 20%, T = 1, 500 steps:",
        f"put: European {put_eu:.4f}, American {put_am:.4f};",
        f"premium {put_am - put_eu:.3f} at r = 1%, {put_am_hi - put_eu_hi:.3f} at r = 5%.",
        f"call: European = American = {call_am:.4f} (no",
        "dividends: never exercised early).",
        "",
        "Delta hedge rebalanced on 50 steps (real p 0.6):",
        rf"$S_T$ {paths[0][2]:.2f} → payoff {paths[0][1]:.3f}, hedge {paths[0][0]:.3f}",
        rf"$S_T$ {paths[1][2]:.2f} → payoff {paths[1][1]:.3f}, hedge {paths[1][0]:.3f}",
        "The price is what the hedge costs.",
    ], fontsize=12, spacing=0.083)
    save10(fig, name="01_binomial_tree_and_risk_neutral_pricing.png")


# ================================================================ 10/02
def scaled_random_walk(n_steps, T, n_paths, rng_):
    dt = T / n_steps
    steps = rng_.choice([-1.0, 1.0], size=(n_paths, n_steps)) * np.sqrt(dt)
    return np.concatenate([np.zeros((n_paths, 1)), np.cumsum(steps, axis=1)], axis=1)


def brownian_paths(n_steps, T, n_paths, rng_):
    dt = T / n_steps
    dW = np.sqrt(dt) * rng_.standard_normal((n_paths, n_steps))
    return np.concatenate([np.zeros((n_paths, 1)), np.cumsum(dW, axis=1)], axis=1)


def sheet_1002_brownian():
    rng = np.random.default_rng(42)
    var_w1 = {}
    for n_steps in [4, 16, 64, 256, 1024]:
        W1 = scaled_random_walk(n_steps, 1.0, 20_000, rng)[:, -1]
        var_w1[n_steps] = (W1.var(), stats.kurtosis(W1, fisher=False))
    assert [f"{v[0]:.4f}" for v in var_w1.values()] == ["0.9912", "1.0088", "0.9970", "1.0107", "0.9899"]
    assert [f"{v[1]:.4f}" for v in var_w1.values()] == ["2.4978", "2.8951", "2.9649", "3.0230", "2.9561"]

    Wp = brownian_paths(1_000, 1.0, 20_000, rng)
    cov_25 = np.cov(Wp[:, 250], Wp[:, 1000])[0, 1]
    corr_25 = np.corrcoef(Wp[:, 250], Wp[:, 1000])[0, 1]
    check(cov_25, ".4f", "0.2517")
    check(corr_25, ".3f", "0.502")
    up = Wp[:, 500] > 0.5
    mart = Wp[up, 1000].mean(), Wp[up, 500].mean()
    assert [f"{v:.4f}" for v in mart] == ["0.9194", "0.9177"]
    slope_sd = [((Wp[:, int(h * 1000)] - Wp[:, 0]) / h).std() for h in (0.1, 0.01, 0.001)]
    assert [f"{v:.2f}" for v in slope_sd] == ["3.17", "10.02", "31.61"]

    fine = brownian_paths(2**16, 1.0, 1, rng)[0]
    n_subs = [2**k for k in range(4, 17, 2)]
    qv, tv = [], []
    for n_sub in n_subs:
        inc = np.diff(fine[:: 2**16 // n_sub])
        qv.append(np.sum(inc**2))
        tv.append(np.sum(np.abs(inc)))
    assert [f"{v:.4f}" for v in qv] == ["1.1165", "0.9295", "0.8726", "0.9489", "1.0104", "1.0027", "1.0099"]
    assert [f"{v:.4f}" for v in (tv[0], tv[-1])] == ["3.4070", "205.3594"]

    Wm = brownian_paths(2_000, 1.0, 20_000, rng)
    running_max = Wm.max(axis=1)
    sims = [np.mean(running_max >= a) for a in (0.5, 1.0, 1.5)]
    assert [f"{v:.4f}" for v in sims] == ["0.6074", "0.3150", "0.1323"]
    sigma, barrier = 0.20, np.log(0.8)
    LP = sigma * Wm
    cont = 2 * stats.norm.cdf(barrier / sigma)
    daily = np.mean((LP[:, ::2_000 // 250][:, 1:]).min(axis=1) <= barrier)
    monthly = np.mean((LP[:, ::2_000 // 12][:, 1:]).min(axis=1) <= barrier)
    fine_hit = np.mean(LP.min(axis=1) <= barrier)
    corr_daily = 2 * stats.norm.cdf((barrier - 0.5826 * sigma * np.sqrt(1 / 250)) / sigma)
    assert [f"{v:.4f}" for v in (cont, fine_hit, daily, corr_daily, monthly)] == \
        ["0.2645", "0.2576", "0.2482", "0.2491", "0.2002"]
    end_below = stats.norm.cdf(barrier / sigma)
    a_grid = np.linspace(0, 3, 61)
    sim_curve = [np.mean(running_max >= a) for a in a_grid]

    walks = {}
    for n_s in [8, 64, 512, 4096]:
        walks[n_s] = scaled_random_walk(n_s, 1.0, 5, rng)
    p_month = 2 * stats.norm.cdf(np.log(0.8) / (0.20 * np.sqrt(1 / 12)))
    check(p_month, ".2e", "1.11e-04")

    fig = new_figure("Brownian motion: random-walk steps of ±√Δt keep the variance at t on every scale",
                     "Wₜ − Wₛ ~ N(0, t − s) independent of the past;   Cov(Wₛ, Wₜ) = min(s, t);   "
                     "Σ (ΔW)² → T;   P(max Wₛ ≥ a) = 2 P(Wₜ ≥ a).")
    gs = grid(fig, top=0.84, wspace=0.3)

    ax = fig.add_subplot(gs[0, 0])
    for n_s, color, lw in [(8, ORANGE, 2.0), (64, AQUA, 1.4), (4096, BLUE, 0.8)]:
        path = walks[n_s][0]
        ax.step(np.linspace(0, 1, n_s + 1), path, where="post", color=color, linewidth=lw,
                label=f"{n_s} steps of ±{np.sqrt(1 / n_s):.3g}")
    tt = np.linspace(0, 1, 100)
    ax.fill_between(tt, -1.96 * np.sqrt(tt), 1.96 * np.sqrt(tt), color=GRID, alpha=0.6, label="±1.96 √t", zorder=0)
    ax.set_xlabel("t (years)")
    ax.set_ylabel("W(t)")
    ax.grid(True)
    legend(ax, loc="lower left", fontsize=9)
    ax.set_title("Finer steps, same spread: Var W₁ = 1 for every n")

    ax = fig.add_subplot(gs[0, 1])
    ax.loglog(n_subs, qv, "o-", color=BLUE, linewidth=2, label="Σ (ΔW)²  → T = 1")
    ax.loglog(n_subs, tv, "s-", color=ORANGE, linewidth=2, label="Σ |ΔW|  → ∞")
    ax.loglog(n_subs, np.sqrt(2 / np.pi) * np.sqrt(n_subs), ":", color=INK2, label="√(2n/π)")
    ax.set_xlabel("number of steps n on [0, 1] (same path)")
    ax.set_ylabel("sum over the path")
    ax.grid(True, which="both")
    legend(ax, loc="upper left", fontsize=9)
    ax.set_title("Quadratic variation is T: (dW)² = dt")

    panel(fig.add_subplot(gs[0, 2]), "Checks on 20,000 simulated paths", [
        "Steps ±√Δt: Var W₁ = 0.99–1.01 for n = 4…1024;",
        f"kurtosis {var_w1[4][1]:.2f} (n = 4) → {var_w1[64][1]:.2f} (n = 64): normal.",
        "",
        f"Cov(W₀.₂₅, W₁) = {cov_25:.4f}   (min(s, t) = 0.25)",
        f"Corr = {corr_25:.3f}   (√(s/t) = 0.5)",
        f"Martingale: E[W₁ | W₀.₅ > 0.5] = {mart[0]:.3f} ≈ {mart[1]:.3f}",
        "",
        "Slope (Wₕ − W₀)/h has SD 1/√h:",
        f"  h = 0.1: {slope_sd[0]:.2f},  0.01: {slope_sd[1]:.2f},  0.001: {slope_sd[2]:.2f}",
        "  → no derivative anywhere.",
    ], fontsize=12, spacing=0.083)

    ax = fig.add_subplot(gs[1, 0])
    ax.plot(a_grid, 2 * stats.norm.sf(a_grid), color=ORANGE, linewidth=2.2, label="reflection 2(1 − Φ(a))")
    ax.plot(a_grid, sim_curve, "o", color=BLUE, markersize=3.5, label="simulated P(max over [0,1] ≥ a)")
    ax.plot(a_grid, stats.norm.sf(a_grid), color=MUTED, linestyle="--", linewidth=1.8, label="P(W₁ ≥ a): ending above")
    ax.set_xlabel("level a")
    ax.set_ylabel("probability")
    ax.grid(True)
    legend(ax, loc="upper right", fontsize=9)
    ax.set_title("Touching a level is twice as likely as ending there")

    ax = fig.add_subplot(gs[1, 1])
    labels = ["end below\n−20%", "touch,\nmonthly", "touch,\ndaily", "touch,\n2,000 steps", "touch,\ncontinuous"]
    vals = [end_below, monthly, daily, fine_hit, cont]
    colors = [MUTED, BLUE_LIGHT, BLUE, BLUE, ORANGE]
    pos = np.arange(len(vals))
    ax.bar(pos, vals, color=colors, width=0.62, zorder=2)
    for p, v in zip(pos, vals):
        lab = f"{v:.1%}" + (f"\ncorrected {corr_daily:.1%}" if p == 2 else "")
        ax.text(p, v + 0.006, lab, ha="center", fontsize=10 if p != 2 else 9.5)
    ax.set_xticks(pos, labels, fontsize=9)
    pct_axis(ax)
    ax.set_ylim(0, 0.32)
    ax.set_ylabel("probability within one year")
    ax.grid(axis="y", zorder=0)
    ax.set_title("Stock at 20% vol: a −20% stop-loss level")

    panel(fig.add_subplot(gs[1, 2]), "Reading it for a CHF position", [
        "Log price 0.2 W; −20% is ln 0.8 = −0.223.",
        f"Ending the year below CHF 80 per 100: {end_below:.1%};",
        f"touching it at some point: {cont:.1%}.",
        "A stop-loss is hit about twice as often",
        "as the year-end loss suggests.",
        f"Checked at daily closes: {daily:.1%}; monthly: {monthly:.1%}.",
        "",
        f"Within one month the model gives {p_month:.1e}",
        "(once in 750 years). Real stocks do it far",
        "more often: fat tails and jumps.",
        "Misreading: 'Brownian means returns are normal'.",
    ], fontsize=12, spacing=0.078)
    save10(fig, name="02_from_random_walk_to_brownian_motion.png")


# ================================================================ 10/03
def gbm_paths(S0, mu, sigma, T, n_steps, n_paths, rng_):
    dt = T / n_steps
    incr = (mu - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * rng_.standard_normal((n_paths, n_steps))
    return S0 * np.exp(np.concatenate([np.zeros((n_paths, 1)), np.cumsum(incr, axis=1)], axis=1))


def euler_paths(S0, mu, sigma, T, n_steps, Z):
    dt = T / n_steps
    S = np.full(Z.shape[0], S0)
    for i in range(n_steps):
        S = S * (1 + mu * dt + sigma * np.sqrt(dt) * Z[:, i])
    return S


def exact_from_Z(S0, mu, sigma, T, n_steps, Z):
    dt = T / n_steps
    return S0 * np.exp((mu - 0.5 * sigma**2) * T + sigma * np.sqrt(dt) * Z.sum(axis=1))


def sheet_1003_gbm():
    rng = np.random.default_rng(42)
    S0, mu, sigma, T = 100.0, 0.07, 0.20, 10.0
    nu = mu - 0.5 * sigma**2
    P = gbm_paths(S0, mu, sigma, T, 120, 50_000, rng)
    ST = P[:, -1]
    theory = [S0 * np.exp(mu * T), S0 * np.exp(nu * T),
              S0 * np.exp(mu * T) * np.sqrt(np.exp(sigma**2 * T) - 1),
              stats.norm.cdf(-nu * T / (sigma * np.sqrt(T))),
              S0 * np.exp(nu * T + stats.norm.ppf(0.05) * sigma * np.sqrt(T)),
              S0 * np.exp(nu * T + stats.norm.ppf(0.95) * sigma * np.sqrt(T))]
    simulated = [ST.mean(), np.median(ST), ST.std(), np.mean(ST < S0), np.quantile(ST, 0.05), np.quantile(ST, 0.95)]
    assert [f"{v:.3f}" for v in theory] == ["201.375", "164.872", "141.225", "0.215", "58.258", "466.597"]
    assert [f"{v:.3f}" for v in simulated] == ["202.389", "165.816", "142.505", "0.212", "58.471", "469.674"]

    r_f = 0.01
    L = np.linspace(0, 4, 401)
    growth = r_f + L * (mu - r_f) - 0.5 * L**2 * sigma**2
    L_star = (mu - r_f) / sigma**2
    check(L_star, ".2f", "1.50")
    check(r_f + L_star * (mu - r_f) - 0.5 * L_star**2 * sigma**2, ".2%", "5.50%")
    L_zero = (-0.06 - np.sqrt(0.06**2 + 4 * 0.5 * 0.2**2 * 0.01)) / (2 * -0.5 * 0.2**2)
    check(L_zero, ".2f", "3.16")

    est = []
    for _ in range(2_000):
        lr = nu / 252 + sigma / np.sqrt(252) * rng.standard_normal(2_520)
        s_hat = lr.std(ddof=1) * np.sqrt(252)
        nu_hat = lr.mean() * 252
        est.append((s_hat, nu_hat, nu_hat + 0.5 * s_hat**2))
    est = np.array(est)
    assert [f"{v:.4f}" for v in est.std(axis=0)] == ["0.0028", "0.0619", "0.0618"]

    euler = {}
    for sig_e, n_steps in [(0.20, 1), (0.20, 12), (0.20, 252), (0.80, 1), (0.80, 12), (0.80, 252)]:
        Z = rng.standard_normal((20_000, n_steps))
        eu = euler_paths(S0, mu, sig_e, 1.0, n_steps, Z)
        euler[(sig_e, n_steps)] = (np.mean(eu < 0), np.median(eu))
    check(euler[(0.80, 1)][0], ".3f", "0.092")
    check(euler[(0.80, 1)][1], ".3f", "107.066")

    pension_mean, pension_median = np.exp(0.07 * 30), np.exp(0.05 * 30)
    p_below_mean = stats.norm.cdf((2.1 - 1.5) / (0.2 * np.sqrt(30)))
    check(p_below_mean, ".1%", "70.8%")

    fig = new_figure("Prices are lognormal: the mean grows at μ, the typical path only at μ − σ²/2",
                     "dS = μS dt + σS dW   ⇒   Sₜ = S₀ exp((μ − σ²/2) t + σWₜ);   E[Sₜ] = S₀e^{μt},  "
                     "median S₀e^{(μ − σ²/2)t}.   μ = 7%, σ = 20%, S₀ = CHF 100.".replace(
                         "e^{μt}", "exp(μt)").replace("e^{(μ − σ²/2)t}", "exp((μ − σ²/2)t)"))
    gs = grid(fig, top=0.84, wspace=0.3)

    ax = fig.add_subplot(gs[0, 0])
    t = np.linspace(0, T, P.shape[1])
    ax.fill_between(t, np.quantile(P, 0.05, axis=0), np.quantile(P, 0.95, axis=0), color=BLUE_LIGHT, alpha=0.45,
                    label="5–95% of 50,000 paths", zorder=0)
    for i in range(25):
        ax.plot(t, P[i], color=MUTED, alpha=0.35, linewidth=0.6, zorder=1)
    ax.plot(t, S0 * np.exp(mu * t), color=ORANGE, linewidth=2.2, label="mean 100·exp(0.07 t)")
    ax.plot(t, S0 * np.exp(nu * t), color=BLUE, linewidth=2.2, label="median 100·exp(0.05 t)")
    ax.set_ylim(0, 600)
    ax.set_xlabel("years")
    ax.set_ylabel("price (CHF)")
    ax.grid(True)
    legend(ax, loc="upper left", fontsize=9)
    ax.set_title("GBM paths: mean and median drift apart")

    ax = fig.add_subplot(gs[0, 1])
    x = np.linspace(1, 700, 700)
    pdf = stats.lognorm.pdf(x, s=sigma * np.sqrt(T), scale=S0 * np.exp(nu * T))
    ax.hist(ST, bins=np.linspace(0, 700, 141), density=True, color=BLUE_LIGHT, label="simulated S₁₀", zorder=1)
    ax.plot(x, pdf, color=INK, linewidth=1.6, label="lognormal density", zorder=2)
    for val, lab, color in [(S0 * np.exp((mu - 1.5 * sigma**2) * T), "mode", AQUA),
                            (S0 * np.exp(nu * T), "median", BLUE), (S0 * np.exp(mu * T), "mean", ORANGE)]:
        ax.axvline(val, color=color, linestyle="--", linewidth=1.8, label=f"{lab} {val:.0f}", zorder=3)
    ax.set_xlabel("S₁₀ (CHF)")
    ax.set_ylabel("density")
    ax.set_xlim(0, 700)
    ax.grid(axis="y")
    legend(ax, loc="upper right", fontsize=9)
    ax.set_title("After 10 years: mode < median < mean")

    panel(fig.add_subplot(gs[0, 2]), "Ten years from CHF 100", [
        "`             theory | simulated`",
        f"`mean        {theory[0]:6.1f} | {simulated[0]:6.1f}`",
        f"`median      {theory[1]:6.1f} | {simulated[1]:6.1f}`",
        f"`P(S < 100)  {theory[3]:6.1%} | {simulated[3]:6.1%}`",
        f"`90% range   {theory[4]:.0f}–{theory[5]:.0f} | {simulated[4]:.0f}–{simulated[5]:.0f}`",
        "",
        "Pension: CHF 1m in equities for 30 years.",
        f"Expected value CHF {pension_mean:.2f}m, median CHF {pension_median:.2f}m;",
        f"{p_below_mean:.1%} of outcomes end below the mean.",
        "Report the median and a range, not the mean.",
    ], fontsize=12, spacing=0.078)

    ax = fig.add_subplot(gs[1, 0])
    tt = np.linspace(0.01, 50, 500)
    for sig, color in [(0.20, BLUE), (0.30, AQUA), (0.40, ORANGE), (0.60, "#c4481a")]:
        nu_s = mu - 0.5 * sig**2
        ax.plot(tt, stats.norm.cdf(-nu_s * np.sqrt(tt) / sig), color=color, linewidth=2,
                label=f"σ = {sig:.0%}:  ν = {nu_s:+.1%}")
    ax.axhline(0.5, color=INK2, linewidth=0.8)
    pct_axis(ax)
    ax.set_xlabel("years")
    ax.set_ylabel("P(price below its start)")
    ax.set_ylim(0, 1.22)
    ax.set_yticks(np.linspace(0, 1, 6))
    ax.grid(True)
    legend(ax, loc="upper left", fontsize=9, ncol=2, columnspacing=1.0)
    ax.set_title("Volatility drag: μ = 7% for every line")

    ax = fig.add_subplot(gs[1, 1])
    ax.plot(L, growth, color=BLUE, linewidth=2.2, label="r + L(μ − r) − L²σ²/2")
    ax.axvline(L_star, color=ORANGE, linestyle="--", linewidth=1.6, label=f"L* = (μ − r)/σ² = {L_star:.2f}: 5.5%")
    ax.axvline(L_zero, color=MUTED, linestyle=":", linewidth=1.6, label=f"growth < 0 beyond L = {L_zero:.2f}")
    ax.axhline(r_f, color=INK2, linewidth=0.8)
    ax.text(0.05, r_f + 0.002, "risk-free 1%", fontsize=9, color=INK2)
    ax.axhline(0, color=INK2, linewidth=0.8)
    pct_axis(ax)
    ax.set_xlabel("leverage L (constantly rebalanced)")
    ax.set_ylabel("median growth rate per year")
    ax.set_ylim(-0.06, 0.075)
    ax.grid(True)
    legend(ax, loc="lower left", fontsize=9)
    ax.set_title("More leverage, more mean, less median growth")

    panel(fig.add_subplot(gs[1, 2]), "What is reliable, what is not", [
        "2,000 histories of 10 years of daily data:",
        f"σ̂ is off by ±{est.std(axis=0)[0] * 100:.2f} points, the drift μ̂ by ±{est.std(axis=0)[2] * 100:.1f}.",
        "Volatility is measurable; the drift is not.",
        "",
        "Simulate with the exact lognormal step.",
        f"Euler, one step, σ = 80%: {euler[(0.80, 1)][0]:.1%} negative prices,",
        f"median {euler[(0.80, 1)][1]:.0f} instead of 78.",
        "",
        "Misreading: 'expected return 7%, so the typical",
        "investor compounds at 7%'. The median",
        "compounds at μ − σ²/2 = 5%.",
    ], fontsize=12, spacing=0.078)
    save10(fig, name="03_geometric_brownian_motion_and_lognormal_prices.png")


# ================================================================ 10/04
def bs_call(S, K, tau, r, sig):
    tau = np.maximum(tau, 1e-12)
    d1 = (np.log(S / K) + (r + 0.5 * sig**2) * tau) / (sig * np.sqrt(tau))
    d2 = d1 - sig * np.sqrt(tau)
    return S * stats.norm.cdf(d1) - K * np.exp(-r * tau) * stats.norm.cdf(d2), stats.norm.cdf(d1), \
        stats.norm.pdf(d1) / (S * sig * np.sqrt(tau))


def hedged_pnl(sig_real, rng_, sig_imp=0.20, r=0.01, K=100.0, n_days=252, n_paths=2_000):
    dt_ = 1 / n_days
    S_ = np.full(n_paths, 100.0)
    V, delta, gamma = bs_call(S_, K, 1.0, r, sig_imp)
    cash = -V + delta * S_
    gamma_terms = np.zeros(n_paths)
    for i in range(1, n_days + 1):
        z = rng_.standard_normal(n_paths)
        S_new = S_ * np.exp((r - 0.5 * sig_real**2) * dt_ + sig_real * np.sqrt(dt_) * z)
        ret = S_new / S_ - 1
        gamma_terms += 0.5 * gamma * S_**2 * (ret**2 - sig_imp**2 * dt_) * np.exp(r * (1 - i * dt_))
        cash = cash * np.exp(r * dt_)
        S_ = S_new
        tau = 1.0 - i * dt_
        if i < n_days:
            _, new_delta, gamma = bs_call(S_, K, tau, r, sig_imp)
            cash += (new_delta - delta) * S_
            delta = new_delta
    payoff = np.maximum(S_ - K, 0)
    return payoff - delta * S_ + cash, gamma_terms


def sheet_1004_ito():
    rng = np.random.default_rng(42)
    n_fine = 2**16
    dW = np.sqrt(1 / n_fine) * rng.standard_normal(n_fine)
    W = np.concatenate([[0.0], np.cumsum(dW)])
    WT = W[-1]
    steps = [2**k for k in range(2, 16, 2)]
    left, mid, right = [], [], []
    for n in steps:
        Wn = W[:: n_fine // n]
        Wmid = W[n_fine // n // 2:: n_fine // n]
        inc = np.diff(Wn)
        left.append(np.sum(Wn[:-1] * inc))
        mid.append(np.sum(Wmid[:n] * inc))
        right.append(np.sum(Wn[1:] * inc))
    check(WT, ".4f", "-0.3777")
    check((WT**2 - 1) / 2, ".4f", "-0.4287")
    assert [f"{v:.4f}" for v in left] == ["-2.1493", "-1.0198", "-0.6351", "-0.4967", "-0.4556", "-0.4281", "-0.4331"]
    assert [f"{v:.4f}" for v in mid[-2:]] == ["0.0674", "0.0712"]

    S0, mu, sigma = 100.0, 0.07, 0.20
    n_paths, n_steps = 5_000, 10_000
    dt = 1 / n_steps
    S = np.full(n_paths, S0)
    Wsum = np.zeros(n_paths)
    for _ in range(n_steps):
        dW_ = np.sqrt(dt) * rng.standard_normal(n_paths)
        S = S * (1 + mu * dt + sigma * dW_)
        Wsum += dW_
    ito = np.log(S0) + (mu - 0.5 * sigma**2) + sigma * Wsum
    naive = np.log(S0) + mu + sigma * Wsum
    check(np.mean(np.abs(np.log(S) - ito)), ".5f", "0.00022")
    check(np.mean(np.abs(np.log(S) - naive)), ".5f", "0.02000")
    check(np.mean(S**2), ",.0f", "12,040")
    e_s2 = S0**2 * np.exp(2 * mu + sigma**2)
    check(e_s2, ",.0f", "11,972")

    res = {}
    for sr, expected in [(0.15, ("-1.980", "0.710", "-1.979", "0.998")), (0.20, ("0.004", "0.434", "0.006", "0.993")),
                         (0.25, ("1.972", "0.993", "1.975", "0.996"))]:
        pnl, gt = hedged_pnl(sr, rng)
        res[sr] = (pnl, gt)
        got = (f"{pnl.mean():.3f}", f"{pnl.std():.3f}", f"{gt.mean():.3f}", f"{np.corrcoef(pnl, gt)[0, 1]:.3f}")
        assert got == expected, got
    price0 = bs_call(100.0, 100.0, 1.0, 0.01, 0.20)[0]
    check(price0, ".3f", "8.433")
    theta_day = 0.5 * 0.02 * 0.04 * 100**2 / 252
    check(theta_day, ".4f", "0.0159")
    breakeven = 100 * 0.2 / np.sqrt(252)

    fig = new_figure("Itô's lemma: (dW)² = dt, so the second-order Taylor term survives",
                     "df = (fₜ + a fₓ + ½ b² fₓₓ) dt + b fₓ dW;   d ln S = (μ − σ²/2) dt + σ dW;   "
                     r"∫₀ᵀ W dW = ($W_T^2$ − T)/2;   hedged option: ½ Γ S² (r² − σ²ᵢₘₚ Δt).")
    gs = grid(fig, top=0.84, wspace=0.3)

    ax = fig.add_subplot(gs[0, 0])
    for vals, lab, color, marker in [(left, "left-point sums (Itô)", BLUE, "o"),
                                     (mid, "midpoint sums", ORANGE, "s"),
                                     (right, "right-point sums", AQUA, "^")]:
        ax.semilogx(steps, vals, marker=marker, color=color, linewidth=1.6, label=lab)
    for val, color, lab in [((WT**2 - 1) / 2, BLUE, f"(W² − T)/2 = {(WT**2 - 1) / 2:.3f}"),
                            (WT**2 / 2, ORANGE, f"W²/2 = {WT**2 / 2:.3f}"),
                            ((WT**2 + 1) / 2, AQUA, f"(W² + T)/2 = {(WT**2 + 1) / 2:.3f}")]:
        ax.axhline(val, color=color, linestyle="--", linewidth=1)
        ax.text(steps[-1] * 1.3, val + 0.1, lab, ha="right", fontsize=9, color=color)
    ax.set_xticks(steps, [str(s) for s in steps], fontsize=8.5)
    ax.set_xlabel(f"number of steps (one path, W₁ = {WT:.3f})")
    ax.set_ylabel("Σ W(tᵢ*) ΔW")
    ax.set_ylim(-2.4, 2.5)
    ax.grid(True)
    legend(ax, loc="upper right", fontsize=8.5)
    ax.set_title("∫ W dW: the evaluation point matters")

    ax = fig.add_subplot(gs[0, 1])
    err_ito = np.log(S) - ito
    err_naive = np.log(S) - naive
    bins = np.linspace(-0.026, 0.004, 121)
    ax.hist(err_ito, bins=bins, color=BLUE, label=f"vs Itô: drift μ − σ²/2 (mean |err| {np.mean(np.abs(err_ito)):.5f})")
    ax.hist(err_naive, bins=bins, color=ORANGE, label=f"vs naive: drift μ (mean |err| {np.mean(np.abs(err_naive)):.3f})")
    ax.axvline(-0.5 * sigma**2, color=INK2, linestyle=":", linewidth=1.2)
    ax.text(-0.5 * sigma**2 + 0.0006, ax.get_ylim()[1] * 0.55, "−σ²/2 = −0.02", fontsize=9, color=INK2)
    ax.set_xlabel("simulated ln S₁ minus closed form")
    ax.set_ylabel("paths (of 5,000)")
    legend(ax, loc="upper left", fontsize=8.5)
    ax.grid(axis="y")
    ax.set_title("GBM stepped 10,000 times: Itô is right")

    panel(fig.add_subplot(gs[0, 2]), "Why the extra term", [
        "Taylor: Δf = f′ ΔX + ½ f″ (ΔX)² + …",
        "Smooth path: (ΔX)² ~ Δt², drops out.",
        "Brownian: (ΔW)² has mean Δt; summed over",
        "a path it is the elapsed time. It stays.",
        "",
        "f = ln S:  f′ = 1/S,  f″ = −1/S²  ⇒",
        "  d ln S = (μ − ½σ²) dt + σ dW  (7% → 5%).",
        "f = S²:  E[S₁²] = 100² exp(2μ + σ²) = 11,972",
        f"  (simulated {np.mean(S**2):,.0f}); Var S₁ = 469, SD 21.7.",
        "Convex f: randomness lifts the average (Jensen).",
    ], fontsize=12, spacing=0.083)

    ax = fig.add_subplot(gs[1, 0])
    for sr, color in [(0.15, BLUE), (0.20, MUTED), (0.25, ORANGE)]:
        ax.hist(res[sr][0], bins=50, histtype="stepfilled", alpha=0.45, color=color,
                label=f"realized {sr:.0%}: mean {res[sr][0].mean():+.2f} CHF")
        ax.hist(res[sr][0], bins=50, histtype="step", linewidth=1.4, color=color)
    ax.axvline(0, color=INK, linewidth=0.8)
    ax.set_xlabel("P&L at expiry (CHF)")
    ax.set_ylabel("paths (of 2,000)")
    ax.grid(axis="y")
    legend(ax, loc="upper right", fontsize=8.5)
    ax.set_title("Call bought at 20% implied vol, hedged daily")

    ax = fig.add_subplot(gs[1, 1])
    pnl25, gt25 = res[0.25]
    ax.scatter(gt25, pnl25, s=5, alpha=0.4, color=ORANGE)
    lim = [min(gt25.min(), pnl25.min()), max(gt25.max(), pnl25.max())]
    ax.plot(lim, lim, color=INK, linewidth=1, label="P&L = sum of gamma terms")
    ax.set_xlabel("Σ ½ Γ S² (r² − σ²_imp Δt)  (CHF)".replace("σ²_imp", "σ²ᵢₘₚ"))
    ax.set_ylabel("hedged P&L (CHF)")
    ax.grid(True)
    legend(ax, loc="upper left", fontsize=9)
    ax.set_title(f"Realized 25%: corr {np.corrcoef(pnl25, gt25)[0, 1]:.3f} with the gamma terms")

    panel(fig.add_subplot(gs[1, 2]), "The desk's reading (CHF 100 stock)", [
        f"The 1-year ATM call costs CHF {price0:.2f} at 20% vol.",
        "Long and delta-hedged, the P&L is gamma minus",
        "theta; the direction of the stock drops out.",
        f"Mean P&L: realized 15% → CHF {res[0.15][0].mean():+.2f},",
        f"20% → CHF {res[0.20][0].mean():+.2f},  25% → CHF {res[0.25][0].mean():+.2f}.",
        "",
        f"Γ = 0.02: theta pays CHF {theta_day:.4f} a day; a",
        f"move of CHF {breakeven:.2f} (one implied SD) breaks even.",
        "",
        "Misreading: 'a hedged option has no risk'.",
        f"Daily hedging still leaves SD CHF {res[0.20][0].std():.2f} at",
        "realized = implied.",
    ], fontsize=12, spacing=0.072)
    save10(fig, name="04_itos_lemma_intuitively.png")


# ================================================================ 10/05
def bs(S, K, T, r, sigma, kind="call"):
    return black_scholes(S, K, T, r, sigma, kind)


def bs_greeks(S, K, T, r, sigma):
    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    pdf = stats.norm.pdf(d1)
    return {"delta": stats.norm.cdf(d1), "gamma": pdf / (S * sigma * np.sqrt(T)), "vega": S * pdf * np.sqrt(T),
            "theta": -S * pdf * sigma / (2 * np.sqrt(T)) - r * K * np.exp(-r * T) * stats.norm.cdf(d2),
            "N(d2)": stats.norm.cdf(d2)}


def mc_call(S, K, T, r, sigma, N, rng_, method="plain"):
    if method == "antithetic":
        Z = rng_.standard_normal(N // 2)
        Z = np.concatenate([Z, -Z])
    else:
        Z = rng_.standard_normal(N)
    ST = S * np.exp((r - 0.5 * sigma**2) * T + sigma * np.sqrt(T) * Z)
    Y = np.exp(-r * T) * np.maximum(ST - K, 0)
    if method == "antithetic":
        pairs = 0.5 * (Y[: N // 2] + Y[N // 2:])
        return pairs.mean(), pairs.std(ddof=1) / np.sqrt(N // 2)
    if method == "control":
        X = np.exp(-r * T) * ST
        b = np.cov(X, Y)[0, 1] / X.var(ddof=1)
        Ycv = Y - b * (X - S)
        return Ycv.mean(), Ycv.std(ddof=1) / np.sqrt(N)
    return Y.mean(), Y.std(ddof=1) / np.sqrt(N)


def sheet_1005_black_scholes():
    rng = np.random.default_rng(42)
    S0, K, T, r, sigma = 100.0, 100.0, 1.0, 0.01, 0.20
    C, P_ = bs(S0, K, T, r, sigma), bs(S0, K, T, r, sigma, "put")
    g = bs_greeks(S0, K, T, r, sigma)
    check(C, ".4f", "8.4333")
    check(P_, ".4f", "7.4383")
    assert {k: round(v, 4) for k, v in g.items()} == \
        {"delta": 0.5596, "gamma": 0.0197, "vega": 39.4479, "theta": -4.4201, "N(d2)": 0.4801}

    Ns = [1_000, 10_000, 100_000, 1_000_000]
    methods = ["plain", "antithetic", "control"]
    mc = {}
    for N in Ns:
        for m in methods:
            mc[(N, m)] = mc_call(S0, K, T, r, sigma, N, rng, m)
    assert [f"{mc[(N, 'plain')][1]:.4f}" for N in Ns] == ["0.4097", "0.1363", "0.0429", "0.0135"]
    assert [f"{mc[(N, 'control')][1]:.4f}" for N in Ns] == ["0.1949", "0.0595", "0.0188", "0.0059"]
    assert [f"{mc[(N, 'antithetic')][1]:.4f}" for N in Ns] == ["0.3427", "0.1054", "0.0333", "0.0105"]
    assert [f"{mc[(N, 'plain')][0]:.4f}" for N in Ns] == ["7.9014", "8.3666", "8.3821", "8.4368"]

    cover = []
    for _ in range(1_000):
        est, se = mc_call(S0, K, T, r, sigma, 10_000, rng)
        cover.append(abs(est - C) <= 1.96 * se)
    check(np.mean(cover), ".1%", "95.8%")

    dt = T / 12
    Z = rng.standard_normal((100_000, 12))
    logS = np.log(S0) + np.cumsum((r - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * Z, axis=1)
    paths = np.exp(logS)
    Y = np.exp(-r * T) * np.maximum(paths.mean(axis=1) - K, 0)
    X = np.exp(-r * T) * np.maximum(paths[:, -1] - K, 0)
    b = np.cov(X, Y)[0, 1] / X.var(ddof=1)
    Ycv = Y - b * (X - C)
    asian_plain = (Y.mean(), Y.std(ddof=1) / np.sqrt(100_000))
    asian_cv = (Ycv.mean(), Ycv.std(ddof=1) / np.sqrt(100_000))
    check(asian_cv[0], ".4f", "5.1149")
    check(1.96 * asian_cv[1], ".4f", "0.0257")
    check((asian_plain[1] / asian_cv[1]) ** 2, ".1f", "3.7")
    corr_asian = np.corrcoef(X, Y)[0, 1]

    lam, mu_j, sig_j, T_j = 0.5, -0.10, 0.10, 0.5
    kappa = np.exp(mu_j + 0.5 * sig_j**2) - 1
    Zj = rng.standard_normal(1_000_000)
    n_j = rng.poisson(lam * T_j, 1_000_000)
    J = n_j * mu_j + np.sqrt(n_j) * sig_j * rng.standard_normal(1_000_000)
    ST_j = S0 * np.exp((r - 0.5 * 0.15**2 - lam * kappa) * T_j + 0.15 * np.sqrt(T_j) * Zj + J)
    strikes = np.arange(70, 135, 5.0)
    prices = np.array([np.exp(-r * T_j) * np.mean(np.maximum(ST_j - k, 0)) for k in strikes])
    ivs = np.array([brentq(lambda s: bs(S0, k, T_j, r, s) - p, 1e-4, 3.0) for p, k in zip(prices, strikes)])
    assert [f"{v:.2%}" for v in ivs] == ["21.45%", "20.97%", "20.13%", "19.24%", "18.45%", "17.81%", "17.33%",
                                         "16.99%", "16.74%", "16.57%", "16.45%", "16.37%", "16.33%"]
    check(np.exp(-r * T_j) * ST_j.mean(), ".3f", "99.985")

    p_real = stats.norm.cdf((0.07 - 0.02) / 0.2)
    check(p_real, ".1%", "59.9%")
    Z5 = rng.standard_normal(1_000_000)
    ST_real = S0 * np.exp((0.07 - 0.5 * sigma**2) * T + sigma * np.sqrt(T) * Z5)
    wrong_price = np.exp(-r * T) * np.maximum(ST_real - K, 0).mean()
    check(wrong_price, ".4f", "12.2579")

    fig = new_figure("Black–Scholes: price = discounted risk-neutral expectation; Monte Carlo adds an error bar",
                     "C = S₀N(d₁) − Ke^{−rT}N(d₂),   d₁,₂ = [ln(S₀/K) + (r ± σ²/2)T] / (σ√T);   "
                     r"Monte Carlo SE = $s_Y$ / √N.".replace("e^{−rT}", "e⁻ʳᵀ"))
    gs = grid(fig, top=0.84, wspace=0.3)

    ax = fig.add_subplot(gs[0, 0])
    S_grid = np.linspace(60, 140, 200)
    for T_, color in [(1.0, BLUE), (0.25, AQUA), (0.02, ORANGE)]:
        ax.plot(S_grid, bs(S_grid, K, T_, r, sigma), color=color, linewidth=2, label=f"T = {T_} years")
    ax.plot(S_grid, np.maximum(S_grid - K, 0), color=INK, linewidth=1, label="payoff max(S − 100, 0)")
    ax.plot(S0, C, "o", color=BLUE, markersize=7, zorder=3)
    ax.annotate(f"C = {C:.4f}\nΔ = N(d₁) = {g['delta']:.4f}", (S0, C), textcoords="offset points",
                xytext=(-95, 28), fontsize=9.5, arrowprops=dict(arrowstyle="-", color=INK2, linewidth=0.8))
    ax.set_xlabel("stock price S (CHF)")
    ax.set_ylabel("call value (CHF)")
    ax.grid(True)
    legend(ax, loc="upper left", fontsize=9)
    ax.set_title("Call price, K = 100, σ = 20%, r = 1%")

    ax = fig.add_subplot(gs[0, 1])
    x = np.linspace(40, 220, 500)
    for drift, color, lab in [(r, BLUE, "risk-neutral Q (drift r = 1%)"), (0.07, ORANGE, "real world (μ = 7%)")]:
        pdf = stats.lognorm.pdf(x, s=sigma, scale=S0 * np.exp(drift - 0.5 * sigma**2))
        ax.plot(x, pdf, color=color, linewidth=2, label=lab)
        ax.fill_between(x[x > K], pdf[x > K], color=color, alpha=0.18)
    ax.axvline(K, color=INK, linewidth=0.9)
    ax.text(140, 0.0215, f"Q(S₁ > 100) = N(d₂) = {g['N(d2)']:.1%}", fontsize=9.5, color=BLUE)
    ax.text(140, 0.0195, f"P(S₁ > 100) = {p_real:.1%}", fontsize=9.5, color=ORANGE)
    ax.set_xlabel("S₁ (CHF)")
    ax.set_ylabel("density")
    ax.set_ylim(0, 0.03)
    ax.grid(True)
    legend(ax, loc="upper left", fontsize=9)
    ax.set_title("The price uses Q, not the real world")

    panel(fig.add_subplot(gs[0, 2]), "At the money: S = K = CHF 100", [
        "T = 1 year, r = 1%, σ = 20%:",
        f"`call {C:.4f}   put {P_:.4f}   (parity exact)`",
        f"`delta {g['delta']:.4f}   gamma {g['gamma']:.4f} per CHF`",
        f"`vega  {g['vega']:.2f}    theta {g['theta']:.2f} per year`",
        f"N(d₂) = {g['N(d2)']:.1%}; PV of paying the strike 47.53.",
        f"Vega: CHF {g['vega'] / 100:.2f} per volatility point.",
        f"Theta: CHF {-g['theta'] / 365:.3f} per calendar day.",
        "The 2,000-step tree of 10/01 gives 8.4323.",
        "",
        "The PDE: θ + ½σ²S²Γ + rSΔ − rV = 0 — theta",
        "pays for gamma; μ never appears.",
    ], fontsize=12, spacing=0.078)

    ax = fig.add_subplot(gs[1, 0])
    for m, color, marker in [("plain", BLUE, "o"), ("antithetic", AQUA, "s"), ("control", ORANGE, "^")]:
        ax.loglog(Ns, [mc[(N, m)][1] for N in Ns], marker=marker, color=color, linewidth=1.8,
                  label=f"{m}: {mc[(1_000_000, m)][1]:.4f} at 10⁶")
    ax.loglog([1e3, 1e6], mc[(1_000, "plain")][1] * np.sqrt(1e3 / np.array([1e3, 1e6])), ":", color=INK2,
              label="slope −½")
    ax.set_xlabel("number of paths N")
    ax.set_ylabel("standard error (CHF)")
    ax.grid(True, which="both")
    legend(ax, loc="lower left", fontsize=9)
    ax.set_title("Monte Carlo error falls like 1/√N")

    ax = fig.add_subplot(gs[1, 1])
    ax.plot(strikes, ivs, "o-", color=BLUE, linewidth=2, label="implied vol of jump-model prices")
    ax.axhline(0.15, color=MUTED, linestyle=":", linewidth=1.5, label="diffusion volatility 15%")
    total_vol = np.sqrt(0.15**2 + 0.5 * (0.10**2 + 0.10**2))
    ax.axhline(total_vol, color=INK, linestyle="--", linewidth=1, label=f"total vol incl. jumps {total_vol:.1%}")
    for k_, v in [(70, ivs[0]), (100, ivs[6]), (130, ivs[-1])]:
        ax.annotate(f"{v:.1%}", (k_, v), textcoords="offset points", xytext=(4, 8), ha="left", fontsize=9.5)
    pct_axis(ax)
    ax.set_xlabel("strike (CHF), T = 0.5")
    ax.set_ylabel("Black–Scholes implied vol")
    ax.set_ylim(0.14, 0.23)
    ax.grid(True)
    legend(ax, loc="upper right", fontsize=9)
    ax.set_title("Down-jumps (−10%, one per 2 years) → skew")

    panel(fig.add_subplot(gs[1, 2]), "Monte Carlo in practice", [
        f"95% intervals with 10,000 paths cover the true",
        f"8.4333 in {np.mean(cover):.1%} of 1,000 runs.",
        f"Asian call (12 fixings): CHF {asian_cv[0]:.2f} ± {1.96 * asian_cv[1]:.3f};",
        f"European as control (corr {corr_asian:.2f}) cuts variance",
        f"by {(asian_plain[1] / asian_cv[1]) ** 2:.1f}×, like {(asian_plain[1] / asian_cv[1]) ** 2:.1f}× more paths.",
        "",
        "Misreading: 'N(d₂) is the chance of a payoff'.",
        f"Real P = {p_real:.1%}. Pricing under it, discounted",
        f"at r, gives CHF {wrong_price:.2f}: wrong by CHF {wrong_price - C:.2f}.",
        "Implied vol is a price, not a forecast.",
    ], fontsize=12, spacing=0.083)
    save10(fig, name="05_black_scholes_and_monte_carlo_pricing.png")


if __name__ == "__main__":
    sheet_0901_random_walk()
    sheet_0902_ewma()
    sheet_0903_garch()
    sheet_1001_binomial()
    sheet_1002_brownian()
    sheet_1003_gbm()
    sheet_1004_ito()
    sheet_1005_black_scholes()
