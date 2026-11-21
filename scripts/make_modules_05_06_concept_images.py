#!/usr/bin/env python3
"""Concept sheets for modules 05 (risk measures) and 06 (estimation error).

One page per notebook that summarizes its central idea. Every number is computed here from the
same parameters, simulated data and random seeds the notebook uses (same rng draws in the same
order), and is checked against the notebook's printed outputs with asserts.
Images are written to modules/05_risk_measures/img/ and modules/06_estimation_error/img/.

Run from anywhere:  python scripts/make_modules_05_06_concept_images.py
"""
from functools import partial

import numpy as np
import pandas as pd
from scipy import optimize, sparse, stats
from matplotlib.ticker import FuncFormatter

from viz_style import (REPO, SURFACE, INK, INK2, MUTED, BLUE, BLUE_LIGHT, ORANGE, AQUA, GRID,
                       new_figure, grid, panel)
from viz_style import save as _save

MODULE_05 = REPO / "modules" / "05_risk_measures"
MODULE_06 = REPO / "modules" / "06_estimation_error"
save_05 = partial(_save, folder=MODULE_05 / "img")
save_06 = partial(_save, folder=MODULE_06 / "img")

ORANGE_LIGHT = "#f8c9b3"
AQUA_LIGHT = "#a9e3cd"
TRADING_DAYS = 252

# the three-asset universe of module 04, shared by most notebooks here
ASSETS = ["Swiss equities", "Global equities", "Swiss bonds"]
MU = np.array([0.065, 0.07, 0.02])                     # annual expected returns, decimal
VOLS = np.array([0.16, 0.17, 0.05])                    # annual volatilities, decimal
CORR = np.array([[1.0, 0.8, 0.1], [0.8, 1.0, 0.0], [0.1, 0.0, 1.0]])
SIGMA = np.diag(VOLS) @ CORR @ np.diag(VOLS)           # annual covariance matrix
W_403030 = np.array([0.4, 0.3, 0.3])


# ================================================================ helpers
def multivariate_t(n, Sigma, df, rng):
    """Same generator as 05/01: normal draws divided by sqrt(chi2/df), rescaled so Cov = Sigma."""
    L = np.linalg.cholesky(Sigma * (df - 2) / df)
    z = rng.standard_normal((n, Sigma.shape[0])) @ L.T
    chi2 = rng.chisquare(df, size=(n, 1))
    return z / np.sqrt(chi2 / df)


def chf(v):
    return f"CHF {v:,.0f}"


def pct_axis(ax, axis="x", decimals=0):
    fmt = FuncFormatter(lambda v, _: f"{v:.{decimals}%}")
    (ax.xaxis if axis == "x" else ax.yaxis).set_major_formatter(fmt)


def k_axis(ax, axis="y"):
    fmt = FuncFormatter(lambda v, _: f"{v / 1000:,.0f}k")
    (ax.xaxis if axis == "x" else ax.yaxis).set_major_formatter(fmt)


def legend(ax, **kw):
    params = dict(fontsize=9, frameon=True, facecolor=SURFACE, edgecolor="none", framealpha=0.92)
    params.update(kw)
    ax.legend(**params)


def es_historical(losses, alpha):
    """05/02: average of the worst (1 - alpha) share; the boundary scenario gets fractional weight."""
    losses = np.sort(np.asarray(losses))[::-1]
    k = (1 - alpha) * len(losses)
    k_int = int(np.floor(k))
    total = losses[:k_int].sum() + (k - k_int) * (losses[k_int] if k_int < len(losses) else 0.0)
    return total / k


def es_discrete(values, probs, alpha):
    """05/02: exact VaR and ES of a discrete loss distribution."""
    values, probs = np.asarray(values, float), np.asarray(probs, float)
    order = np.argsort(values)
    values, probs = values[order], probs[order]
    cdf = np.cumsum(probs)
    var = values[np.searchsorted(cdf, alpha - 1e-12)]
    above = values > var
    es = (np.sum(values[above] * probs[above]) + var * (cdf[values <= var][-1] - alpha)) / (1 - alpha)
    return var, es


def es_normal(value, sigma, alpha, mu=0.0):
    return value * (sigma * stats.norm.pdf(stats.norm.ppf(alpha)) / (1 - alpha) - mu)


def es_t(value, sigma, alpha, df):
    t_a = stats.t.ppf(alpha, df)
    es_std = stats.t.pdf(t_a, df) / (1 - alpha) * (df + t_a ** 2) / (df - 1)
    return value * sigma * np.sqrt((df - 2) / df) * es_std


def var_t(value, sigma, alpha, df):
    return value * sigma * np.sqrt((df - 2) / df) * stats.t.ppf(alpha, df)


# ================================================================ 05/01 value at risk
def sheet_05_01_value_at_risk():
    rng = np.random.default_rng(42)
    value = 10_000_000                                     # CHF

    def parametric_var(v, sigma, alpha, mu=0.0):
        return v * (stats.norm.ppf(alpha) * sigma - mu)

    def historical_var(v, returns, alpha):
        return -v * np.quantile(returns, 1 - alpha)

    var_single = {a: parametric_var(value, 0.01, a) for a in (0.95, 0.99)}
    assert [f"{var_single[a]:,.0f}" for a in (0.95, 0.99)] == ["164,485", "232,635"]
    assert f"{var_single[0.99] * np.sqrt(10):,.0f}" == "735,656"

    Sigma_daily = SIGMA / TRADING_DAYS
    w = W_403030
    sigma_p = np.sqrt(w @ Sigma_daily @ w)
    var_portfolio = parametric_var(value, sigma_p, 0.99)
    var_standalone = parametric_var(value * w, np.sqrt(np.diag(Sigma_daily)), 0.99)
    assert f"{sigma_p:.3%}" == "0.700%" and f"{var_portfolio:,.0f}" == "162,768"
    assert f"{var_standalone.sum():,.0f}" == "190,510"
    benefit = var_standalone.sum() - var_portfolio
    assert f"{benefit:,.0f}" == "27,742"

    df_t = 4
    n_hist = 4 * TRADING_DAYS
    hist_port_r = multivariate_t(n_hist, Sigma_daily, df_t, rng) @ w
    sample_vol = hist_port_r.std(ddof=1)
    assert f"{sample_vol:.3%}" == "0.737%" and f"{stats.kurtosis(hist_port_r):.1f}" == "13.6"

    def monte_carlo_var(alpha, n_sims):
        sims = multivariate_t(n_sims, Sigma_daily, df_t, rng) @ w
        return -value * np.quantile(sims, 1 - alpha)

    alphas = [0.95, 0.99, 0.995]
    table = {"normal": [], "historical": [], "mc": [], "exact": []}
    for alpha in alphas:
        table["normal"].append(parametric_var(value, sample_vol, alpha))
        table["historical"].append(historical_var(value, hist_port_r, alpha))
        table["mc"].append(monte_carlo_var(alpha, 200_000))
        table["exact"].append(value * stats.t.ppf(alpha, df_t) * sigma_p * np.sqrt((df_t - 2) / df_t))
    table = {k: np.array(v) for k, v in table.items()}
    # the notebook's reading of its (unprinted) table: normal above t at 95%, below at 99% and 99.5%
    assert table["normal"][0] > table["exact"][0] and np.all(table["normal"][1:] < table["exact"][1:])

    hist_vars = np.empty(2_000)
    for k in range(len(hist_vars)):
        sample = multivariate_t(n_hist, Sigma_daily, df_t, rng) @ w
        hist_vars[k] = historical_var(value, sample, 0.99)
    exact_99 = table["exact"][1]
    lo_hv, hi_hv = np.quantile(hist_vars, [0.05, 0.95])
    assert f"{exact_99:,.0f}" == "185,377" and f"{hist_vars.mean():,.0f}" == "183,596"
    assert f"{lo_hv:,.0f}" == "157,513" and f"{hi_hv:,.0f}" == "214,276"

    n_sims = 200_000
    daily_sims = multivariate_t(n_sims * 10, Sigma_daily, df_t, rng) @ w
    ten_day = daily_sims.reshape(n_sims, 10).sum(axis=1)
    var_1d_mc = -value * np.quantile(daily_sims[:n_sims], 0.01)
    var_10d_mc = -value * np.quantile(ten_day, 0.01)
    assert f"{var_1d_mc:,.0f}" == "185,012" and f"{var_10d_mc:,.0f}" == "538,397"
    assert f"{var_1d_mc * np.sqrt(10):,.0f}" == "585,060"
    del daily_sims, ten_day

    n_sims = 1_000_000
    p_default, face = 0.04, 1_000_000
    loss_a = face * (rng.random(n_sims) < p_default)
    loss_b = face * (rng.random(n_sims) < p_default)

    def es_from_losses(losses, alpha):
        return np.sort(losses)[int(np.floor(alpha * len(losses))):].mean()

    bonds = {}
    for name, losses in [("bond A", loss_a), ("bond B", loss_b), ("A + B", loss_a + loss_b)]:
        bonds[name] = (np.quantile(losses, 0.95), es_from_losses(losses, 0.95))
    assert [f"{bonds[k][0]:,.0f}" for k in bonds] == ["0", "0", "1,000,000"]
    assert [f"{bonds[k][1]:,.0f}" for k in bonds] == ["805,300", "797,200", "1,032,000"]
    del loss_a, loss_b

    regime_vols = np.concatenate([np.full(3 * TRADING_DAYS, 0.008), np.full(TRADING_DAYS, 0.020),
                                  np.full(TRADING_DAYS, 0.008)])
    returns_bt = rng.standard_normal(len(regime_vols)) * regime_vols
    var_bt = np.full(len(returns_bt), np.nan)
    for t in range(TRADING_DAYS, len(returns_bt)):
        var_bt[t] = -np.quantile(returns_bt[t - TRADING_DAYS:t], 0.01)
    exceptions = (-returns_bt > var_bt) & ~np.isnan(var_bt)
    year = np.arange(len(returns_bt)) // TRADING_DAYS + 1
    per_year = [int(exceptions[year == y].sum()) for y in range(2, 6)]
    assert per_year == [2, 4, 15, 0]
    p_crisis = stats.binom.sf(per_year[2] - 1, TRADING_DAYS, 0.01)

    fig = new_figure("VaR is a quantile: the loss exceeded on only 1 day in 100",
                     r"$\mathrm{VaR}_\alpha = -V\,q_{1-\alpha}(R)$;  normal: $V z_\alpha\sigma$ "
                     r"($z_{0.99} = 2.326$).   CHF 10m in 40/30/30, 1-day horizon, daily returns from a "
                     r"fat-tailed $t(4)$.")
    gs = grid(fig, top=0.84, wspace=0.3)

    ax = fig.add_subplot(gs[0, 0])
    bins = np.linspace(-0.045, 0.03, 76)
    unit = 1 / (len(hist_port_r) * (bins[1] - bins[0]))       # density weight per observation
    ax.hist(hist_port_r, bins=bins, weights=np.full(len(hist_port_r), unit), color=BLUE_LIGHT, zorder=2,
            label="4 years of daily returns, t(4)")
    tail_cut = -table["historical"][1] / value
    in_tail = hist_port_r <= tail_cut
    ax.hist(hist_port_r[in_tail], bins=bins, weights=np.full(in_tail.sum(), unit), color=ORANGE, zorder=3,
            label=f"worst 1% of days ({in_tail.sum()} of {len(hist_port_r)})")
    x = np.linspace(-0.045, 0.03, 400)
    ax.plot(x, stats.norm.pdf(x, 0, sample_vol), color=INK, linewidth=1.4, label="normal, same σ", zorder=4)
    ax.axvline(-table["normal"][1] / value, color=BLUE, linestyle="--", linewidth=1.6, zorder=4,
               label=f"normal 99% VaR {-table['normal'][1] / value:.2%}")
    ax.axvline(tail_cut, color=ORANGE, linestyle="--", linewidth=1.6, zorder=4,
               label=f"historical 99% VaR {tail_cut:.2%}")
    pct_axis(ax, "x", 0)
    ax.set_xlim(-0.045, 0.03)
    ax.set_xlabel("daily portfolio return (decimal, shown in %)")
    ax.set_ylabel("density")
    ax.grid(True, zorder=0)
    legend(ax, loc="upper left", fontsize=8.5)
    ax.set_title("The 99% VaR cuts off the worst 1% of days")

    ax = fig.add_subplot(gs[0, 1])
    pos = np.arange(3)
    series = [("parametric normal", "normal", BLUE), ("historical (4 y)", "historical", ORANGE),
              ("Monte Carlo t(4)", "mc", AQUA), ("exact t(4)", "exact", MUTED)]
    width = 0.2
    for k, (label, key, color) in enumerate(series):
        ax.bar(pos + (k - 1.5) * width, table[key], width=width - 0.02, color=color, label=label, zorder=2)
    for p in pos:
        ax.text(p - 1.5 * width, table["normal"][p] + 4_000, f"{table['normal'][p] / 1000:.0f}k",
                ha="center", fontsize=8.5, color=BLUE)
        ax.text(p + 1.5 * width, table["exact"][p] + 4_000, f"{table['exact'][p] / 1000:.0f}k",
                ha="center", fontsize=8.5, color=INK2)
    ax.set_xticks(pos, ["95%", "99%", "99.5%"])
    ax.set_xlabel("confidence level α")
    ax.set_ylabel("1-day VaR (CHF)")
    k_axis(ax)
    ax.set_ylim(0, 290_000)
    ax.grid(axis="y", zorder=0)
    legend(ax, loc="upper left", fontsize=8.5)
    ax.set_title("Same σ, fat tails: normal VaR too low at 99%+")

    panel(fig.add_subplot(gs[0, 2]), "Three ways to the same quantile", [
        "Parametric: z_α σ V. Instant, assumes normality.",
        "Historical: empirical quantile of past returns",
        "  applied to today's portfolio. Window-bound.",
        "Monte Carlo: simulate a model, revalue, take",
        "  the quantile. Flexible, model risk and noise.",
        "",
        "CHF 10m at 1% daily vol:",
        f"  95% VaR {chf(var_single[0.95])},  99% VaR {chf(var_single[0.99])}",
        f"40/30/30 portfolio, 99%: {chf(var_portfolio)} vs",
        f"  {chf(var_standalone.sum())} standalone: diversification",
        f"  saves {chf(benefit)} ({benefit / var_standalone.sum():.0%}).",
    ], fontsize=12, spacing=0.078)

    ax = fig.add_subplot(gs[1, 0])
    days = np.arange(len(returns_bt))
    ax.axvspan(3 * TRADING_DAYS, 4 * TRADING_DAYS, color=ORANGE_LIGHT, alpha=0.45, zorder=0,
               label="crisis: daily vol 0.8% → 2%")
    ax.plot(days, returns_bt, color=MUTED, linewidth=0.5, zorder=1, label="daily return")
    ax.plot(days, -var_bt, color=BLUE, linewidth=1.6, zorder=2, label="− 99% historical VaR (252 days)")
    ax.scatter(days[exceptions], returns_bt[exceptions], color=ORANGE, edgecolor=INK, linewidth=0.5,
               s=22, zorder=3, label="exception")
    for y, k in zip(range(2, 6), per_year):
        ax.text((y - 0.5) * TRADING_DAYS, 0.062, f"{k}", ha="center", fontsize=12, weight="bold",
                color=ORANGE if k >= 10 else INK2)
    ax.text(0.5 * TRADING_DAYS, 0.062, "exceptions:", ha="center", fontsize=9.5, color=INK2)
    ax.set_ylim(-0.105, 0.075)
    pct_axis(ax, "y", 0)
    ax.set_xlabel("trading day")
    ax.set_ylabel("daily return")
    ax.grid(True, zorder=0)
    legend(ax, loc="lower left", fontsize=8.3, ncol=2)
    ax.set_title("Backtest: 15 exceptions in the crisis year")

    ax = fig.add_subplot(gs[1, 1])
    names = list(bonds)
    pos = np.arange(3)
    var_vals = np.array([bonds[k][0] for k in names])
    es_vals = np.array([bonds[k][1] for k in names])
    ax.bar(pos - 0.2, var_vals, width=0.36, color=BLUE, label="95% VaR", zorder=2)
    ax.bar(pos + 0.2, es_vals, width=0.36, color=ORANGE, label="95% ES (05/02)", zorder=2)
    for p, v, e in zip(pos, var_vals, es_vals):
        ax.text(p - 0.2, v + 25_000, f"{v / 1000:,.0f}k", ha="center", fontsize=9.5)
        ax.text(p + 0.2, e + 25_000, f"{e / 1000:,.0f}k", ha="center", fontsize=9.5)
    ax.set_xticks(pos, ["bond A\n(4% default)", "bond B\n(4% default)", "A + B\n(independent)"])
    ax.set_ylabel("risk (CHF)")
    k_axis(ax)
    ax.set_ylim(0, 1_300_000)
    ax.grid(axis="y", zorder=0)
    legend(ax, loc="upper left", fontsize=9)
    ax.set_title("Two bonds: VaR(A + B) > VaR(A) + VaR(B)")

    panel(fig.add_subplot(gs[1, 2]), "Reading a VaR number", [
        "“99% 1-day VaR = CHF 185k”: on 1 day in 100",
        "the loss is larger, and VaR says nothing about",
        "how much larger. It is not a maximum loss.",
        "",
        "Estimation noise: 99% historical VaR from 4 y",
        f"  of t(4) data, 5%-95%: {lo_hv / 1000:.0f}k to {hi_hv / 1000:.0f}k (true {exact_99 / 1000:.0f}k).",
        f"√10 × 1-day VaR: {var_1d_mc * np.sqrt(10) / 1000:.0f}k vs simulated 10-day {var_10d_mc / 1000:.0f}k.",
        f"Crisis year: 15 exceptions where 2.5 expected,",
        f"  P = {p_crisis:.0e} if the model were right: red zone.",
        "Two bonds: VaR penalizes diversification.",
    ], fontsize=12, spacing=0.078)
    save_05(fig, name="01_value_at_risk.png")


# ================================================================ 05/02 expected shortfall
def sheet_05_02_expected_shortfall():
    rng = np.random.default_rng(42)
    value, sigma, alpha, df_t = 10_000_000, 0.01, 0.99, 4

    n_sims = 2_000_000
    loss_n = value * sigma * rng.standard_normal(n_sims)
    loss_t = value * sigma * np.sqrt((df_t - 2) / df_t) * rng.standard_t(df_t, n_sims)

    def ru_objective(c, losses, a):
        return c + np.mean(np.maximum(losses - c, 0.0)) / (1 - a)

    ru = {}
    for name, losses in [("normal", loss_n), ("t(4)", loss_t)]:
        res = optimize.minimize_scalar(ru_objective, args=(losses, alpha),
                                       bounds=(0, 6 * value * sigma), method="bounded")
        ru[name] = (res.x, np.quantile(losses, alpha), res.fun, es_historical(losses, alpha))
    assert [f"{v:,.0f}" for v in ru["normal"]] == ["232,773", "232,771", "266,748", "266,748"]
    assert [f"{v:,.0f}" for v in ru["t(4)"]] == ["264,284", "264,284", "367,304", "367,304"]
    c_grid = np.linspace(0, 6 * value * sigma, 120)
    F = np.array([ru_objective(c, loss_t[:200_000], 0.99) for c in c_grid])
    del loss_n

    ex1 = {a: (value * sigma * stats.norm.ppf(a), es_normal(value, sigma, a)) for a in (0.95, 0.975, 0.99)}
    assert [f"{ex1[a][1]:,.0f}" for a in ex1] == ["206,271", "233,780", "266,521"]
    one_bond = es_discrete([0, 1e6], [0.96, 0.04], 0.95)
    two_bonds = es_discrete([0, 1e6, 2e6], stats.binom.pmf([0, 1, 2], 2, 0.04), 0.95)
    assert f"{one_bond[1]:,.0f}" == "800,000" and f"{two_bonds[1]:,.0f}" == "1,032,000"

    ratio = {}
    for nu in [3, 4, np.inf]:
        var99 = stats.norm.ppf(0.99) if np.isinf(nu) else var_t(1, 1, 0.99, nu)
        es975 = es_normal(1, 1, 0.975) if np.isinf(nu) else es_t(1, 1, 0.975, nu)
        ratio[nu] = es975 / var99
    assert [f"{ratio[nu]:.3f}" for nu in (3, 4, np.inf)] == ["1.110", "1.066", "1.005"]

    # estimation noise from one year of t(4) data (table not printed; checked against the text)
    samples = value * sigma * np.sqrt((df_t - 2) / df_t) * rng.standard_t(df_t, (5_000, TRADING_DAYS))
    est = {"99% VaR": np.array([np.quantile(s, 0.99) for s in samples]),
           "97.5% ES": np.array([es_historical(s, 0.975) for s in samples]),
           "99% ES": np.array([es_historical(s, 0.99) for s in samples])}
    true = {"99% VaR": var_t(value, sigma, 0.99, df_t), "97.5% ES": es_t(value, sigma, 0.975, df_t),
            "99% ES": es_t(value, sigma, 0.99, df_t)}
    rel_se = {k: np.std(est[k], ddof=1) / true[k] for k in est}
    bias_99es = 1 - est["99% ES"].mean() / true["99% ES"]
    assert round(rel_se["99% ES"], 2) == 0.28 and round(rel_se["97.5% ES"], 2) == 0.20
    assert abs(rel_se["99% VaR"] - 0.175) < 0.0051 and abs(bias_99es - 0.05) < 0.015

    # concentration: CHF 1m over n bonds
    n_bonds = np.arange(1, 41)
    conc = np.array([es_discrete(np.arange(n + 1) * 1e6 / n, stats.binom.pmf(np.arange(n + 1), n, 0.04), 0.95)
                     for n in n_bonds])
    assert round(conc[1, 0]) == 500_000 and round(conc[8, 0] / 1000) == 111 and round(conc[9, 0]) == 200_000

    # min-variance vs min-ES with a put writer
    trading_days = TRADING_DAYS
    Sigma_daily = SIGMA / trading_days
    mu_daily = MU / trading_days
    n_scen = 20_000
    p_crash, crash = 0.002, -0.06
    put_r = (0.04 / trading_days - p_crash * crash
             + 0.003 * rng.standard_normal(n_scen)
             + crash * (rng.random(n_scen) < p_crash))
    R = np.column_stack([mu_daily + multivariate_t(n_scen, Sigma_daily, df_t, rng), put_r])
    assert np.sum(put_r < -0.04) == 54
    standalone_var = np.array([np.quantile(-R[:, i], 0.99) for i in range(4)])
    assert np.argmin(standalone_var) == 3

    S = np.cov(R, rowvar=False)
    res = optimize.minimize(lambda x: x @ S @ x, np.full(4, 0.25), method="SLSQP", bounds=[(0, 1)] * 4,
                            constraints=[{"type": "eq", "fun": lambda x: x.sum() - 1}],
                            options={"ftol": 1e-14, "maxiter": 500})
    w_mv = res.x
    n, k = R.shape
    cost = np.concatenate([np.zeros(k), [1.0], np.full(n, 1 / (0.01 * n))])
    A_ub = sparse.hstack([sparse.csr_matrix(-R), sparse.csr_matrix(-np.ones((n, 1))), -sparse.eye(n)])
    A_eq = np.concatenate([np.ones(k), [0.0], np.zeros(n)])[None, :]
    lp = optimize.linprog(cost, A_ub=A_ub, b_ub=np.zeros(n), A_eq=A_eq, b_eq=[1.0],
                          bounds=[(0, 1)] * k + [(None, None)] + [(0, None)] * n, method="highs")
    w_es = lp.x[:k]
    assert f"{lp.fun:.3%}" == "0.983%"

    def describe(wp):
        r = R @ wp
        return (r.std(ddof=1) * np.sqrt(trading_days), np.quantile(-r, 0.99), es_historical(-r, 0.99))

    d_mv, d_es = describe(w_mv), describe(w_es)
    assert f"{d_mv[0]:.1%}" == "3.9%" and f"{d_es[0]:.1%}" == "4.2%"
    assert f"{d_mv[1]:.2%}" == "0.60%" and f"{d_es[1]:.2%}" == "0.72%"
    assert f"{d_mv[2]:.2%}" == "1.12%" and f"{d_es[2]:.2%}" == "0.98%"

    fig = new_figure("Expected shortfall: the average loss once you are in the tail",
                     r"$\mathrm{ES}_\alpha = E[L \mid L \geq \mathrm{VaR}_\alpha] = "
                     r"\frac{1}{1-\alpha}\int_\alpha^1 \mathrm{VaR}_u\,du$;   normal: "
                     r"$\sigma\,\varphi(z_\alpha)/(1-\alpha)$.   Coherent, convex, Basel's 97.5% capital measure.")
    gs = grid(fig, top=0.84, wspace=0.3)

    ax = fig.add_subplot(gs[0, 0])
    x = np.linspace(-4, 7, 1_000)
    t_scale = np.sqrt((df_t - 2) / df_t)
    curves = [("normal", stats.norm.pdf(x), stats.norm.ppf(0.99), es_normal(1, 1, 0.99), BLUE),
              ("t(4), same σ", stats.t.pdf(x / t_scale, df_t) / t_scale, var_t(1, 1, 0.99, df_t),
               es_t(1, 1, 0.99, df_t), ORANGE)]
    for name, pdf, v99, e99, color in curves:
        ax.plot(x, pdf, color=color, linewidth=1.8, label=name)
        tail = x >= v99
        ax.fill_between(x[tail], pdf[tail], color=color, alpha=0.25)
        ax.axvline(v99, color=color, linestyle="--", linewidth=1.3,
                   label=f"{name.split(',')[0]}: 99% VaR {v99:.2f}σ (dashed), ES {e99:.2f}σ")
        ax.axvline(e99, color=color, linewidth=1.3)
    ax.set_yscale("log")
    ax.set_ylim(1e-5, 60)
    ax.set_yticks([1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1])
    ax.set_xlim(-4, 7)
    ax.set_xlabel("daily loss in units of daily σ (positive = loss)")
    ax.set_ylabel("density (log scale)")
    ax.grid(True, which="major")
    legend(ax, loc="upper right", fontsize=8.5)
    ax.set_title("ES = mean of the shaded worst 1%")

    ax = fig.add_subplot(gs[0, 1])
    v_t, _, f_min, es_t_sim = ru["t(4)"]
    ax.plot(c_grid, F, color=INK, linewidth=2, label="F(c) = c + E[(L − c)⁺] / (1 − α)")
    ax.axvline(v_t, color=BLUE, linestyle="--", linewidth=1.5, label=f"argmin = 99% VaR = {v_t / 1000:.0f}k")
    ax.axhline(f_min, color=ORANGE, linestyle=":", linewidth=1.8, label=f"min = 99% ES = {f_min / 1000:.0f}k")
    ax.plot(v_t, f_min, "o", color=ORANGE, markeredgecolor=INK, markersize=9, zorder=4)
    k_axis(ax, "x")
    k_axis(ax, "y")
    ax.set_ylim(300_000, 1_000_000)
    ax.set_xlabel("threshold c (CHF)")
    ax.set_ylabel("F(c) (CHF)")
    ax.grid(True)
    legend(ax, loc="upper center", fontsize=9)
    ax.set_title("Rockafellar–Uryasev: ES is a minimum")

    panel(fig.add_subplot(gs[0, 2]), "Same VaR, different tail", [
        "Two desks, 1,000 scenarios, ten worst (CHF m):",
        "  A: 2.4, 2.0, 1.8, … , 1.1, 1.0",
        "  B: 9.0, 6.0, 4.0, … , 1.1, 1.0",
        "99% VaR (10th worst): 1.0 for both.",
        "99% ES (mean of ten): A 1.53, B 2.85.",
        "",
        "CHF 10m at 1% daily vol (normal):",
        f"  99% VaR {chf(ex1[0.99][0])},  99% ES {chf(ex1[0.99][1])}",
        f"  97.5% ES {chf(ex1[0.975][1])} ≈ 99% VaR",
        "  → Basel's switch is neutral for normal",
        f"  returns, +{ratio[4] - 1:.1%} for t(4), +{ratio[3] - 1:.0%} for t(3).",
    ], fontsize=12, spacing=0.078)

    ax = fig.add_subplot(gs[1, 0])
    ax.step(n_bonds, conc[:, 0], where="mid", color=BLUE, linewidth=1.8, label="95% VaR")
    ax.plot(n_bonds, conc[:, 1], "o-", color=ORANGE, markersize=3.5, linewidth=1.6, label="95% ES")
    ax.annotate("9 → 10 bonds:\nVaR jumps 111k → 200k", (10, conc[9, 0]), xytext=(15, 470_000),
                fontsize=9.5, color=BLUE, arrowprops=dict(arrowstyle="-|>", color=BLUE, linewidth=1))
    k_axis(ax)
    ax.set_xlabel("number of independent bonds n (CHF 1m split equally)")
    ax.set_ylabel("risk (CHF)")
    ax.set_ylim(0, 880_000)
    ax.grid(True)
    legend(ax, loc="upper right", fontsize=9.5)
    ax.set_title("4% default each: ES falls steadily, VaR does not")

    ax = fig.add_subplot(gs[1, 1])
    labels = ["Swiss\nequities", "Global\nequities", "Swiss\nbonds", "Put-\nwriting"]
    pos = np.arange(4)
    ax.bar(pos - 0.2, w_mv, width=0.36, color=BLUE, label="min variance", zorder=2)
    ax.bar(pos + 0.2, w_es, width=0.36, color=ORANGE, label="min 99% ES (linear program)", zorder=2)
    for p, a, b in zip(pos, w_mv, w_es):
        ax.text(p - 0.2, a + 0.012, f"{a:.0%}", ha="center", fontsize=9)
        ax.text(p + 0.2, b + 0.012, f"{b:.0%}", ha="center", fontsize=9)
    ax.set_xticks(pos, labels, fontsize=9.5)
    pct_axis(ax, "y", 0)
    ax.set_ylim(0, 1.3)
    ax.set_yticks(np.arange(0, 0.81, 0.2))
    ax.set_ylabel("portfolio weight")
    ax.grid(axis="y", zorder=0)
    legend(ax, loc="upper left", fontsize=9)
    ax.text(0.02, 0.8, "% of value      min var  min ES\n"
            f"annual vol      {d_mv[0]:6.1%}  {d_es[0]:6.1%}\n"
            f"daily 99% VaR   {d_mv[1]:6.2%}  {d_es[1]:6.2%}\n"
            f"daily 99% ES    {d_mv[2]:6.2%}  {d_es[2]:6.2%}",
            transform=ax.transAxes, ha="left", va="top", fontsize=8.8, family="monospace", color=INK,
            bbox=dict(facecolor=SURFACE, edgecolor="none", alpha=0.9))
    ax.set_title("A put writer: VaR misses its crash, ES does not")

    panel(fig.add_subplot(gs[1, 2]), "Reading an ES number", [
        "ES is the average loss on the worst 1 − α of",
        "days, not the worst case. ES ≥ VaR always.",
        "Subadditive: two bonds, ES 1,032k together",
        "≤ 800k + 800k alone (VaR: 1,000k vs 0 + 0).",
        "",
        "Price: it is noisier. One year of t(4) data,",
        "relative standard error of the estimate:",
        f"  99% VaR {rel_se['99% VaR']:.1%},  97.5% ES {rel_se['97.5% ES']:.0%},  99% ES {rel_se['99% ES']:.0%}",
        "ES/VaR well above 1.15 at 99% signals fat",
        "tails or jump risk (short options, credit).",
    ], fontsize=12, spacing=0.078)
    save_05(fig, name="02_expected_shortfall.png")


# ================================================================ 05/03 drawdowns
def drawdown_series(wealth):
    wealth = np.asarray(wealth, dtype=float)
    return 1 - wealth / np.maximum.accumulate(wealth)


def longest_underwater(wealth):
    longest = current = 0
    for u in drawdown_series(wealth) > 1e-12:
        current = current + 1 if u else 0
        longest = max(longest, current)
    return longest


def simulate_log_wealth(m, sigma, years, n_paths, rng, steps_per_year=TRADING_DAYS):
    dt = 1 / steps_per_year
    steps = m * dt + sigma * np.sqrt(dt) * rng.standard_normal((n_paths, years * steps_per_year))
    return np.concatenate([np.zeros((n_paths, 1)), np.cumsum(steps, axis=1)], axis=1)


def mdd_log(X):
    return (np.maximum.accumulate(X, axis=1) - X).max(axis=1)


def sheet_05_03_drawdowns():
    rng = np.random.default_rng(42)
    values = np.array([100, 110, 99, 104.5, 88, 95, 115])
    assert np.round(drawdown_series(values), 3).tolist() == [0, 0, 0.1, 0.05, 0.2, 0.136, 0]
    orders = [[0.1, 0.1, -0.1, -0.1], [0.1, -0.1, 0.1, -0.1], [-0.1, -0.1, 0.1, 0.1]]
    order_mdd = [drawdown_series(np.r_[1.0, np.cumprod(1 + np.array(o))]).max() for o in orders]
    assert [f"{v:.1%}" for v in order_mdd] == ["19.0%", "10.9%", "19.0%"]

    years = 20
    n_days = years * TRADING_DAYS
    r_assets = MU / TRADING_DAYS + multivariate_t(n_days, SIGMA / TRADING_DAYS, 4, rng)
    series = {"40/30/30 portfolio": r_assets @ W_403030, "Swiss equities": r_assets[:, 0]}
    summary = {}
    for name, r in series.items():
        wealth = np.concatenate([[1.0], np.cumprod(1 + r)])
        dd = drawdown_series(wealth)
        summary[name] = (wealth, dd, wealth[-1] ** (1 / years) - 1, longest_underwater(wealth) / TRADING_DAYS)
    assert f"{summary['40/30/30 portfolio'][1].max():.3f}" == "0.270"
    assert f"{summary['Swiss equities'][1].max():.3f}" == "0.384"
    assert f"{summary['Swiss equities'][3]:.3f}" == "6.635"

    r_eq = series["Swiss equities"]
    shuffled_mdd = np.empty(2_000)
    for k in range(len(shuffled_mdd)):
        path = np.cumprod(1 + rng.permutation(r_eq))
        shuffled_mdd[k] = drawdown_series(np.concatenate([[1.0], path])).max()
    actual_mdd = summary["Swiss equities"][1].max()
    q05, q50, q95 = np.quantile(shuffled_mdd, [0.05, 0.5, 0.95])
    assert [f"{v:.1%}" for v in (q50, q05, q95)] == ["39.3%", "28.9%", "54.1%"]

    sigma_p = np.sqrt(W_403030 @ SIGMA @ W_403030)
    mu_p = W_403030 @ MU
    cases = {"Swiss equities": (0.065, 0.16), "40/30/30 portfolio": (mu_p, sigma_p)}
    bm = {}
    for name, (mu, sigma) in cases.items():
        m = mu - sigma ** 2 / 2
        X = simulate_log_wealth(m, sigma, 50, 4_000, rng)
        lowest = X.min(axis=1)
        del X
        bm[name] = (m, sigma, {loss: np.mean(lowest <= np.log(1 - loss)) for loss in (0.2, 0.5)})
    sim_vals = [bm["Swiss equities"][2][0.2], bm["Swiss equities"][2][0.5],
                bm["40/30/30 portfolio"][2][0.2], bm["40/30/30 portfolio"][2][0.5]]
    assert np.round(sim_vals, 4).tolist() == [0.3898, 0.0542, 0.1730, 0.0045]   # pandas .round(4)
    m_eq, sigma_eq = bm["Swiss equities"][0], bm["Swiss equities"][1]

    horizons = np.array([1, 2, 3, 5, 7, 10, 15, 20, 30])
    X_long = simulate_log_wealth(m_eq, sigma_eq, horizons.max(), 4_000, rng)
    X_zero = simulate_log_wealth(0.0, sigma_eq, horizons.max(), 4_000, rng)
    med_drift, mean_zero = [], []
    for T in horizons:
        n = T * TRADING_DAYS + 1
        med_drift.append(1 - np.exp(-np.median(mdd_log(X_long[:, :n]))))
        mean_zero.append(mdd_log(X_zero[:, :n]).mean())
    del X_long, X_zero
    assert [f"{v:.3f}" for v in med_drift] == ["0.143", "0.192", "0.226", "0.270", "0.305", "0.341",
                                                "0.383", "0.416", "0.457"]
    assert f"{mean_zero[-1]:.3f}" == "1.086"

    X_A = simulate_log_wealth(m_eq, sigma_eq, 3, 4_000, rng)
    X_B = simulate_log_wealth(m_eq, sigma_eq, 15, 4_000, rng)
    mdd_A = 1 - np.exp(-mdd_log(X_A))
    mdd_B = 1 - np.exp(-mdd_log(X_B))
    del X_A, X_B
    p_a_smaller = np.mean(mdd_A < mdd_B)
    assert f"{np.median(mdd_A):.1%}" == "22.3%" and f"{np.median(mdd_B):.1%}" == "37.8%"
    assert f"{p_a_smaller:.0%}" == "89%"

    rf = 0.005
    lev = []
    for L in [1.0, 1.5, 2.0, 3.0]:
        mu_L, sigma_L = rf + L * (mu_p - rf), L * sigma_p
        m_L = mu_L - sigma_L ** 2 / 2
        X_L = simulate_log_wealth(m_L, sigma_L, 20, 2_000, rng)
        mdd_L = 1 - np.exp(-mdd_log(X_L))
        del X_L
        lev.append((L, m_L, sigma_L ** 2 / (2 * m_L), np.median(mdd_L), np.mean(mdd_L > 0.5)))
    assert np.round([row[3] for row in lev], 3).tolist() == [0.285, 0.408, 0.521, 0.687]
    assert np.round([row[4] for row in lev], 3).tolist() == [0.021, 0.197, 0.568, 0.952]

    fig = new_figure("Drawdown: the fall from the running peak, and it depends on the order of returns",
                     r"$\mathrm{DD}_t = 1 - W_t/M_t$, $M_t$ = running peak;   a loss $d$ needs a gain $d/(1-d)$;   "
                     r"drifting Brownian motion: $P(\mathrm{ever\ } x \mathrm{\ below\ start}) = e^{-2mx/\sigma^2}$, "
                     r"$x$ in log terms.")
    gs = grid(fig, top=0.84, wspace=0.3)

    ax = fig.add_subplot(gs[0, 0])
    t_years = np.arange(n_days + 1) / TRADING_DAYS
    for name, color, fill in [("Swiss equities", ORANGE, ORANGE_LIGHT), ("40/30/30 portfolio", BLUE, BLUE_LIGHT)]:
        dd = summary[name][1]
        ax.fill_between(t_years, -dd, color=fill, alpha=0.9, linewidth=0)
        ax.plot(t_years, -dd, color=color, linewidth=0.8, label=f"{name}: MDD {dd.max():.1%}")
        i = dd.argmax()
        ax.plot(t_years[i], -dd[i], "o", color=color, markeredgecolor=INK, markersize=7, zorder=4)
    pct_axis(ax, "y", 0)
    ax.set_ylim(-0.48, 0.02)
    ax.set_xlim(0, 20)
    ax.set_xlabel("years (simulated daily t(4) returns)")
    ax.set_ylabel("drawdown from running peak")
    ax.grid(True)
    legend(ax, loc="lower left", fontsize=9)
    ax.set_title("20 years under water and back, CHF 1 invested")

    ax = fig.add_subplot(gs[0, 1])
    ax.hist(shuffled_mdd, bins=60, color=BLUE_LIGHT, zorder=2, label="2,000 shuffles of the same days")
    ax.axvline(actual_mdd, color=ORANGE, linewidth=2.2, zorder=3, label=f"actual order: {actual_mdd:.1%}")
    ax.axvspan(q05, q95, color=GRID, alpha=0.6, zorder=0, label=f"5%–95%: {q05:.0%} to {q95:.0%}")
    pct_axis(ax, "x", 0)
    ax.set_xlabel("maximum drawdown, Swiss equities")
    ax.set_ylabel("count")
    ax.grid(axis="y", zorder=0)
    legend(ax, loc="upper right", fontsize=9)
    ax.set_title("Same returns, same mean and vol, any MDD")

    panel(fig.add_subplot(gs[0, 2]), "Losses need bigger gains", [
        "`loss d        10%   20%   33%   50%   75%",
        "`gain needed   11%   25%   50%  100%  300%",
        "",
        "Same four years +10, +10, −10, −10 (%),",
        "three orders, final wealth 0.980 each:",
        "`  + + − −   MDD 19.0%",
        "`  + − + −   MDD 10.9%",
        "`  − − + +   MDD 19.0%",
        "Mean, vol, VaR and ES ignore the order;",
        "the drawdown does not.",
    ], fontsize=12, spacing=0.08)

    ax = fig.add_subplot(gs[1, 0])
    d_grid = np.linspace(0.001, 0.6, 200)
    for name, color in [("Swiss equities", ORANGE), ("40/30/30 portfolio", BLUE)]:
        m, s, sims = bm[name]
        scale = s ** 2 / (2 * m)
        ax.plot(d_grid, np.exp(-(-np.log(1 - d_grid)) / scale), color=color, linewidth=2,
                label=f"{name}: formula, σ²/2m = {scale:.3f}")
        ax.plot([0.2, 0.5], [sims[0.2], sims[0.5]], "o", color=color, markeredgecolor=INK, markersize=8,
                label="simulated, 4,000 × 50 y (daily)")
        for loss in (0.2, 0.5):
            offset = (8, 4) if name == "Swiss equities" else ((8, -14) if loss == 0.2 else (-40, 6))
            label = f"{sims[loss]:.1%}" if sims[loss] > 0.01 else f"{sims[loss]:.2%}"
            ax.annotate(label, (loss, sims[loss]), xytext=offset, textcoords="offset points",
                        fontsize=9.5, color=color)
    pct_axis(ax, "x", 0)
    pct_axis(ax, "y", 0)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("fall below today's level")
    ax.set_ylabel("probability of ever falling that far")
    ax.grid(True)
    legend(ax, loc="upper right", fontsize=8.5)
    ax.set_title(r"$P = e^{-2mx/\sigma^2}$ checks out by simulation")

    ax = fig.add_subplot(gs[1, 1])
    ax.plot(horizons, med_drift, "o-", color=ORANGE, linewidth=2, label="median MDD, Swiss equities")
    ax.plot([3, 15], [np.median(mdd_A), np.median(mdd_B)], "s", color=INK, markersize=8,
            label="managers A (3 y) and B (15 y)")
    ax.annotate(f"A: {np.median(mdd_A):.1%}", (3, np.median(mdd_A)), xytext=(10, -14),
                textcoords="offset points", fontsize=10)
    ax.annotate(f"B: {np.median(mdd_B):.1%}", (15, np.median(mdd_B)), xytext=(8, -16),
                textcoords="offset points", fontsize=10)
    ax.text(14, 0.12, f"identical strategy:\nA shows the smaller MDD\nin {p_a_smaller:.0%} of cases",
            fontsize=10, color=INK2)
    pct_axis(ax, "y", 0)
    ax.set_ylim(0, 0.5)
    ax.set_xlabel("track-record length (years)")
    ax.set_ylabel("maximum drawdown")
    ax.grid(True)
    legend(ax, loc="upper left", fontsize=9)
    ax.set_title("Longer records contain deeper drawdowns")

    panel(fig.add_subplot(gs[1, 2]), "Reading a drawdown number", [
        "MDD is the worst that did happen on one path,",
        "not the worst that can happen.",
        "Compare MDDs only over equal record lengths.",
        "",
        "Leverage on 40/30/30, financed at 0.5%:",
        "`  L    σ²/2m   median 20 y MDD   P(MDD > 50%)",
    ] + [f"`  {L:.1f}  {scale:5.2f}       {med:5.1%}            {p50:4.0%}"
         for L, _, scale, med, p50 in lev] + [
        "Log drift rises to 3×, drawdowns far faster.",
    ], fontsize=12, spacing=0.078)
    save_05(fig, name="03_drawdowns.png")


# ================================================================ 05/04 risk contributions
def vol_contributions(w, Sigma):
    w = np.asarray(w, dtype=float)
    sigma = np.sqrt(w @ Sigma @ w)
    marginal = Sigma @ w / sigma
    return sigma, marginal, w * marginal


def sheet_05_04_risk_contributions():
    rng = np.random.default_rng(42)
    rf = 0.005
    Sigma_6040 = np.array([[0.16 ** 2, 0.1 * 0.16 * 0.05], [0.1 * 0.16 * 0.05, 0.05 ** 2]])
    s6040, _, rc6040 = vol_contributions([0.6, 0.4], Sigma_6040)
    assert f"{s6040:.2%}" == "10.00%" and f"{rc6040[0] / s6040:.4f}" == "0.9408"

    w = W_403030
    sigma_p, marginal, rc = vol_contributions(w, SIGMA)
    standalone = w * VOLS
    assert f"{sigma_p:.2%}" == "11.11%" and [f"{v:.4f}" for v in rc / sigma_p] == ["0.5515", "0.4225", "0.0260"]
    w_move = w + 0.30 * np.array([1, 0, -1])
    exact_30 = np.sqrt(w_move @ SIGMA @ w_move)
    linear_30 = sigma_p + 0.30 * (marginal[0] - marginal[2])
    assert f"{exact_30:.3%}" == "15.583%" and f"{linear_30:.3%}" == "15.412%"

    ratio_w = (MU - rf) / marginal
    sharpe_w = (w @ MU - rf) / sigma_p
    w_T = np.linalg.solve(SIGMA, MU - rf)
    w_T /= w_T.sum()
    s_T, marginal_T, _ = vol_contributions(w_T, SIGMA)
    ratio_T = (MU - rf) / marginal_T
    assert [f"{v:.3f}" for v in ratio_w] == ["0.392", "0.416", "1.557"]
    assert f"{sharpe_w:.3f}" == "0.432" and np.allclose(ratio_T, (w_T @ MU - rf) / s_T)

    names_h = ASSETS + ["Short index future"]
    vols_h = np.append(VOLS, 0.16)
    corr_h = np.eye(4)
    corr_h[:3, :3] = CORR
    corr_h[3, :3] = corr_h[:3, 3] = [0.95, 0.85, 0.05]
    Sigma_h = np.diag(vols_h) @ corr_h @ np.diag(vols_h)
    w_h = np.array([0.4, 0.3, 0.3, -0.15])
    s_h, _, rc_h = vol_contributions(w_h, Sigma_h)
    assert f"{s_h:.2%}" == "8.88%" and [f"{v:.4f}" for v in rc_h] == ["0.0602", "0.0470", "0.0034", "-0.0219"]

    value, n_scen, p_crash, crash = 10_000_000, 500_000, 0.005, -0.06
    R3 = MU / TRADING_DAYS + multivariate_t(n_scen, SIGMA / TRADING_DAYS, 4, rng)
    crash_day = R3[:, 0] <= np.quantile(R3[:, 0], p_crash)
    put_r = (0.04 / TRADING_DAYS - p_crash * crash + 0.003 * rng.standard_normal(n_scen) + crash * crash_day)
    R = np.column_stack([R3, put_r])
    w4 = np.array([0.35, 0.25, 0.30, 0.10])
    pos_loss = -value * R * w4
    port_loss = pos_loss.sum(axis=1)
    k = int(round(0.01 * n_scen))
    tail = np.argsort(port_loss)[-k:]
    rc_es, es_total = pos_loss[tail].mean(axis=0), port_loss[tail].mean()
    assert f"{es_total:,.0f}" == "250,591"
    sigma4, _, rc_vol4 = vol_contributions(w4, np.cov(R, rowvar=False))
    share_vol4, share_es4 = rc_vol4 / sigma4, rc_es / es_total
    assert round(share_vol4[3], 2) == 0.03 and round(share_es4[3], 2) == 0.12

    portfolios = {"60/40\n(30/30/40)": np.array([0.3, 0.3, 0.4]), "40/30/30": w,
                  "equal\nweight": np.full(3, 1 / 3), "tangency": w_T}

    fig = new_figure("Euler allocation: risk contributions add up to the total; capital weights do not",
                     r"$\rho(w) = \sum_i w_i\,\partial\rho/\partial w_i$ for any risk measure with "
                     r"$\rho(\lambda w) = \lambda\rho(w)$.   Volatility: "
                     r"$\mathrm{RC}_i = w_i(\Sigma w)_i/\sigma$;   ES: average loss of position $i$ "
                     r"on the portfolio's worst days.")
    gs = grid(fig, top=0.84, wspace=0.3)

    ax = fig.add_subplot(gs[0, 0])
    colors = [ORANGE, BLUE, AQUA]
    for j, (name, wp) in enumerate(portfolios.items()):
        s_j, _, rc_j = vol_contributions(wp, SIGMA)
        for vals, offset, alpha_ in [(wp, -0.19, 0.4), (rc_j / s_j, 0.19, 1.0)]:
            bottom = 0.0
            for i in range(3):
                ax.bar(j + offset, vals[i], bottom=bottom, width=0.34, color=colors[i], alpha=alpha_,
                       label=ASSETS[i] if (j == 0 and alpha_ == 1.0) else None, zorder=2)
                bottom += vals[i]
        ax.text(j - 0.19, 1.02, "capital", ha="center", fontsize=8.5, color=INK2)
        ax.text(j + 0.19, 1.02, "risk", ha="center", fontsize=8.5, color=INK)
    ax.set_xticks(np.arange(4), list(portfolios), fontsize=9.5)
    ax.set_ylim(0, 1.1)
    pct_axis(ax, "y", 0)
    ax.set_ylabel("share")
    legend(ax, loc="lower center", fontsize=8.5, ncol=3, bbox_to_anchor=(0.5, -0.3))
    ax.set_title("Capital (light) vs share of volatility (dark)")

    ax = fig.add_subplot(gs[0, 1])
    w_eq = np.linspace(0, 1, 201)
    eq_share = np.array([vol_contributions([we, 1 - we], Sigma_6040)[2][0] /
                         vol_contributions([we, 1 - we], Sigma_6040)[0] for we in w_eq])
    w_parity = 0.05 / (0.16 + 0.05)
    ax.plot(w_eq, eq_share, color=ORANGE, linewidth=2.2, label="equity share of risk")
    ax.plot(w_eq, w_eq, color=MUTED, linestyle=":", linewidth=1.6, label="equity share of capital")
    ax.axhline(0.5, color=INK2, linewidth=0.8)
    ax.plot(w_parity, 0.5, "o", color=INK, markersize=7)
    ax.annotate(f"equal risk at {w_parity:.0%} equities", (w_parity, 0.5), xytext=(12, -20),
                textcoords="offset points", fontsize=10)
    ax.plot(0.6, eq_share[120], "o", color=ORANGE, markeredgecolor=INK, markersize=8)
    ax.annotate(f"60/40: {eq_share[120]:.0%} of the risk", (0.6, eq_share[120]), xytext=(0.48, 0.68),
                fontsize=10, arrowprops=dict(arrowstyle="-|>", color=INK2, linewidth=1))
    pct_axis(ax, "x", 0)
    pct_axis(ax, "y", 0)
    ax.set_xlabel("equity weight (rest in bonds)")
    ax.set_ylabel("share")
    ax.grid(True)
    legend(ax, loc="lower right", fontsize=9)
    ax.set_title("Equities 16%, bonds 5% vol, correlation 0.1")

    panel(fig.add_subplot(gs[0, 2]), "40/30/30: annual volatility 11.11%", [
        "`                 wᵢσᵢ alone    RCᵢ   share",
    ] + [f"`{n:16s}  {sa:6.2%}  {c:6.2%}  {c / sigma_p:6.1%}"
         for n, sa, c in zip(ASSETS, standalone, rc)] + [
        f"`total             {standalone.sum():6.2%}  {rc.sum():6.2%}    100%",
        "",
        "RCᵢ = wᵢ σᵢ ρ(i, portfolio) ≤ wᵢ σᵢ: bonds keep",
        "only 0.29 of their 1.50 points, being nearly",
        "uncorrelated with an equity-heavy portfolio.",
        "Proof: d/dλ of ρ(λw) = λρ(w) at λ = 1.",
    ], fontsize=12, spacing=0.08)

    ax = fig.add_subplot(gs[1, 0])
    pos = np.arange(4)
    ax.bar(pos, rc_h, color=[ORANGE, BLUE, AQUA, MUTED], width=0.6, zorder=2)
    ax.bar(pos, w_h * vols_h, color="none", edgecolor=INK2, linestyle="--", linewidth=1.2, width=0.6,
           zorder=3, label="stand-alone wᵢσᵢ")
    for p, v, sa in zip(pos, rc_h, w_h * vols_h):
        y = max(v, sa) + 0.002 if v >= 0 else min(v, sa) - 0.002
        ax.text(p, y, f"RC {v:+.2%}".replace("-", "−"), ha="center", va="bottom" if v >= 0 else "top", fontsize=10)
    ax.axhline(0, color=INK2, linewidth=1)
    ax.set_xticks(pos, ["Swiss\nequities", "Global\nequities", "Swiss\nbonds", "short index\nfuture −15%"],
                  fontsize=9.5)
    pct_axis(ax, "y", 0)
    ax.set_ylim(-0.035, 0.08)
    ax.set_ylabel("contribution to annual volatility")
    ax.grid(axis="y", zorder=0)
    legend(ax, loc="upper right", fontsize=9)
    ax.set_title(f"A hedge: negative RC, σ {sigma_p:.2%} → {s_h:.2%}")

    ax = fig.add_subplot(gs[1, 1])
    width = 0.27
    for k_, (vals, label, color) in enumerate([(w4, "capital", MUTED), (share_vol4, "volatility", BLUE),
                                               (share_es4, "99% ES (simulated)", ORANGE)]):
        ax.bar(pos + (k_ - 1) * width, vals, width=width - 0.02, color=color, label=label, zorder=2)
    for k_, vals in enumerate([w4, share_vol4, share_es4]):
        ax.text(3 + (k_ - 1) * width, vals[3] + 0.01, f"{vals[3]:.0%}", ha="center", fontsize=9.5)
    ax.set_xticks(pos, ["Swiss\nequities", "Global\nequities", "Swiss\nbonds", "Put-\nwriting"], fontsize=9.5)
    pct_axis(ax, "y", 0)
    ax.set_ylim(0, 0.62)
    ax.set_ylabel("share of total")
    ax.grid(axis="y", zorder=0)
    legend(ax, loc="upper right", fontsize=9)
    ax.set_title("Put writer: 3% of volatility, 12% of ES")

    panel(fig.add_subplot(gs[1, 2]), "Using marginal risk", [
        "Excess return per unit of marginal risk,",
        "(μᵢ − r_f) / MRᵢ, with r_f = 0.5%:",
        f"  40/30/30:  {ratio_w[0]:.2f}  {ratio_w[1]:.2f}  {ratio_w[2]:.2f}   (Sharpe {sharpe_w:.2f})",
        f"  tangency:  {ratio_T[0]:.2f}  {ratio_T[1]:.2f}  {ratio_T[2]:.2f}   (all equal Sharpe)",
        "→ tilt toward the asset with the higher ratio.",
        "",
        "Contributions are marginal: moving 30 points",
        f"bonds → Swiss equities gives σ {exact_30:.2%},",
        f"not the linear {linear_30:.2%}. Recompute big trades.",
        "Negative RC = hedge, not a losing position.",
        f"35/25/30/10 book: 99% ES {chf(es_total)} a day.",
    ], fontsize=12, spacing=0.08)
    save_05(fig, name="04_risk_contributions_and_euler_allocation.png")


# ================================================================ 06/01 noisy mean
def sheet_06_01_noisy_mean():
    rng = np.random.default_rng(42)
    sigma = 0.16
    m_log = 0.065 - sigma ** 2 / 2
    years, n_days, n_paths = 10, 10 * TRADING_DAYS, 5_000
    mu_d, sigma_d = m_log / TRADING_DAYS, sigma / np.sqrt(TRADING_DAYS)

    def daily_log_returns(n_p, n_d, df=None):
        if df is None:
            z = rng.standard_normal((n_p, n_d))
        else:
            z = rng.standard_t(df, size=(n_p, n_d)) / np.sqrt(df / (df - 2))
        return mu_d + sigma_d * z

    R_norm = daily_log_returns(n_paths, n_days)
    R_t4 = daily_log_returns(n_paths, n_days, df=4)
    mean_norm = R_norm.mean(axis=1) * TRADING_DAYS
    mean_t4 = R_t4.mean(axis=1) * TRADING_DAYS
    assert f"{mean_norm.std():.4f}" == "0.0505" and f"{mean_t4.std():.4f}" == "0.0503"
    assert f"{(mean_norm < 0).mean():.4f}" == "0.1486"
    del R_t4

    freq = {}
    for label, k, per_year in [("daily", 1, 252), ("monthly", 21, 12), ("annual", 252, 1)]:
        agg = R_norm.reshape(n_paths, -1, k).sum(axis=2)
        freq[label] = (agg.shape[1], (agg.mean(axis=1) * per_year).std(),
                       (agg.std(axis=1, ddof=1) * np.sqrt(per_year)).std())
    # the notebook's (unprinted) table, checked against its text: 3.76% annual, 0.22% daily, 5.05% mean
    assert f"{freq['annual'][2]:.2%}" == "3.76%" and f"{freq['daily'][2]:.2%}" == "0.22%"
    assert all(f"{freq[k][1]:.2%}" == "5.05%" for k in freq)

    n_obs = 5
    annual_R = R_norm[:, :n_obs * TRADING_DAYS].reshape(n_paths, n_obs, TRADING_DAYS).sum(axis=2)
    mu_hat = annual_R.mean(axis=1)
    se_hat = annual_R.std(axis=1, ddof=1) / np.sqrt(n_obs)
    t_crit = stats.t.ppf(0.975, df=n_obs - 1)
    cover_z = np.mean(np.abs(mu_hat - m_log) <= 1.96 * se_hat)
    cover_t = np.mean(np.abs(mu_hat - m_log) <= t_crit * se_hat)
    assert f"{cover_z:.1%}" == "87.5%" and f"{cover_t:.1%}" == "94.5%"
    del R_norm

    R_long = daily_log_returns(1, 50 * TRADING_DAYS)[0]
    t_years = np.arange(1, R_long.size + 1) / TRADING_DAYS
    running = np.cumsum(R_long) / t_years
    assert [f"{running[y * TRADING_DAYS - 1]:.2%}" for y in (1, 5, 10, 20, 50)] == \
        ["-16.16%", "2.32%", "-1.11%", "4.67%", "1.50%"]

    se10 = sigma / np.sqrt(10)
    fig = new_figure("A mean return is known only to ±σ/√T: years of data set the precision",
                     r"$\mathrm{SE}(\hat\mu) = \frac{\sigma/\sqrt{m}}{\sqrt{mT}}\cdot m = \frac{\sigma}{\sqrt{T}}$:"
                     r" the frequency $m$ cancels.   $\mathrm{SE}(\hat\sigma) \approx \sigma/\sqrt{2mT}$ does not."
                     r"   Swiss equities: $\sigma$ = 16%, log mean $m$ = 5.22% a year.")
    gs = grid(fig, top=0.84, wspace=0.3)

    ax = fig.add_subplot(gs[0, 0])
    bins = np.linspace(-0.15, 0.25, 61)
    ax.hist(mean_norm, bins=bins, density=True, color=BLUE_LIGHT, zorder=2, label="normal daily returns")
    ax.hist(mean_t4, bins=bins, density=True, histtype="step", color=ORANGE, linewidth=1.6, zorder=3,
            label="t(4) daily returns")
    x = np.linspace(-0.15, 0.25, 400)
    ax.plot(x, stats.norm.pdf(x, m_log, se10), color=INK, linestyle="--", linewidth=1.4, zorder=4,
            label=f"N(m, (σ/√T)²), SE {se10:.2%}")
    ax.axvline(m_log, color=INK, linewidth=0.9)
    ax.axvline(0, color=MUTED, linewidth=0.9, linestyle=":")
    ax.text(-0.145, 6.2, f"{(mean_norm < 0).mean():.1%} of\nhistories\nshow a\nnegative\nmean",
            fontsize=10, color=INK2, va="top")
    pct_axis(ax, "x", 0)
    ax.set_xlabel("estimated annual mean log return")
    ax.set_ylabel("density")
    ax.grid(True, zorder=0)
    legend(ax, loc="upper right", fontsize=8.5)
    ax.set_title("5,000 ten-year histories of daily data")

    ax = fig.add_subplot(gs[0, 1])
    labels = list(freq)
    pos = np.arange(3)
    se_mean = [freq[l][1] for l in labels]
    se_vol = [freq[l][2] for l in labels]
    ax.bar(pos - 0.2, se_mean, width=0.36, color=BLUE, label="SE of the annual mean", zorder=2)
    ax.bar(pos + 0.2, se_vol, width=0.36, color=ORANGE, label="SE of the annual volatility", zorder=2)
    for p, a, b in zip(pos, se_mean, se_vol):
        ax.text(p - 0.2, a + 0.0008, f"{a:.2%}", ha="center", fontsize=9.5)
        ax.text(p + 0.2, b + 0.0008, f"{b:.2%}", ha="center", fontsize=9.5)
    ax.set_xticks(pos, [f"{l}\n(n = {freq[l][0]:,})" for l in labels])
    pct_axis(ax, "y", 0)
    ax.set_ylim(0, 0.072)
    ax.set_ylabel("standard error (annual, decimal)")
    ax.grid(axis="y", zorder=0)
    legend(ax, loc="upper center", fontsize=9, ncol=2)
    ax.set_title("Same 10 years: mean as noisy at every frequency")

    panel(fig.add_subplot(gs[0, 2]), "The numbers for Swiss equities", [
        "10 years: SE = 16%/√10 = 5.06 points a year;",
        "  95% CI around 6.5%: −3.4% to 16.4%.",
        "",
        "Years for a target SE: T = (σ / SE)²",
        "  SE 2%: 64 y,  SE 1%: 256 y",
        "  Swiss bonds (5% vol), SE 1%: 25 y",
        "",
        "t-statistic = SR·√T, so t = 2 needs (2/SR)² y:",
        "  SR 0.375 (equities): 28.4 y,  SR 0.25: 64 y",
        "",
        "Log mean = (ln P_T − ln P_0)/T: only the first",
        "and last price matter.",
    ], fontsize=12, spacing=0.072)

    ax = fig.add_subplot(gs[1, 0])
    T_grid = np.arange(1, 101)
    for name, s, c in [("Swiss bonds, 5% vol", 0.05, AQUA), ("Swiss equities, 16% vol", 0.16, ORANGE)]:
        ax.plot(T_grid, s / np.sqrt(T_grid), color=c, linewidth=2.2, label=name)
    for level in (0.01, 0.02):
        ax.axhline(level, color=MUTED, linewidth=0.8, linestyle=":")
    ax.plot(64, 0.02, "o", color=ORANGE, markeredgecolor=INK, markersize=8)
    ax.annotate("64 years for SE 2%", (64, 0.02), xytext=(4, 9), textcoords="offset points", fontsize=10)
    ax.plot(25, 0.01, "o", color=AQUA, markeredgecolor=INK, markersize=8)
    ax.annotate("25 years for SE 1%", (25, 0.01), xytext=(5, -16), textcoords="offset points", fontsize=10)
    pct_axis(ax, "y", 0)
    ax.set_ylim(0, 0.12)
    ax.set_xlabel("years of data T")
    ax.set_ylabel("SE of the annual mean")
    ax.grid(True)
    legend(ax, loc="upper right", fontsize=9.5)
    ax.set_title("Halving the error takes four times the years")

    ax = fig.add_subplot(gs[1, 1])
    show = t_years >= 0.25
    band = 1.96 * sigma / np.sqrt(t_years[show])
    ax.fill_between(t_years[show], m_log - band, m_log + band, color=BLUE_LIGHT, alpha=0.55,
                    label="true m ± 1.96 σ/√t")
    ax.plot(t_years[show], running[show], color=BLUE, linewidth=1.1, label="running estimate, one history")
    ax.axhline(m_log, color=INK, linewidth=1, label=f"true m = {m_log:.2%}")
    for y in (10, 50):
        v = running[y * TRADING_DAYS - 1]
        ax.plot(y, v, "o", color=ORANGE, markeredgecolor=INK, markersize=7, zorder=4)
        ax.annotate(f"{y} y: {v:.1%}", (y, v), xytext=(-20, -22), textcoords="offset points", fontsize=10)
    ax.set_ylim(-0.4, 0.5)
    pct_axis(ax, "y", 0)
    ax.set_xlabel("years of data")
    ax.set_ylabel("annual mean log return")
    ax.grid(True)
    legend(ax, loc="upper right", fontsize=9)
    ax.set_title("50 years of one history: still ±4.4 points")

    panel(fig.add_subplot(gs[1, 2]), "Reading a track record", [
        "“10-year average 8%” means 8% ± 10 points",
        "(95%) for an equity fund: mostly noise.",
        "A 3-year record at 15% vol: SE 8.7% a year.",
        "",
        f"Daily data sharpens volatility (SE {freq['annual'][2]:.2%} →",
        f"{freq['daily'][2]:.2%}), never the mean ({freq['daily'][1]:.2%} throughout).",
        "",
        "Fat-tailed daily returns: CLT still works.",
        "Few points: 5 annual returns, ±1.96 SE covers",
        f"{cover_z:.1%}; the t₄ quantile {t_crit:.2f} gives {cover_t:.1%}.",
    ], fontsize=12, spacing=0.08)
    save_06(fig, name="01_how_noisy_is_a_mean_return.png")
    return freq


# ================================================================ 06/02 Sharpe CI
def sharpe(x, periods_per_year):
    return x.mean(axis=-1) / x.std(axis=-1, ddof=1) * np.sqrt(periods_per_year)


def sharpe_se(sr_ann, years, m, skew=0.0, kurt=3.0):
    sr_p = sr_ann / np.sqrt(m)
    var_p = (1 + 0.5 * sr_p ** 2 - skew * sr_p + (kurt - 3) / 4 * sr_p ** 2) / (m * years)
    return np.sqrt(var_p * m)


def sharpe_diff_se(sr1, sr2, rho, years, m):
    s1, s2 = sr1 / np.sqrt(m), sr2 / np.sqrt(m)
    var_p = (2 * (1 - rho) + 0.5 * (s1 ** 2 + s2 ** 2 - 2 * s1 * s2 * rho ** 2)) / (m * years)
    return np.sqrt(var_p * m)


def sheet_06_02_sharpe_ci():
    rng = np.random.default_rng(42)
    rf_m = 0.005 / 12
    assert f"{sharpe_se(0.375, 10, 12):.3f}" == "0.317" and f"{sharpe_se(1.0, 3, 12):.3f}" == "0.589"
    assert f"{sharpe_se(1.0, 3, 12, -2, 10):.3f}" == "0.767"
    sr_se, sr_ge = 0.06 / 0.16, 0.065 / 0.17
    assert f"{sharpe_diff_se(sr_se, sr_ge, 0.8, 20, 12):.3f}" == "0.142"

    n_paths, years, sr_true = 5_000, 10, 0.375
    X = 0.06 / 12 + 0.16 / np.sqrt(12) * rng.standard_normal((n_paths, years * 12))
    sr_hat = sharpe(X, 12)
    se_formula = sharpe_se(sr_true, years, 12)
    cover = np.mean(np.abs(sr_hat - sr_true) <= 1.96 * sharpe_se(sr_hat, years, 12))
    assert f"{sr_hat.std():.3f}" == "0.316" and f"{cover:.1%}" == "95.1%"
    assert f"{np.mean(sr_hat < 0):.1%}" == "11.7%"

    a, s, J, p = 0.014, 0.02, 0.15, 0.02
    k1 = a - p * J - rf_m
    k2 = s ** 2 + J ** 2 * p * (1 - p)
    k3 = -J ** 3 * p * (1 - p) * (1 - 2 * p)
    k4 = J ** 4 * p * (1 - p) * (1 - 6 * p * (1 - p))
    pw_skew, pw_kurt = k3 / k2 ** 1.5, 3 + k4 / k2 ** 2
    pw_sr = k1 / np.sqrt(k2) * np.sqrt(12)
    assert f"{pw_skew:.2f}" == "-2.60" and f"{pw_kurt:.1f}" == "15.4" and f"{pw_sr:.2f}" == "1.26"

    def put_writer(n_p, n_months):
        crash = rng.random((n_p, n_months)) < p
        return a + s * rng.standard_normal((n_p, n_months)) - J * crash - rf_m, crash.any(axis=1)

    pw = {}
    for T in (3, 10):
        PW, had_crash = put_writer(n_paths, T * 12)
        sr_pw = sharpe(PW, 12)
        pw[T] = (PW, had_crash, sr_pw, np.mean(np.abs(sr_pw - pw_sr) <= 1.96 * sharpe_se(sr_pw, T, 12)))
    PW3, crash3, sr_pw3, cover3 = pw[3]
    assert f"{sr_pw3.std():.3f}" == "0.973" and f"{cover3:.3f}" == "0.762"
    assert f"{np.median(sr_pw3[~crash3]):.3f}" == "2.400"
    assert f"{sharpe_se(pw_sr, 3, 12):.3f}" == "0.596"
    assert f"{sharpe_se(pw_sr, 3, 12, pw_skew, pw_kurt):.3f}" == "0.900"

    def bootstrap_sharpe(x, n_boot):
        idx = rng.integers(0, x.size, size=(n_boot, x.size))
        return sharpe(x[idx], 12)

    boot_normal = bootstrap_sharpe(X[0], 5_000)
    calm = PW3[np.flatnonzero(~crash3)[0]]
    boot_calm = bootstrap_sharpe(calm, 5_000)
    sr_c = sharpe(calm, 12)
    ci_calm = np.quantile(boot_calm, [0.025, 0.975])
    assert f"{sr_c:.2f}" == "3.04" and [f"{v:.2f}" for v in ci_calm] == ["1.85", "4.75"]
    assert [f"{v:.2f}" for v in np.quantile(boot_normal, [0.025, 0.975])] == ["-0.41", "0.86"]

    corr = 0.8
    L = np.linalg.cholesky(np.array([[1, corr], [corr, 1]]))
    Z = rng.standard_normal((n_paths, 20 * 12, 2)) @ L.T
    diff = sharpe(0.06 / 12 + 0.16 / np.sqrt(12) * Z[..., 0], 12) - \
        sharpe(0.065 / 12 + 0.17 / np.sqrt(12) * Z[..., 1], 12)
    assert f"{diff.std():.3f}" == "0.143" and f"{np.mean(diff > 0):.1%}" == "48.5%"

    X_norm3 = k1 + np.sqrt(k2) * rng.standard_normal((n_paths, 36))
    sr_norm3 = sharpe(X_norm3, 12)

    fig = new_figure("A Sharpe ratio has a standard error of about 1/√T, with T in years",
                     r"Delta method (Lo 2002): $\mathrm{Var}(\widehat{\mathrm{SR}}) \approx "
                     r"(1 + \frac{1}{2}\mathrm{SR}^2)/n$ per period, so annualized "
                     r"$\mathrm{SE} = \sqrt{(1 + \mathrm{SR}^2_{ann}/2m)/T} \approx 1/\sqrt{T}$.   "
                     r"Excess returns over $r_f$ = 0.5%.")
    gs = grid(fig, top=0.84, wspace=0.3)

    ax = fig.add_subplot(gs[0, 0])
    ax.hist(sr_hat, bins=60, density=True, color=BLUE_LIGHT, zorder=2, label="5,000 histories, 10 y monthly")
    x = np.linspace(-1, 1.8, 400)
    ax.plot(x, stats.norm.pdf(x, sr_true, se_formula), color=INK, linestyle="--", linewidth=1.5, zorder=3,
            label=f"N(0.375, {se_formula:.3f}²) from the formula")
    ax.axvline(sr_true, color=INK, linewidth=0.9)
    ax.axvline(0, color=ORANGE, linewidth=1.2, linestyle=":")
    ax.text(-0.95, 1.05, f"{np.mean(sr_hat < 0):.1%} of histories\nshow SR < 0", fontsize=10, color=ORANGE)
    ax.set_xlabel("estimated annual Sharpe ratio")
    ax.set_ylabel("density")
    ax.set_ylim(0, 1.6)
    ax.grid(True, zorder=0)
    legend(ax, loc="upper right", fontsize=8.5)
    ax.set_title("Swiss equities, true SR 0.375: SE 0.317")

    ax = fig.add_subplot(gs[0, 1])
    T_grid = np.linspace(1, 40, 200)
    for sr, c in [(0.375, BLUE), (0.5, ORANGE), (1.0, AQUA)]:
        se = sharpe_se(sr, T_grid, 12)
        ax.fill_between(T_grid, sr - 1.96 * se, sr + 1.96 * se, color=c, alpha=0.12)
        ax.plot(T_grid, sr - 1.96 * se, color=c, linewidth=2, label=f"SR {sr}: excludes 0 after {(1.96 / sr) ** 2:.1f} y")
        ax.plot(T_grid, sr + 1.96 * se, color=c, linewidth=0.9, linestyle="--")
        ax.plot((1.96 / sr) ** 2, 0, "o", color=c, markeredgecolor=INK, markersize=7, zorder=4)
    ax.axhline(0, color=INK, linewidth=0.9)
    ax.set_ylim(-2, 3)
    ax.set_xlabel("years of data T (monthly returns)")
    ax.set_ylabel("annual Sharpe ratio")
    ax.grid(True)
    legend(ax, loc="lower right", fontsize=9)
    ax.set_title("95% band: lower bound reaches 0 at (1.96/SR)² years")

    panel(fig.add_subplot(gs[0, 2]), "Worked numbers (annual SR)", [
        "SR 0.375, 10 y monthly: SE 0.317,",
        "  95% CI −0.25 to 1.00",
        "SR 1.0, 3 y monthly: SE 0.589,",
        "  95% CI −0.15 to 2.15: zero skill not ruled out",
        "",
        "Skew −2, kurtosis 10 per month (Mertens):",
        r"  $+\,\gamma_3$ and $\gamma_4$ terms → SE 0.589 → 0.767",
        "",
        "Two funds, ρ = 0.8, 20 y: SE of the difference",
        "  0.142 (0.317 if uncorrelated). Swiss vs",
        f"  global equities: Swiss ranks higher in {np.mean(diff > 0):.1%}.",
    ], fontsize=12, spacing=0.076)

    ax = fig.add_subplot(gs[1, 0])
    bins = np.linspace(-3, 6, 91)
    ax.hist(sr_norm3, bins=bins, density=True, histtype="step", color=BLUE, linewidth=1.8,
            label="normal, same mean and vol")
    ax.hist(sr_pw3, bins=bins, density=True, color=ORANGE_LIGHT, zorder=0, label="put writer (−15%, p = 2%/month)")
    ax.axvline(pw_sr, color=INK, linewidth=1.2, label=f"true SR {pw_sr:.2f}")
    ax.axvline(np.median(sr_pw3[~crash3]), color=ORANGE, linestyle="--", linewidth=1.5,
               label=f"median without a crash {np.median(sr_pw3[~crash3]):.2f}")
    ax.set_ylim(0, 0.9)
    ax.set_xlabel("estimated annual Sharpe ratio, 3 years monthly")
    ax.set_ylabel("density")
    ax.grid(True)
    legend(ax, loc="upper left", fontsize=8.3)
    ax.set_title(f"Rare crashes: empirical SE {sr_pw3.std():.2f}, formula 0.60")

    ax = fig.add_subplot(gs[1, 1])
    ax.hist(boot_calm, bins=60, color=BLUE_LIGHT, zorder=2, label="5,000 bootstrap resamples")
    ax.axvspan(*ci_calm, color=GRID, alpha=0.6, zorder=0, label=f"bootstrap 95% CI {ci_calm[0]:.2f} to {ci_calm[1]:.2f}")
    ax.axvline(sr_c, color=INK, linewidth=1.2, zorder=3, label=f"sample SR {sr_c:.2f}")
    ax.axvline(pw_sr, color=ORANGE, linewidth=2.2, zorder=3, label=f"true SR {pw_sr:.2f}")
    ax.set_xlabel("annual Sharpe ratio")
    ax.set_ylabel("count")
    ax.grid(axis="y", zorder=0)
    legend(ax, loc="upper right", fontsize=8.5)
    ax.set_title("A calm 3-year history: the bootstrap misses")

    panel(fig.add_subplot(gs[1, 2]), "Reading a Sharpe ratio", [
        "Quote it with its interval: “0.8 (95% CI 0.0",
        "to 1.6, 6 years of monthly data)”.",
        "Daily data does not help: SE ≈ 1/√years.",
        "",
        f"Put writer (skew {pw_skew:.1f}, kurtosis {pw_kurt:.1f}/month):".replace("-", "−"),
        f"  3-year intervals cover {cover3:.0%}, not 95%.",
        "  Histories without a crash (48%) show a",
        f"  median SR of {np.median(sr_pw3[~crash3]):.1f}, twice the true {pw_sr:.2f}.",
        "Neither formula nor bootstrap can see a",
        "crash the sample does not contain.",
    ], fontsize=12, spacing=0.08)
    save_06(fig, name="02_confidence_interval_for_a_sharpe_ratio.png")


# ================================================================ 06/03 alpha test
def sheet_06_03_alpha_test():
    rng = np.random.default_rng(42)
    z_95 = stats.norm.ppf(0.95)

    def active_returns(alpha_ann, te_ann, years, n_funds=None):
        shape = (years * 12,) if n_funds is None else (n_funds, years * 12)
        return alpha_ann / 12 + te_ann / np.sqrt(12) * rng.standard_normal(shape)

    def alpha_t_test(a):
        n = a.shape[-1]
        t = a.mean(axis=-1) / (a.std(axis=-1, ddof=1) / np.sqrt(n))
        return t, stats.t.sf(t, df=n - 1)

    a = active_returns(0.02, 0.04, 5)
    t_obs, p_obs = alpha_t_test(a)
    assert f"{t_obs:.3f}" == "2.067" and f"{p_obs:.3f}" == "0.022"
    t_ex1 = 0.5 * np.sqrt(5)
    p_ex1 = stats.t.sf(t_ex1, 59)
    assert f"{p_ex1:.3f}" == "0.134"

    t0, p0 = alpha_t_test(active_returns(0.0, 0.04, 5, 10_000))
    t1, p1 = alpha_t_test(active_returns(0.02, 0.04, 5, 10_000))
    assert f"{np.mean(p0 < 0.05):.1%}" == "4.5%" and f"{np.mean(p1 < 0.05):.1%}" == "29.7%"

    def power(ir, years):
        return 1 - stats.norm.cdf(z_95 - ir * np.sqrt(years))

    def years_for_power(ir):
        return ((stats.norm.ppf(0.95) + stats.norm.ppf(0.8)) / ir) ** 2

    assert f"{years_for_power(0.5):.2f}" == "24.73" and f"{power(0.5, 3):.2f}" == "0.22"

    n_funds = 1_000
    skilled = np.zeros(n_funds, dtype=bool)
    skilled[:100] = True
    alpha_true = np.where(skilled, 0.02, 0.0)
    A = alpha_true[:, None] / 12 + 0.04 / np.sqrt(12) * rng.standard_normal((n_funds, 120))
    t_u, p_u = alpha_t_test(A)
    screens = {}
    for name, reject in [("p < 5%", p_u < 0.05), ("t > 3", t_u > 3), ("Bonferroni", p_u < 0.05 / n_funds)]:
        screens[name] = (int(np.sum(reject & skilled)), int(np.sum(reject & ~skilled)))
    assert screens == {"p < 5%": (57, 46), "t > 3": (10, 4), "Bonferroni": (1, 0)}

    alpha_1, alpha_2 = A[:, :60].mean(axis=1) * 12, A[:, 60:].mean(axis=1) * 12
    decile = pd.qcut(alpha_1, 10, labels=False) + 1
    persist = pd.DataFrame({"d": decile, "a1": alpha_1, "a2": alpha_2, "true": alpha_true,
                            "skilled": skilled}).groupby("d").mean()
    top = persist.loc[10]
    assert f"{top['a1']:.1%}" == "3.7%" and f"{top['a2']:.1%}" == "1.0%" and f"{top['true']:.1%}" == "0.8%"
    assert f"{top['skilled']:.0%}" == "40%" and f"{persist.loc[1, 'a1']:.1%}" == "-2.9%"

    power_ex4 = power(0.5, 10)
    post = 0.1 * power_ex4 / (0.1 * power_ex4 + 0.9 * 0.05)
    assert f"{power_ex4:.4f}" == "0.4746" and f"{post:.0%}" == "51%"

    fig = new_figure("Is the alpha real? t ≈ IR·√T, and most track records are too short to tell",
                     r"$t = \bar a/(\hat s/\sqrt{n}) \approx \mathrm{IR}\sqrt{T}$;   power "
                     r"$= 1 - \Phi(1.645 - \mathrm{IR}\sqrt{T})$;   "
                     r"$P(\mathrm{skilled} \mid \mathrm{significant}) = \frac{\pi\,\mathrm{power}}"
                     r"{\pi\,\mathrm{power} + (1-\pi)\,0.05}$.   Active returns vs benchmark, monthly.")
    gs = grid(fig, top=0.84, wspace=0.3)

    ax = fig.add_subplot(gs[0, 0])
    x = np.linspace(-4, 4.5, 400)
    ax.plot(x, stats.t.pdf(x, 59), color=INK, linewidth=1.8, label="t if alpha = 0 (t₅₉)")
    xs = x[x >= z_95]
    ax.fill_between(xs, stats.t.pdf(xs, 59), color=BLUE_LIGHT, alpha=0.8, label="rejection region, 5% one-sided")
    xs = x[x >= t_ex1]
    ax.fill_between(xs, stats.t.pdf(xs, 59), color=ORANGE, alpha=0.45, label=f"p-value {p_ex1:.3f} at t = {t_ex1:.2f}")
    ax.plot(x, stats.norm.pdf(x, t_ex1), color=AQUA, linestyle="--", linewidth=1.8,
            label=f"t if IR = 0.5: power {power(0.5, 5):.0%}")
    ax.set_ylim(0, 0.55)
    ax.set_xlabel("t-statistic")
    ax.set_ylabel("density")
    ax.grid(True)
    legend(ax, loc="upper left", fontsize=8.5)
    ax.set_title("Alpha 2%, TE 4% (IR 0.5), 5 years")

    ax = fig.add_subplot(gs[0, 1])
    T_grid = np.linspace(0.5, 100, 400)
    for ir, c in [(0.25, BLUE), (0.5, ORANGE), (1.0, AQUA)]:
        ax.plot(T_grid, power(ir, T_grid), color=c, linewidth=2.2,
                label=f"IR {ir}: 80% power after {years_for_power(ir):.1f} y")
        ax.plot(years_for_power(ir), 0.8, "o", color=c, markeredgecolor=INK, markersize=7)
    ax.axhline(0.8, color=MUTED, linewidth=0.8, linestyle=":")
    ax.axhline(0.05, color=MUTED, linewidth=0.8, linestyle=":")
    pct_axis(ax, "y", 0)
    ax.set_ylim(0, 1)
    ax.set_xlabel("years of data")
    ax.set_ylabel("probability of detecting skill")
    ax.grid(True)
    legend(ax, loc="lower right", fontsize=9)
    ax.set_title("Power of the 5% one-sided test")

    panel(fig.add_subplot(gs[0, 2]), "One fund, IR 0.5 (alpha 2%, TE 4%)", [
        f"5 years:  t = 0.5·√5 = {t_ex1:.2f},  p = {p_ex1:.2f}",
        "  a no-skill manager does this 1 time in 7.5",
        f"20 years: t = 2.24, p = {stats.t.sf(0.5 * np.sqrt(20), 239):.3f}: significant",
        "",
        f"Power: {power(0.5, 3):.0%} after 3 y, {power(0.5, 5):.0%} after 5 y,",
        f"  {power(0.5, 10):.0%} after 10 y; 80% needs {years_for_power(0.5):.1f} years.",
        "",
        f"One simulated 5-year record: t = {t_obs:.2f}, p = {p_obs:.3f}",
        "(realized alpha 2.9%, TE 3.1%): lucky, and",
        "usually not repeated in the next five years.",
    ], fontsize=12, spacing=0.08)

    ax = fig.add_subplot(gs[1, 0])
    bins = np.linspace(-4, 7, 56)
    ax.hist(t_u[~skilled], bins=bins, color=BLUE_LIGHT, label="no skill (900)", zorder=2)
    ax.hist(t_u[skilled], bins=bins, histtype="step", color=ORANGE, linewidth=2, label="skilled, IR 0.5 (100)",
            zorder=3)
    for thr, lab, y, ha, dx in [(z_95, "t > 1.645", 88, "right", -0.08), (3, "t > 3", 50, "left", 0.08)]:
        ax.axvline(thr, color=INK, linewidth=1, linestyle=":")
        ax.text(thr + dx, y, lab, fontsize=9.5, color=INK2, ha=ha)
    ax.set_ylim(0, 118)
    ax.set_xlabel("t-statistic, 10 years of monthly data")
    ax.set_ylabel("number of funds")
    ax.grid(axis="y", zorder=0)
    legend(ax, loc="upper right", fontsize=9)
    ax.set_title("1,000 funds, 10% skilled: who passes?")

    ax = fig.add_subplot(gs[1, 1])
    pos = np.arange(1, 11)
    ax.bar(pos - 0.2, persist["a1"], width=0.38, color=BLUE, label="first 5 y (ranking period)", zorder=2)
    ax.bar(pos + 0.2, persist["a2"], width=0.38, color=ORANGE, label="next 5 y", zorder=2)
    ax.plot(pos, persist["true"], "D", color=INK, markersize=5, label="average true alpha", zorder=3)
    ax.axhline(0, color=INK2, linewidth=0.8)
    ax.set_xticks(pos)
    pct_axis(ax, "y", 0)
    ax.set_xlabel("decile of first-period alpha")
    ax.set_ylabel("annual alpha")
    ax.grid(axis="y", zorder=0)
    legend(ax, loc="upper left", fontsize=9)
    ax.set_title("Regression to the mean: top decile 3.7% → 1.0%")

    tp, fp = screens["p < 5%"]
    panel(fig.add_subplot(gs[1, 2]), "Screening many funds", [
        "`screen        passes  skilled  lucky",
    ] + [f"`{n:12s}  {s + f:6d}  {s:7d}  {f:5d}" for n, (s, f) in screens.items()] + [
        f"Only {tp / (tp + fp):.0%} of the 5% screen are skilled (theory:",
        f"{post:.0%}); 43 of the 100 skilled funds are missed.",
        "",
        "p = 0.03 is not a 97% chance of skill; it is",
        "P(data this good | no skill). Not significant",
        "≠ no skill when power is low.",
    ], fontsize=12, spacing=0.08)
    save_06(fig, name="03_is_this_funds_alpha_real.png")


# ================================================================ 06/04 means vs covariances
def sheet_06_04_means_vs_covariances():
    rng = np.random.default_rng(42)
    rf = 0.005
    Sigma = np.outer(VOLS, VOLS) * CORR

    def simulate(n_paths, n_obs, ppy, df=None):
        L = np.linalg.cholesky(Sigma / ppy)
        z = rng.standard_normal((n_paths, n_obs, 3))
        if df is not None:
            w = rng.chisquare(df, size=(n_paths, n_obs, 1)) / df
            z = z / np.sqrt(w) / np.sqrt(df / (df - 2))
        return MU / ppy + z @ L.T

    def estimates(R, ppy):
        m = R.mean(axis=1) * ppy
        s = R.std(axis=1, ddof=1) * np.sqrt(ppy)
        X = R - R.mean(axis=1, keepdims=True)
        C = np.einsum("pti,ptj->pij", X, X) / (R.shape[1] - 1)
        d = np.sqrt(np.einsum("pii->pi", C))
        rho = C / (d[:, :, None] * d[:, None, :])
        return m, s, rho[:, [0, 0, 1], [1, 2, 2]]

    n_paths, years = 5_000, 10
    R_m = simulate(n_paths, years * 12, 12)
    m_hat, s_hat, rho_hat = estimates(R_m, 12)
    rel_mean = m_hat.std(axis=0) / MU
    rel_vol = s_hat.std(axis=0) / VOLS
    assert [f"{v:.4f}" for v in rel_mean] == ["0.7757", "0.7697", "0.7699"]
    assert [f"{v:.4f}" for v in rel_vol] == ["0.0644", "0.0636", "0.0658"]
    assert [f"{v:.4f}" for v in rho_hat.std(axis=0)] == ["0.0338", "0.0918", "0.0926"]

    R_d = simulate(1_000, years * TRADING_DAYS, TRADING_DAYS)
    m_d, s_d, rho_d = estimates(R_d, TRADING_DAYS)
    del R_d
    R_t = simulate(n_paths, years * 12, 12, df=6)
    m_t, s_t, rho_t = estimates(R_t, 12)
    del R_t
    assert [f"{v:.4f}" for v in (s_d[:, 0].std(), rho_d[:, 0].std(), s_t[:, 0].std(), rho_t[:, 0].std())] == \
        ["0.0022", "0.0070", "0.0151", "0.0450"]

    def scaled_tangency(mu_in, Sigma_in, target_vol=0.10):
        w = np.linalg.solve(Sigma_in, mu_in - rf)
        return w * target_vol / np.sqrt(w @ Sigma_in @ w)

    def true_sharpe(w):
        return (w @ (MU - rf)) / np.sqrt(w @ Sigma @ w)

    sr_max = np.sqrt((MU - rf) @ np.linalg.solve(Sigma, MU - rf))
    w_opt = scaled_tangency(MU, Sigma)
    W = {"estimated mu": [], "estimated Sigma": [], "both estimated": []}
    for p in range(2_000):
        S_hat = np.cov(R_m[p], rowvar=False) * 12
        W["estimated mu"].append(scaled_tangency(m_hat[p], Sigma))
        W["estimated Sigma"].append(scaled_tangency(MU, S_hat))
        W["both estimated"].append(scaled_tangency(m_hat[p], S_hat))
    W = {k: np.array(v) for k, v in W.items()}
    share = {k: np.mean([true_sharpe(x) for x in w]) / sr_max for k, w in W.items()}
    neg = {k: np.mean(np.array([true_sharpe(x) for x in w]) < 0) for k, w in W.items()}
    assert f"{sr_max:.3f}" == "0.490" and [f"{share[k]:.3f}" for k in W] == ["0.666", "0.991", "0.659"]
    assert f"{neg['estimated mu']:.3f}" == "0.056"

    N, vol_each = 50, 0.20
    Sigma_N = np.eye(N) * vol_each ** 2

    def eig_and_gmv(n_obs):
        X = vol_each / np.sqrt(12) * rng.standard_normal((n_obs, N))
        S = np.cov(X, rowvar=False) * 12
        eig = np.sort(np.linalg.eigvalsh(S))[::-1]
        w = np.linalg.solve(S, np.ones(N))
        w /= w.sum()
        return eig, np.sqrt(w @ S @ w), np.sqrt(w @ Sigma_N @ w)

    eig_60, in_60, true_60 = eig_and_gmv(60)
    eig_600, in_600, true_600 = eig_and_gmv(600)
    assert [f"{v:.2%}" for v in (in_60, true_60, in_600, true_600)] == ["1.65%", "6.82%", "2.66%", "2.91%"]
    true_gmv = vol_each / np.sqrt(N)

    fig = new_figure("Means are hard, covariances are easier",
                     r"$\mathrm{SE}(\hat\mu) = \sigma/\sqrt{T}$ whatever the frequency;   "
                     r"$\mathrm{SE}(\hat\sigma) \approx \sigma/\sqrt{2mT}$;   "
                     r"$\mathrm{SE}(\hat\rho) \approx (1-\rho^2)/\sqrt{n}$.   "
                     r"Risk can be measured from history, expected returns mostly cannot.")
    gs = grid(fig, top=0.84, wspace=0.3)

    ax = fig.add_subplot(gs[0, 0])
    pos = np.arange(3)
    ax.bar(pos - 0.2, rel_mean, width=0.36, color=ORANGE, label="mean", zorder=2)
    ax.bar(pos + 0.2, rel_vol, width=0.36, color=BLUE, label="volatility", zorder=2)
    for p, a, b in zip(pos, rel_mean, rel_vol):
        ax.text(p - 0.2, a + 0.015, f"{a:.0%}", ha="center", fontsize=10)
        ax.text(p + 0.2, b + 0.015, f"{b:.1%}", ha="center", fontsize=10)
    ax.set_xticks(pos, ["Swiss equities\nμ 6.5%, σ 16%", "Global equities\nμ 7%, σ 17%",
                        "Swiss bonds\nμ 2%, σ 5%"], fontsize=9.5)
    pct_axis(ax, "y", 0)
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("SE / true value")
    ax.grid(axis="y", zorder=0)
    legend(ax, loc="upper center", fontsize=9.5, ncol=2)
    ax.set_title("10 years monthly, 5,000 histories: relative SE")

    ax = fig.add_subplot(gs[0, 1])
    T_grid = np.linspace(1, 50, 200)
    ax.plot(T_grid, 0.16 / np.sqrt(T_grid), color=ORANGE, linewidth=2.2, label="mean (any frequency)")
    ax.plot(T_grid, 0.16 / np.sqrt(24 * T_grid), color=BLUE, linewidth=2.2, label="volatility, monthly data")
    ax.plot(T_grid, 0.16 / np.sqrt(504 * T_grid), color=BLUE, linewidth=2.2, linestyle="--",
            label="volatility, daily data")
    ax.axhline(0.01, color=MUTED, linewidth=0.9, linestyle=":")
    ax.text(48, 0.0108, "SE 1 point", ha="right", fontsize=9.5, color=INK2)
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.1%}"))
    ax.set_xlabel("years of data")
    ax.set_ylabel("standard error (annual, log scale)")
    ax.grid(True, which="major")
    legend(ax, loc="center right", fontsize=9)
    ax.set_title("Swiss equities: 256 y vs 10.7 y vs 0.5 y")

    panel(fig.add_subplot(gs[0, 2]), "Swiss equities, 10 years monthly", [
        "SE mean: 16%/√10 = 5.06 points, 78% of 6.5%",
        "SE vol: 16%/√240 = 1.03 points, 6.5% of 16%",
        "SE corr: 0.033 at ρ = 0.8, 0.090 at ρ = 0.1",
        "",
        "`simulated SE   monthly   daily   t(6)",
        f"`volatility      {s_hat[:, 0].std():6.2%}  {s_d[:, 0].std():6.2%}  {s_t[:, 0].std():5.2%}",
        f"`corr (eq/eq)    {rho_hat[:, 0].std():6.3f}  {rho_d[:, 0].std():6.3f}  {rho_t[:, 0].std():5.3f}",
        "",
        "More frequent data: second moments only.",
        "Fat tails (kurtosis 6) widen them by ~1.5.",
    ], fontsize=12, spacing=0.076)

    ax = fig.add_subplot(gs[1, 0])
    for k, c in [("estimated mu", ORANGE), ("estimated Sigma", BLUE)]:
        label = "estimated μ, true Σ" if k == "estimated mu" else "true μ, estimated Σ"
        ax.scatter(W[k][:500, 0], W[k][:500, 2], s=7, alpha=0.45, color=c,
                   label=f"{label}: {share[k]:.0%} of max SR")
    ax.plot(w_opt[0], w_opt[2], "*", color=INK, markersize=16, label="true optimum", zorder=4)
    ax.set_xlim(-1.5, 1.5)
    ax.set_ylim(-1.5, 2.5)
    pct_axis(ax, "x", 0)
    pct_axis(ax, "y", 0)
    ax.set_xlabel("weight in Swiss equities")
    ax.set_ylabel("weight in Swiss bonds")
    ax.grid(True)
    legend(ax, loc="lower left", fontsize=8.5)
    ax.set_title("Tangency weights at 10% vol, 500 histories")

    ax = fig.add_subplot(gs[1, 1])
    rank = np.arange(1, N + 1)
    ax.plot(rank, eig_60, "o-", color=ORANGE, markersize=3.5, linewidth=1.6, label="sample, n = 60 months")
    ax.plot(rank, eig_600, "o-", color=BLUE, markersize=3.5, linewidth=1.6, label="sample, n = 600 months")
    ax.axhline(vol_each ** 2, color=INK, linewidth=1.3, label="true: all 0.04")
    ax.set_xlabel("eigenvalue rank")
    ax.set_ylabel("eigenvalue (annual variance)")
    ax.grid(True)
    legend(ax, loc="upper right", fontsize=9)
    ax.set_title("50 uncorrelated assets: spread from noise")

    panel(fig.add_subplot(gs[1, 2]), "What it does to portfolios", [
        f"Max Sharpe ratio 0.49. Tangency built from",
        f"  estimated μ: {share['estimated mu']:.0%} of it, SR < 0 in {neg['estimated mu']:.1%}",
        f"  estimated Σ: {share['estimated Sigma']:.0%} of it",
        "Weight std about 5× larger when μ is estimated.",
        "",
        "Many assets: 50 × 50 matrix from 60 months,",
        f"min-variance portfolio: in-sample vol {in_60:.2%},",
        f"  true vol {true_60:.2%} (true optimum {true_gmv:.2%}).",
        f"  From 600 months: {in_600:.2%} vs {true_600:.2%}.",
        "Optimizers exploit too-small eigenvalues.",
    ], fontsize=12, spacing=0.08)
    save_06(fig, name="04_means_are_hard_covariances_are_easier.png")


if __name__ == "__main__":
    sheet_05_01_value_at_risk()
    sheet_05_02_expected_shortfall()
    sheet_05_03_drawdowns()
    sheet_05_04_risk_contributions()
    sheet_06_01_noisy_mean()
    sheet_06_02_sharpe_ci()
    sheet_06_03_alpha_test()
    sheet_06_04_means_vs_covariances()
