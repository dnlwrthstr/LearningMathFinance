#!/usr/bin/env python3
"""Concept sheets for modules 00 (returns and compounding) and 01 (fixed income math).

One page per notebook that summarizes its central idea and its finance reading. Every number is
computed here from the same prices, cash flows, curve parameters and random seeds the notebook uses
(same rng draws in the same order), and is checked against the notebook's printed outputs with asserts.
Images are written to modules/<module>/img/<notebook stem>.png.

Run from anywhere:  python scripts/make_modules_00_01_concept_images.py
"""
from functools import partial

import matplotlib.dates as mdates
from matplotlib.ticker import FuncFormatter
import numpy as np
import pandas as pd

import re

from viz_style import (REPO, SURFACE, INK, INK2, MUTED, BLUE, BLUE_LIGHT, ORANGE, AQUA, GRID,
                       new_figure, grid)
from viz_style import panel as _panel
from viz_style import save as _save

MOD00 = REPO / "modules" / "00_returns_and_compounding"
MOD01 = REPO / "modules" / "01_fixed_income_math"
save00 = partial(_save, folder=MOD00 / "img")
save01 = partial(_save, folder=MOD01 / "img")

ORANGE_LIGHT = "#f8c9b3"
AQUA_LIGHT = "#a9e3cd"


# ================================================================ helpers
def minus(text):
    """Typographic minus for negative numbers in plain text (a hyphen before a digit)."""
    return re.sub(r"(?<![\w.])-(?=[\d.])", "−", text)


def panel(ax, heading, lines, **kw):
    """viz_style.panel with typographic minus signs in the plain-text lines."""
    _panel(ax, heading, [line if line.startswith("`") else minus(line) for line in lines], **kw)


def style_axes(ax, title, xlabel, ylabel, legend_loc="best", legend_size=9.5, grid_which="major"):
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(True, which=grid_which)
    if legend_loc is not None:
        ax.legend(loc=legend_loc, fontsize=legend_size, framealpha=0.92, frameon=True,
                  facecolor=SURFACE, edgecolor="none")


def close(a, b, tol):
    return abs(a - b) <= tol


def bond_cash_flows(coupon, years, face=100.0):
    cf = np.full(years, coupon * face)
    cf[-1] += face
    return cf


def bond_price(y, coupon, years, face=100.0):
    t = np.arange(1, years + 1)
    return np.sum(bond_cash_flows(coupon, years, face) / (1 + y) ** t)


def bond_price_slope(y, coupon, years, face=100.0):
    t = np.arange(1, years + 1)
    return -np.sum(t * bond_cash_flows(coupon, years, face) / (1 + y) ** (t + 1))


def cf_price(cf, y):
    t = np.arange(1, len(cf) + 1)
    return np.sum(cf / (1 + y) ** t)


def cf_derivative(cf, y, k):
    """k-th derivative of the price of cash flows cf (at t = 1, 2, ...) with respect to y."""
    t = np.arange(1, len(cf) + 1)
    rising = np.ones_like(t, dtype=float)
    for j in range(k):
        rising *= t + j
    return (-1) ** k * np.sum(rising * cf / (1 + y) ** (t + k))


def taylor_change(cf, y, dy, order):
    total, fact = 0.0, 1.0
    for k in range(1, order + 1):
        fact *= k
        total += cf_derivative(cf, y, k) / fact * dy ** k
    return total / cf_price(cf, y)


def analytics(cash_flows, y):
    cf = np.asarray(cash_flows, dtype=float)
    t = np.arange(1, len(cf) + 1)
    pv = cf / (1 + y) ** t
    price = pv.sum()
    w = pv / price
    d_mac = np.sum(t * w)
    d_mod = d_mac / (1 + y)
    conv = np.sum(t * (t + 1) * w) / (1 + y) ** 2
    return {"price": price, "d_mac": d_mac, "d_mod": d_mod, "dv01": d_mod * price * 1e-4, "conv": conv}


# ================================================================ module 00, notebook 01
def sheet_00_01_simple_vs_log_returns():
    rng = np.random.default_rng(42)
    dates = pd.bdate_range("2015-01-01", "2024-12-31")
    years = 10
    n_days = len(dates) - 1
    periods_per_year = n_days / years
    vol = np.array([0.18, 0.30])
    mu_log = np.array([0.06, 0.06])
    corr = np.array([[1.0, 0.5], [0.5, 1.0]])
    cov_daily = np.outer(vol, vol) * corr / periods_per_year
    log_r = rng.multivariate_normal(mu_log / periods_per_year, cov_daily, size=n_days)
    prices = 100 * np.exp(np.vstack([np.zeros(2), np.cumsum(log_r, axis=0)]))
    prices = pd.DataFrame(prices, index=dates, columns=["Stock A", "Stock B"])
    r = prices.pct_change().dropna()
    log_r = np.log(prices).diff().dropna()
    assert [round(v, 2) for v in prices.iloc[-1]] == [73.23, 71.39]

    total = prices.iloc[-1] / prices.iloc[0] - 1
    sum_simple = r.sum()
    assert [round(v, 4) for v in total] == [-0.2677, -0.2861]
    assert [round(v, 4) for v in sum_simple] == [-0.1451, 0.1008]
    gap = sum_simple - log_r.sum()
    assert [round(v, 4) for v in gap] == [0.1665, 0.4379]

    w = np.array([0.6, 0.4])

    def portfolio_gap(freq):
        p = pd.concat([prices.iloc[[0]], prices.resample(freq).last()]) if freq != "D" else prices
        r_f = p.pct_change().dropna()
        lr_f = np.log(p).diff().dropna()
        r_p = r_f @ w
        err = np.log1p(r_p) - lr_f @ w
        return err.mean(), err.max(), r_p.abs().mean()

    gaps = {name: portfolio_gap(f) for name, f in [("daily", "D"), ("monthly", "ME"), ("annual", "YE")]}
    assert [round(gaps[k][0], 4) for k in gaps] == [0.0000, 0.0006, 0.0036]
    assert [round(gaps[k][1], 4) for k in gaps] == [0.0003, 0.0058, 0.0136]

    annual = pd.concat([prices.iloc[[0]], prices.resample("YE").last()])
    r_annual = annual.pct_change().dropna()
    A = r_annual.mean()
    G = (1 + r_annual).prod() ** (1 / len(r_annual)) - 1
    half_var = r_annual.std(ddof=0) ** 2 / 2
    assert [round(v, 4) for v in A] == [-0.0048, 0.0155] and [round(v, 4) for v in G] == [-0.0307, -0.0331]
    assert [round(v, 4) for v in A - G] == [0.0259, 0.0487] and [round(v, 4) for v in half_var] == [0.0243, 0.0409]

    # cell 25: volatility drag, continuing the same rng
    vols = np.linspace(0, 0.5, 6)
    A_true, n_paths, n_years = 0.07, 4000, 30
    medians = {}
    for s in vols:
        s_log = np.sqrt(np.log(1 + s ** 2 / (1 + A_true) ** 2))
        m_log = np.log(1 + A_true) - s_log ** 2 / 2
        growth = np.exp(rng.normal(m_log, s_log, size=(n_paths, n_years)))
        medians[s] = np.median(np.cumprod(growth, axis=1), axis=0)
    # Matches the notebook's figure (a fresh run reproduces it byte for byte); note its markdown text
    # says "near CHF 0.35" for 50% volatility, while the computed median is 0.41.
    assert round(medians[0.0][-1], 1) == 7.6 and round(medians[0.4][-1], 2) == 1.04
    assert round(medians[0.5][-1], 2) == 0.41

    # worked examples
    assert round(np.log(0.5) + np.log(1.5), 3) == -0.288 and round(np.sqrt(0.75) - 1, 3) == -0.134
    ex2_true, ex2_wrong = np.log(0.98), 0.6 * np.log(1.1) + 0.4 * np.log(0.8)
    assert round(ex2_true, 4) == -0.0202 and round(ex2_wrong, 4) == -0.0321

    fig = new_figure("Log returns add over time, simple returns add across assets",
                     r"$\ell = \ln(1+r) \approx r - r^2/2$.   Over time: $1+R = \prod(1+r_t)$, i.e. $\ell = \sum \ell_t$."
                     r"   Across assets: $r_p = \sum w_i r_i$.   Growth: $G \approx A - \sigma^2/2$")
    gs = grid(fig, top=0.84, wspace=0.3)

    ax = fig.add_subplot(gs[0, 0])
    x = np.linspace(-0.6, 0.6, 400)
    ax.plot(x * 100, x * 100, color=BLUE, linewidth=2.2, label="simple return r")
    ax.plot(x * 100, np.log1p(x) * 100, color=ORANGE, linewidth=2.2, label="log return ln(1 + r)")
    ax.plot(x * 100, (x - x ** 2 / 2) * 100, color=INK2, linestyle="--", linewidth=1.4, label="r − r²/2")
    for rr in (-0.5, 0.5):
        ax.plot([rr * 100, rr * 100], [np.log1p(rr) * 100, rr * 100], color=AQUA, linewidth=2.6)
    ax.text(-58, 50, f"−50%: ℓ = {np.log(0.5) * 100:.1f}%, gap {(-0.5 - np.log(0.5)) * 100:.1f} pts".replace("-", "−"),
            fontsize=9.5, color=AQUA)
    ax.text(-58, 38, f"+50%: ℓ = {np.log(1.5) * 100:.1f}%, gap {(0.5 - np.log(1.5)) * 100:.1f} pts",
            fontsize=9.5, color=AQUA)
    ax.set_ylim(-95, 65)
    style_axes(ax, "Log return lies below simple return", "simple return (%)", "return (%)",
               legend_loc="lower right", legend_size=9)

    ax = fig.add_subplot(gs[0, 1])
    wealth_true = prices["Stock B"] / 100
    wealth_simple = 1 + r["Stock B"].cumsum()
    wealth_log = np.exp(log_r["Stock B"].cumsum())
    ax.plot(wealth_true.index, wealth_true, color=BLUE_LIGHT, linewidth=4,
            label=f"actual wealth: {total['Stock B']:+.1%}".replace("-", "−"))
    ax.plot(wealth_log.index, wealth_log, color=BLUE, linewidth=1.1, label="exp(Σℓ): exact, same line")
    ax.plot(wealth_simple.index, wealth_simple, color=ORANGE, linewidth=1.1,
            label=f"1 + Σr: {sum_simple['Stock B']:+.1%}, wrong sign")
    ax.xaxis.set_major_locator(mdates.YearLocator(2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.set_ylim(0.15, 1.55)
    style_axes(ax, "Stock B, 10 years daily: CHF 1 grows to …", "date", "CHF per CHF 1 invested",
               legend_loc="upper left", legend_size=9)

    panel(fig.add_subplot(gs[0, 2]), "Which return adds where", [
        "Prices CHF 100 → 50 → 75:",
        "  simple −50%, +50%: mean 0, yet total −25%",
        f"  log {np.log(0.5):.3f} + {np.log(1.5):.3f} = {np.log(0.75):.3f} = ln 0.75 ✓".replace("-", "−"),
        "",
        "CHF 600 at +10%, CHF 400 at −20% (60/40):",
        "  r_p = 0.6·0.10 + 0.4·(−0.20) = −2.0% ✓",
        f"  weighted log return {ex2_wrong:.4f} vs true {ex2_true:.4f}".replace("-", "−"),
        "",
        "Gap ℓ vs r (sum of 2,608 daily returns):",
        f"  Σr − Σℓ = {gap['Stock A']:.3f} (A), {gap['Stock B']:.3f} (B)",
        f"  ≈ ½σ²·10 y = {0.5 * 0.18 ** 2 * 10:.3f}, {0.5 * 0.30 ** 2 * 10:.3f}",
    ], spacing=0.077, fontsize=11.5)

    ax = fig.add_subplot(gs[1, 0])
    pos = np.arange(3)
    width = 0.38
    mean_err = [gaps[k][0] * 100 for k in gaps]
    max_err = [gaps[k][1] * 100 for k in gaps]
    ax.bar(pos - width / 2, mean_err, width=width - 0.04, color=BLUE, label="mean error", zorder=2)
    ax.bar(pos + width / 2, max_err, width=width - 0.04, color=ORANGE, label="max error", zorder=2)
    for p, m1, m2 in zip(pos, mean_err, max_err):
        ax.text(p - width / 2, m1 + 0.02, f"{m1:.2f}", ha="center", fontsize=9.5)
        ax.text(p + width / 2, m2 + 0.02, f"{m2:.2f}", ha="center", fontsize=9.5)
    ax.set_xticks(pos, [f"{k}\n|r_p| ≈ {gaps[k][2]:.1%}" for k in gaps])
    ax.set_ylim(0, 1.6)
    ax.grid(axis="y", zorder=0)
    ax.set_title("60/40 portfolio: ln(1 + r_p) − Σ wᵢℓᵢ")
    ax.set_ylabel("error (percentage points)")
    ax.legend(loc="upper left", fontsize=9.5)

    ax = fig.add_subplot(gs[1, 1])
    yrs = np.arange(1, n_years + 1)
    shades = [INK2, AQUA, BLUE, "#1c5cab", ORANGE, "#c4481a"]
    for s, color in zip(vols, shades):
        ax.plot(yrs, medians[s], color=color, linewidth=2, label=f"{s:.0%}: {medians[s][-1]:.2f}")
    ax.set_yscale("log")
    ax.set_yticks([0.25, 0.5, 1, 2, 4, 8, 16], ["0.25", "0.5", "1", "2", "4", "8", "16"])
    ax.set_ylim(0.25, 30)
    ax.axhline(1, color=MUTED, linewidth=0.8)
    style_axes(ax, "Same 7% arithmetic mean, median wealth", "years",
               "median CHF per CHF 1 (log)", legend_loc="upper left", legend_size=8.5, grid_which="major")
    ax.legend(loc="upper left", fontsize=8.5, ncol=2, frameon=False, title="annual vol: CHF after 30 y",
              title_fontsize=9)

    panel(fig.add_subplot(gs[1, 2]), "Finance reading", [
        "Annual returns of the two stocks (10 years):",
        f"  A: arithmetic {A['Stock A']:+.2%}, geometric {G['Stock A']:+.2%}".replace("-", "−"),
        f"  B: arithmetic {A['Stock B']:+.2%}, geometric {G['Stock B']:+.2%}".replace("-", "−"),
        f"  A − G = {(A - G)['Stock A']:.2%}, {(A - G)['Stock B']:.2%}",
        f"  σ²/2  = {half_var['Stock A']:.2%}, {half_var['Stock B']:.2%}: the volatility drag",
        "",
        "Misreading: \"B averaged +1.6% a year, so it",
        "made money.\" A CHF 100 position fell to",
        f"CHF {prices['Stock B'].iloc[-1]:.2f}. Reports must link returns",
        "geometrically; volatility drag decides",
        "the median investor's outcome.",
    ], spacing=0.077, fontsize=11.5)
    save00(fig, name="01_simple_vs_log_returns.png")


# ================================================================ module 00, notebook 02
def sheet_00_02_continuous_compounding():
    principal, rate = 10_000, 0.03
    rows = {}
    for name, m in [("annual", 1), ("semi-annual", 2), ("quarterly", 4), ("monthly", 12), ("daily", 365)]:
        factor = (1 + rate / m) ** m
        rows[name] = (m, principal * factor, principal * (np.exp(rate) - factor),
                      principal * np.exp(rate) * rate ** 2 / (2 * m))
    assert [round(rows[k][2], 4) for k in rows] == [4.5453, 2.2953, 1.1534, 0.3858, 0.0127]
    assert round(rows["annual"][3], 4) == 4.6370 and round(principal * np.exp(rate), 2) == 10304.55

    def to_continuous(q, m):
        return m * np.log1p(q / m)

    quotes = {"mortgage\n2.4% monthly": (0.024, 12), "bond 3%\nsemi-annual": (0.03, 2),
              "deposit\n1.5% annual": (0.015, 1), "credit card\n12% monthly": (0.12, 12)}
    eff = {k: (1 + q / m) ** m - 1 for k, (q, m) in quotes.items()}
    cont = {k: to_continuous(q, m) for k, (q, m) in quotes.items()}
    assert [round(v, 6) for v in eff.values()] == [0.024266, 0.030225, 0.015, 0.126825]
    assert [round(v, 6) for v in cont.values()] == [0.023976, 0.029777, 0.014889, 0.119404]

    rates = np.linspace(0.005, 0.25, 200)
    exact_annual = np.log(2) / np.log1p(rates)
    rel72 = 72 / (100 * rates) / exact_annual - 1
    rel693 = 69.3 / (100 * rates) / exact_annual - 1
    r_exact72 = rates[np.argmin(np.abs(rel72))]
    max72 = np.max(np.abs(rel72)[(rates >= 0.01) & (rates <= 0.20)])
    assert f"{r_exact72:.2%}" == "7.89%" and f"{max72:.1%}" == "5.3%"

    neg_cont, neg_annual = 1e6 * np.exp(-0.0075 * 7), 1e6 * 0.9925 ** 7
    assert round(neg_cont) == 948854 and round(neg_annual) == 948667

    fig = new_figure(r"Compounding more often converges to $e^{rt}$: the gain shrinks like 1/m",
                     r"$a_m = (1 + r/m)^m \to e^r$,   shortfall $e^r - a_m \approx e^r\,r^2/(2m)$.   "
                     r"Same growth, same rate: $1 + r_{\rm eff} = (1 + r_m/m)^m = e^{r_c}$")
    gs = grid(fig, top=0.84, wspace=0.3)

    ax = fig.add_subplot(gs[0, 0])
    r_hi, horizon = 0.25, 3
    t = np.linspace(0, horizon, 2000)
    for m, color in [(1, ORANGE), (4, AQUA), (12, BLUE)]:
        steps = np.floor(t * m) / m
        ax.step(t, (1 + r_hi / m) ** (steps * m), where="post", color=color, linewidth=1.8,
                label=f"m = {m}: CHF {(1 + r_hi / m) ** (m * horizon):.3f}")
    ax.plot(t, np.exp(r_hi * t), color=INK, linewidth=2.2, label=f"continuous: CHF {np.exp(r_hi * horizon):.3f}")
    style_axes(ax, "CHF 1 at a nominal 25% for 3 years", "years", "value (CHF)", legend_loc="upper left",
               legend_size=9)

    ax = fig.add_subplot(gs[0, 1])
    ms = np.logspace(0, 6, 60)
    for rr, color in [(0.03, BLUE), (0.10, AQUA), (0.30, ORANGE)]:
        a_m = (1 + rr / ms) ** ms
        ax.loglog(ms, np.exp(rr) - a_m, color=color, linewidth=2.2, label=f"r = {rr:.0%}")
        ax.loglog(ms, np.exp(rr) * rr ** 2 / (2 * ms), color=INK, linestyle=":", linewidth=1)
    ax.plot([], [], color=INK, linestyle=":", linewidth=1, label="eʳ r² / (2m)")
    for m, lab in [(1, "annual"), (12, "monthly"), (365, "daily")]:
        ax.axvline(m, color=GRID, linewidth=1, zorder=0)
        ax.text(m * 1.15, 3e-7, lab, fontsize=9, color=INK2, rotation=90, va="bottom")
    style_axes(ax, "Shortfall to continuous: slope −1", "compounding periods per year m",
               "shortfall per CHF 1 after 1 year", legend_loc="upper right", legend_size=9, grid_which="major")

    panel(fig.add_subplot(gs[0, 2]), "CHF 10,000 at 3% for one year", [
        "`m          end value   short   e^r r²/2m`",
        *[f"`{k:<11}{v[1]:>10,.2f}{v[2]:>8.2f}{v[3]:>9.2f}`" for k, v in rows.items()],
        f"`{'continuous':<11}{principal * np.exp(rate):>10,.2f}{0:>8.2f}`",
        "",
        "Annual is CHF 4.55 short of the limit;",
        "monthly CHF 0.39, about 12 times less.",
        "At rates of a few percent the convention",
        "is worth cents per CHF 10,000.",
    ], spacing=0.077, fontsize=11.5)

    ax = fig.add_subplot(gs[1, 0])
    pos = np.arange(len(quotes))
    width = 0.27
    series = [("quoted", [q * 100 for q, _ in quotes.values()], BLUE_LIGHT),
              ("effective annual", [v * 100 for v in eff.values()], ORANGE),
              ("continuous", [v * 100 for v in cont.values()], BLUE)]
    for k, (lab, vals, color) in enumerate(series):
        ax.bar(pos + (k - 1) * width, vals, width=width - 0.03, color=color, label=lab, zorder=2)
    ax.text(pos[-1], eff[list(eff)[-1]] * 100 + 0.3, f"{eff[list(eff)[-1]]:.2%}", ha="center", fontsize=9.5,
            color=ORANGE)
    ax.set_xticks(pos, list(quotes), fontsize=9.5)
    ax.set_ylim(0, 15.5)
    ax.grid(axis="y", zorder=0)
    ax.set_ylabel("rate (% per year)")
    ax.set_title("One quote, three conventions")
    ax.legend(loc="upper left", fontsize=9.5)

    ax = fig.add_subplot(gs[1, 1])
    ax.plot(rates * 100, rel72 * 100, color=BLUE, linewidth=2.2, label="rule of 72")
    ax.plot(rates * 100, rel693 * 100, color=ORANGE, linewidth=2.2, linestyle="--", label="rule of 69.3")
    ax.axhline(0, color=INK2, linewidth=0.9)
    ax.plot(r_exact72 * 100, 0, "o", color=BLUE, markeredgecolor=INK, markersize=8, zorder=5)
    ax.annotate(f"exact at {r_exact72:.2%}", (r_exact72 * 100, 0), xytext=(10, 14), textcoords="offset points",
                fontsize=10, color=BLUE)
    ax.set_xlim(0, 25)
    style_axes(ax, "Doubling-time rules vs exact ln 2 / ln(1 + r)", "rate (% per year, annual compounding)",
               "relative error (%)", legend_loc="lower left", legend_size=9.5)

    panel(fig.add_subplot(gs[1, 2]), "Finance reading", [
        "A rate without its convention is incomplete:",
        f"credit card 12% monthly = {eff[list(eff)[-1]]:.2%} effective.",
        "Continuous rates are log returns, so they",
        "add over time: derivatives and curves use",
        "discount factors e^(−rt).",
        "",
        "Negative rate, −0.75% on CHF 1 million, 7 y:",
        f"  continuous CHF {neg_cont:,.0f},  annual CHF {neg_annual:,.0f}",
        "",
        "Misreading: \"continuous compounding pays",
        f"much more\". At 3%: +{(np.exp(rate) - 1 - rate) * 100:.3f} points over annual,",
        f"+{(np.exp(rate) - (1 + rate / 12) ** 12) * 100:.4f} points over monthly compounding.",
    ], spacing=0.077, fontsize=11.5)
    save00(fig, name="02_continuous_compounding_as_a_limit.png")


# ================================================================ module 00, notebook 03
def npv(rate, cash_flows):
    t = np.arange(len(cash_flows))
    return np.sum(np.asarray(cash_flows) / (1 + rate) ** t)


def npv_prime(rate, cash_flows):
    t = np.arange(len(cash_flows))
    return np.sum(-t * np.asarray(cash_flows) / (1 + rate) ** (t + 1))


def irr_newton(cash_flows, guess=0.05, tol=1e-12, max_iter=50):
    rate = guess
    for _ in range(max_iter):
        step = npv(rate, cash_flows) / npv_prime(rate, cash_flows)
        rate -= step
        if abs(step) < tol:
            return rate
    raise RuntimeError("Newton's method did not converge")


def sheet_00_03_time_value_of_money():
    machine = [-1_000_000] + [300_000] * 4
    irr = irr_newton(machine, guess=0.06)
    assert round(npv(0.06, machine)) == 39532 and round(npv_prime(0.06, machine)) == -2380365
    assert f"{irr:.6%}" == "7.713847%"
    iterates = [0.06]
    for _ in range(4):
        iterates.append(iterates[-1] - npv(iterates[-1], machine) / npv_prime(iterates[-1], machine))
    assert f"{iterates[1]:.12f}" == "0.076607406994" and f"{iterates[2]:.12f}" == "0.077137959340"

    loan, rate, years = 400_000, 0.025, 20
    payment = loan / ((1 - (1 + rate) ** -years) / rate)
    balance, interest, repay, bal = loan, [], [], []
    for _ in range(years):
        i = balance * rate
        interest.append(i)
        repay.append(payment - i)
        balance -= payment - i
        bal.append(balance)
    assert round(payment, 2) == 25658.85 and round(sum(interest), 2) == 113177.03 and abs(bal[-1]) < 1e-6

    project_a, project_b = [-1000, 1200], [-1000, 0, 0, 1500]
    irr_a, irr_b = irr_newton(project_a), irr_newton(project_b)
    crossover = irr_newton([b - a for a, b in zip(project_a + [0, 0], project_b)], guess=0.1)
    assert f"{irr_a:.2%}" == "20.00%" and f"{irr_b:.2%}" == "14.47%" and f"{crossover:.2%}" == "11.80%"
    assert round(npv(0.05, project_a), 1) == 142.9 and round(npv(0.05, project_b), 1) == 295.8

    two_irrs, no_irr = [-100, 230, -132], [-100, 230, -133]
    assert round(irr_newton(two_irrs, 0.05), 6) == 0.1 and round(irr_newton(two_irrs, 0.25), 6) == 0.2
    assert np.all(np.abs(np.roots(no_irr).imag) > 0.08)

    fig = new_figure("Discounting turns future CHF into today's CHF; the IRR is where NPV hits zero",
                     r"$\mathrm{NPV}(r) = \sum_t C_t\,(1+r)^{-t}$,   annuity $a_{n|r} = (1 - (1+r)^{-n})/r$,   "
                     r"Newton: $r_{k+1} = r_k - \mathrm{NPV}(r_k)/\mathrm{NPV}'(r_k)$")
    gs = grid(fig, top=0.84, wspace=0.3)

    ax = fig.add_subplot(gs[0, 0])
    rates = np.linspace(-0.05, 0.25, 300)
    ax.plot(rates * 100, [npv(x, machine) / 1000 for x in rates], color=BLUE, linewidth=2.4,
            label="NPV(r) of the machine")
    ax.axhline(0, color=INK2, linewidth=0.9)
    r_k = 0.22
    for k in range(3):
        f, fp = npv(r_k, machine), npv_prime(r_k, machine)
        r_next = r_k - f / fp
        xs = np.array([r_k, r_next])
        ax.plot(xs * 100, (f + fp * (xs - r_k)) / 1000, color=ORANGE, linestyle="--", linewidth=1.3,
                label="Newton tangent steps from 22%" if k == 0 else None)
        ax.plot(r_k * 100, f / 1000, "o", color=ORANGE, markersize=6)
        ax.annotate(f"r{'₀₁₂'[k]}", (r_k * 100, f / 1000), xytext=(5, 5), textcoords="offset points",
                    fontsize=10, color=ORANGE)
        r_k = r_next
    ax.plot(irr * 100, 0, "*", color=INK, markersize=14, label=f"IRR = {irr:.2%}")
    ax.plot(6, npv(0.06, machine) / 1000, "s", color=AQUA, markersize=7, label="NPV at 6% = CHF 39,532")
    style_axes(ax, "Machine: −1 m, then 4 × CHF 300,000", "discount rate (% per year)", "NPV (CHF thousand)",
               legend_loc="upper right", legend_size=9)

    ax = fig.add_subplot(gs[0, 1])
    yr = np.arange(1, years + 1)
    ax.bar(yr, interest, color=ORANGE, label="interest", zorder=2)
    ax.bar(yr, repay, bottom=interest, color=BLUE, label="repayment", zorder=2)
    ax2 = ax.twinx()
    ax2.plot(yr, np.array(bal) / 1000, "-o", color=INK, markersize=3, linewidth=1.4, label="balance (right)")
    ax2.set_ylim(0, 520)
    ax2.set_ylabel("balance (CHF thousand)")
    ax2.spines["right"].set_visible(True)
    ax.set_ylim(0, 33_000)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.grid(axis="y", zorder=0)
    ax.set_title(f"CHF 400,000 at 2.5%, 20 years: CHF {payment:,.0f} a year")
    ax.set_xlabel("year")
    ax.set_ylabel("payment split (CHF)")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=9, ncol=3, framealpha=0.92, frameon=True,
              facecolor=SURFACE, edgecolor="none")

    panel(fig.add_subplot(gs[0, 2]), "Newton finds the IRR in 3 steps", [
        "From r₀ = 6%, NPV = 39,532, NPV′ = −2,380,365:",
        *[f"`  r{k} = {iterates[k]:.12f}   |error| {abs(iterates[k] - irr):.0e}`" for k in range(1, 4)],
        "Correct digits double each step;",
        "bisection needs 39 halvings for the same.",
        "",
        "NPV is a polynomial in v = 1/(1 + r): the IRR",
        "is a root, with no general closed form.",
        f"Loan: total interest CHF {sum(interest):,.0f},",
        f"{sum(interest) / loan:.0%} of the amount borrowed.",
    ], spacing=0.077, fontsize=11.5)

    ax = fig.add_subplot(gs[1, 0])
    rr = np.linspace(0.0, 0.30, 300)
    ax.plot(rr * 100, [npv(x, project_a) for x in rr], color=BLUE, linewidth=2.2,
            label=f"A: −1000, +1200 (IRR {irr_a:.1%})")
    ax.plot(rr * 100, [npv(x, project_b) for x in rr], color=ORANGE, linewidth=2.2,
            label=f"B: −1000, 0, 0, +1500 (IRR {irr_b:.1%})")
    ax.axhline(0, color=INK2, linewidth=0.9)
    ax.axvline(crossover * 100, color=MUTED, linestyle=":", linewidth=1.3)
    ax.text(crossover * 100 + 0.5, 380, f"crossover {crossover:.1%}", fontsize=9.5, color=INK2)
    ax.plot([5, 5], [npv(0.05, project_a), npv(0.05, project_b)], "o", color=INK, markersize=5)
    ax.annotate(f"at 5%: B {npv(0.05, project_b):.0f} > A {npv(0.05, project_a):.0f} CHF", (5, npv(0.05, project_b)),
                xytext=(8, 12), textcoords="offset points", fontsize=9.5)
    ax.set_ylim(-250, 560)
    style_axes(ax, "Higher IRR is not higher value", "discount rate (% per year)", "NPV (CHF)",
               legend_loc="lower left", legend_size=9)

    ax = fig.add_subplot(gs[1, 1])
    rr = np.linspace(0.0, 0.30, 300)
    ax.plot(rr * 100, [npv(x, two_irrs) for x in rr], color=BLUE, linewidth=2.2, label="−100, +230, −132")
    ax.plot(rr * 100, [npv(x, no_irr) for x in rr], color=ORANGE, linewidth=2.2, linestyle="--",
            label="−100, +230, −133")
    ax.axhline(0, color=INK2, linewidth=0.9)
    for root in (10, 20):
        ax.plot(root, 0, "o", color=BLUE, markeredgecolor=INK, markersize=8, zorder=5)
    ax.text(15, 0.35, "two IRRs:\n10% and 20%", ha="center", fontsize=9.5, color=BLUE)
    ax.text(15, -1.35, "no IRR at all\n(complex roots)", ha="center", fontsize=9.5, color=ORANGE)
    ax.set_ylim(-4.3, 1.2)
    style_axes(ax, "Two sign changes: two IRRs, or none", "discount rate (% per year)", "NPV (CHF)",
               legend_loc="lower center", legend_size=9)

    panel(fig.add_subplot(gs[1, 2]), "Finance reading", [
        "Accept a project when NPV > 0 at the cost of",
        "capital: that is the CHF value it adds.",
        "",
        "Misreadings:",
        "• \"Higher IRR is better.\" A (20%) adds CHF 143",
        "  at 5%, B (14.5%) adds CHF 296.",
        "• \"IRR is my return.\" Only if interim cash",
        "  is reinvested at the IRR.",
        "• \"Every project has one IRR.\" CHF 1 more",
        "  in the last year removes both.",
        "• Terminal value 60,000/(r − g): 2.0 m at 4%,",
        "  2.4 m at 3.5% (g = 1%).",
    ], spacing=0.072, fontsize=11.3)
    save00(fig, name="03_time_value_of_money.png")


# ================================================================ module 00, notebook 04
def sheet_00_04_annualizing():
    rng = np.random.default_rng(42)
    periods_per_year, years = 252, 40
    n_days = periods_per_year * years
    mu_ann, vol_ann, nu = 0.06, 0.16, 4
    z = rng.standard_t(nu, size=n_days) / np.sqrt(nu / (nu - 2))
    daily = mu_ann / periods_per_year + vol_ann / np.sqrt(periods_per_year) * z

    def horizon_vol(returns, h):
        n = len(returns) // h * h
        sums = returns[:n].reshape(-1, h).sum(axis=1)
        return sums.std(ddof=1), len(sums)

    sigma_d = daily.std(ddof=1)
    ratios = {h: horizon_vol(daily, h)[0] / (np.sqrt(h) * sigma_d) for h in [1, 5, 21, 63, 126, 252]}
    assert [round(v, 4) for v in ratios.values()] == [1.0, 0.9901, 1.0347, 1.0410, 1.0414, 1.0760]
    ann_mean, ann_vol = daily.mean() * periods_per_year, sigma_d * np.sqrt(periods_per_year)
    assert round(ann_mean, 4) == 0.0798 and round(ann_vol, 4) == 0.1554 and round(ann_mean / ann_vol, 3) == 0.514

    def ar1(innovations, rho):
        x = np.empty_like(innovations)
        x[0] = innovations[0]
        for t in range(1, len(innovations)):
            x[t] = rho * x[t - 1] + innovations[t]
        return x / x.std() * vol_ann / np.sqrt(periods_per_year)

    def variance_ratio_ar1(rho, h):
        k = np.arange(1, h)
        return 1 + 2 * np.sum((1 - k / h) * rho ** k)

    measured_252 = {rho: horizon_vol(ar1(z, rho), 252)[0] for rho in [-0.2, -0.1, 0.0, 0.1, 0.3]}
    assert [round(v, 4) for v in measured_252.values()] == [0.1403, 0.1556, 0.1722, 0.1906, 0.2358]
    assert round(0.16 * np.sqrt(variance_ratio_ar1(0.3, 252)), 4) == 0.2178

    months = 12 * 50
    true_monthly = rng.normal(0.05 / 12, 0.07 / np.sqrt(12), size=months)
    alpha = 0.6
    reported = np.empty(months)
    reported[0] = true_monthly[0]
    for t in range(1, months):
        reported[t] = (1 - alpha) * true_monthly[t] + alpha * reported[t - 1]

    def summary(r):
        ann_m = r.mean() * 12
        vol_m = r.std(ddof=1) * np.sqrt(12)
        return {"vol": vol_m, "annual sums": r.reshape(-1, 12).sum(axis=1).std(ddof=1),
                "rho": np.corrcoef(r[1:], r[:-1])[0, 1], "sharpe": (ann_m - 0.005) / vol_m}

    s_true, s_rep = summary(true_monthly), summary(reported)
    rho_hat = s_rep["rho"]
    unsmoothed = (reported[1:] - rho_hat * reported[:-1]) / (1 - rho_hat)
    s_uns = summary(unsmoothed[: (len(unsmoothed) // 12) * 12])
    assert [round(s_true[k], 4) for k in ("vol", "annual sums", "sharpe")] == [0.0707, 0.0569, 0.7322]
    assert [round(s_rep[k], 4) for k in ("vol", "annual sums", "rho", "sharpe")] == [0.0338, 0.0555, 0.5480, 1.5414]
    assert [round(s_uns[k], 4) for k in ("vol", "annual sums", "sharpe")] == [0.0627, 0.0576, 0.8334]

    fig = new_figure("Volatility scales with √T only when returns are uncorrelated",
                     r"$\mathrm{Var}(\ell_1 + \dots + \ell_T) = T\sigma^2\,VR(T)$,  VR = 1 + 2 Σₖ (1 − k/T) ρₖ"
                     r" $\to (1+\rho)/(1-\rho)$ for AR(1).   Uncorrelated: $\mu_T = T\mu$, $\sigma_T = \sqrt{T}\sigma$")
    gs = grid(fig, top=0.84, wspace=0.3)

    ax = fig.add_subplot(gs[0, 0])
    hs = np.array([1, 2, 5, 10, 21, 42, 63, 126, 252])
    for rho, color in [(-0.2, BLUE), (0.0, INK2), (0.3, ORANGE)]:
        x = ar1(z, rho)
        measured = [horizon_vol(x, h)[0] for h in hs]
        ax.plot(hs, np.array(measured) * 100, "o", color=color, markersize=6, label=f"measured, ρ = {rho:g}".replace("-", "−"))
        ax.plot(hs, x.std(ddof=1) * np.sqrt(hs) * np.sqrt([variance_ratio_ar1(rho, h) for h in hs]) * 100,
                color=color, linewidth=1.2)
    ax.plot(hs, z.std() * vol_ann / np.sqrt(periods_per_year) * np.sqrt(hs) * 100, "--", color=INK,
            linewidth=1.3, label="√h rule")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_yticks([1, 2, 5, 10, 20], ["1", "2", "5", "10", "20"])
    ax.set_xticks([1, 5, 21, 63, 252], ["1", "5", "21", "63", "252"])
    style_axes(ax, "Same daily vol (1.0%), different annual risk", "horizon h (trading days, log)",
               "volatility over h days (%, log)", legend_loc="upper left", legend_size=9, grid_which="major")
    ax.minorticks_off()

    ax = fig.add_subplot(gs[0, 1])
    rhos = np.linspace(-0.5, 0.7, 200)
    for h, color in [(5, AQUA), (21, BLUE), (252, ORANGE)]:
        ax.plot(rhos, np.sqrt([variance_ratio_ar1(r_, h) for r_ in rhos]), color=color, linewidth=2.2,
                label=f"h = {h} days")
    ax.plot(rhos, np.sqrt((1 + rhos) / (1 - rhos)), "--", color=INK, linewidth=1.3, label="limit √((1+ρ)/(1−ρ))")
    ax.axhline(1, color=MUTED, linewidth=0.8)
    for rho in (0.3, 0.6):
        f = np.sqrt((1 + rho) / (1 - rho))
        ax.plot(rho, f, "o", color=INK, markersize=5)
        ax.annotate(f"ρ = {rho}: ×{f:.2f}", (rho, f), xytext=(-78, 6), textcoords="offset points", fontsize=9.5)
    style_axes(ax, "Correction factor for the √h rule (AR(1))", "lag-1 autocorrelation ρ",
               "true vol / (√h × one-period vol)", legend_loc="upper left", legend_size=9)

    panel(fig.add_subplot(gs[0, 2]), "Fat tails do not break √T", [
        "40 years of i.i.d. Student-t(4) daily returns,",
        "16% annual vol: measured vol over h days",
        "divided by √h × daily vol:",
        "`  h     " + "".join(f"{h:>6}" for h in ratios) + "`",
        "`  ratio " + "".join(f"{v:>6.2f}" for v in ratios.values()) + "`",
        "(252: only 40 sums, standard error ≈ 11%)",
        "",
        f"annual mean 252 × daily = {ann_mean:.2%}",
        f"annual vol √252 × daily = {ann_vol:.2%}",
        f"Sharpe {daily.mean() / sigma_d:.4f} × √252 = {ann_mean / ann_vol:.3f}",
    ], spacing=0.077, fontsize=11.5)

    ax = fig.add_subplot(gs[1, 0])
    t = np.arange(months) / 12
    ax.plot(t[:120], true_monthly[:120] * 100, color=BLUE_LIGHT, linewidth=1.2, label="true monthly return")
    ax.plot(t[:120], reported[:120] * 100, color=ORANGE, linewidth=2.2, label="reported (smoothed, α = 0.6)")
    ax.axhline(0, color=MUTED, linewidth=0.8)
    ax.set_ylim(-9, 11)
    style_axes(ax, "Real-estate fund: appraisals smooth returns", "years", "monthly return (%)",
               legend_loc="upper left", legend_size=9)

    ax = fig.add_subplot(gs[1, 1])
    labels = ["√12 × monthly\nvol (%)", "vol of calendar-\nyear sums (%)", "Sharpe\n(rf 0.5%)"]
    groups = [("true", s_true, BLUE), ("reported", s_rep, ORANGE), ("unsmoothed", s_uns, AQUA)]
    pos = np.arange(3)
    width = 0.27
    for k, (name, s, color) in enumerate(groups):
        vals = [s["vol"] * 100, s["annual sums"] * 100, s["sharpe"] * 5]
        ax.bar(pos + (k - 1) * width, vals, width=width - 0.03, color=color, label=name, zorder=2)
        for p, v, txt in zip(pos, vals, [f"{s['vol']:.1%}", f"{s['annual sums']:.1%}", f"{s['sharpe']:.2f}"]):
            ax.text(p + (k - 1) * width, v + 0.12, txt.replace("%", ""), ha="center", fontsize=8.8)
    ax.set_xticks(pos, labels, fontsize=9.5)
    ax.set_ylim(0, 10.5)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.grid(False)
    ax.set_title("50 years monthly: reported risk is half the truth")
    ax.legend(loc="upper left", fontsize=9.5, ncol=3)

    panel(fig.add_subplot(gs[1, 2]), "Finance reading", [
        f"Reported lag-1 autocorrelation {s_rep['rho']:.2f}: the",
        f"factsheet shows {s_rep['vol']:.1%} vol and Sharpe {s_rep['sharpe']:.2f};",
        f"the economic risk is {s_true['vol']:.1%}, Sharpe {s_true['sharpe']:.2f}.",
        "Calendar-year sums agree: smoothing delays",
        "risk, it does not remove it.",
        "",
        "Misreadings:",
        "• \"Annual vol = 252 × daily vol.\" It is √252.",
        "• \"√T needs normal returns.\" It needs",
        "  uncorrelated ones (quantiles need more).",
        "• 365 instead of 252: vol ×1.20 too high.",
    ], spacing=0.072, fontsize=11.3)
    save00(fig, name="04_annualizing_return_and_volatility.png")


# ================================================================ module 01, notebook 01
def sheet_01_01_bond_price():
    p1, p2 = bond_price(0.008, 0.015, 10), bond_price(0.025, 0.015, 10)
    slope = bond_price_slope(0.008, 0.015, 10)
    assert round(p1, 4) == 106.7016 and round(p2, 4) == 91.2479 and round(slope, 2) == -993.50

    y = 0.015
    for _ in range(50):
        y -= (bond_price(y, 0.01, 5) - 97.50) / bond_price_slope(y, 0.01, 5)
    assert f"{y:.6%}" == "1.523076%"
    p_aged = bond_price(0.008, 0.015, 9)
    assert round(p_aged, 2) == 106.06 and round((p_aged + 1.5) / p1 - 1, 4) == 0.008

    sens = {(n, c): (bond_price(0.02, c, n) / bond_price(0.01, c, n) - 1) * 100
            for n in [2, 5, 10, 20, 30] for c in [0.0, 0.01, 0.04]}
    assert round(sens[(2, 0.0)], 4) == -1.9512 and round(sens[(30, 0.0)], 4) == -25.5892
    assert round(sens[(30, 0.04)], 4) == -18.3912 and round(sens[(10, 0.01)], 4) == -8.9826
    p_pension = bond_price(0.03, 0.02, 30)
    p_neg = bond_price(-0.006, 0.005, 10)
    assert round(p_pension, 2) == 80.40 and round(p_neg, 2) == 111.37

    fig = new_figure("A bond's price is a falling, convex function of its yield",
                     r"$P(y) = \sum_t C_t\,(1+y)^{-t} = F\,[\,1 + (c/y - 1)(1 - v^n)\,]$,  $v = 1/(1+y)$."
                     r"   Coupon $c = y$: par;  $c > y$: premium;  $c < y$: discount")
    gs = grid(fig, top=0.84, wspace=0.3)
    ys = np.linspace(-0.01, 0.08, 300)

    ax = fig.add_subplot(gs[0, 0])
    for n, color in [(2, AQUA), (10, BLUE), (30, ORANGE)]:
        ax.plot(ys * 100, [bond_price(v, 0.02, n) for v in ys], color=color, linewidth=2.2, label=f"{n} years")
    ax.axhline(100, color=MUTED, linewidth=0.9)
    ax.axvline(2, color=MUTED, linewidth=0.9, linestyle=":")
    ax.text(2.2, 165, "coupon = yield:\nall at par", fontsize=9.5, color=INK2)
    ax.text(-0.8, 60, "premium\n(c > y)", fontsize=9.5, color=INK2)
    ax.text(5.6, 112, "discount\n(c < y)", fontsize=9.5, color=INK2)
    style_axes(ax, "2% coupon bonds: longer = steeper", "yield (% per year)", "price (CHF per CHF 100 face)",
               legend_loc="upper right", legend_size=9.5)

    ax = fig.add_subplot(gs[0, 1])
    y0 = 0.02
    sl30 = bond_price_slope(y0, 0.02, 30)
    ax.plot(ys * 100, [bond_price(v, 0.02, 30) for v in ys], color=BLUE, linewidth=2.4, label="price P(y)")
    ax.plot(ys * 100, 100 + sl30 * (ys - y0), "--", color=ORANGE, linewidth=1.6,
            label=minus(f"tangent: {sl30 / 100:.1f} CHF per point"))
    ax.plot(2, 100, "o", color=INK, markersize=6)
    for dy in (-0.02, 0.03):
        yy = y0 + dy
        ax.plot([yy * 100] * 2, [100 + sl30 * dy, bond_price(yy, 0.02, 30)], color=AQUA, linewidth=2.4)
    ax.text(5.3, 52, "gap = convexity:\ncurve above tangent", fontsize=9.5, color=AQUA)
    ax.set_ylim(30, 190)
    style_axes(ax, "30-year 2% bond lies above its tangent", "yield (% per year)", "price (CHF per CHF 100 face)",
               legend_loc="upper right", legend_size=9.5)

    panel(fig.add_subplot(gs[0, 2]), "Ten-year 1.5% Confederation bond", [
        f"yield 0.8%:  P = {p1:.2f}  (premium)",
        f"yield 2.5%:  P = {p2:.2f}  (discount)",
        "+1.7 points of yield, −15.5 CHF of price.",
        "",
        "dP/dy = −(1/(1+y)) Σ t·C_t (1+y)^(−t)",
        f"       = {slope:.2f} at 0.8%, i.e. {slope / 100:.2f} CHF",
        "       per percentage point.",
        "",
        "Yield from price = an IRR: the 5-year 1%",
        f"bond at 97.50 yields {y:.4%} (Newton).",
    ], spacing=0.077, fontsize=11.5)

    ax = fig.add_subplot(gs[1, 0])
    mats = [2, 5, 10, 20, 30]
    pos = np.arange(len(mats))
    width = 0.27
    for k, (c, color) in enumerate([(0.0, ORANGE), (0.01, BLUE), (0.04, AQUA)]):
        vals = [-sens[(n, c)] for n in mats]
        ax.bar(pos + (k - 1) * width, vals, width=width - 0.03, color=color, label=f"coupon {c:.0%}", zorder=2)
    for p, n in zip(pos, mats):
        ax.text(p - width, -sens[(n, 0.0)] + 0.5, f"{-sens[(n, 0.0)]:.1f}", ha="center", fontsize=8.8,
                color=ORANGE)
    ax.set_xticks(pos, [f"{n} y" for n in mats])
    ax.set_ylim(0, 29)
    ax.grid(axis="y", zorder=0)
    ax.set_ylabel("price loss (%)")
    ax.set_xlabel("maturity")
    ax.set_title("Loss when the yield rises from 1% to 2%")
    ax.legend(loc="upper left", fontsize=9.5)

    ax = fig.add_subplot(gs[1, 1])
    years_left = np.arange(10, -1, -1)
    for c, yv, label, color in [(0.03, 0.01, "premium: 3% coupon at 1%", ORANGE),
                                (0.02, 0.02, "par: 2% coupon at 2%", INK2),
                                (0.00, 0.02, "discount: zero at 2%", BLUE)]:
        prices = [bond_price(yv, c, n) if n > 0 else 100.0 for n in years_left]
        ax.plot(10 - years_left, prices, "o-", color=color, linewidth=2, markersize=4, label=label)
    style_axes(ax, "Pull to par at a constant yield", "years since issue (10-year bond)",
               "price (CHF per CHF 100 face)", legend_loc="upper right", legend_size=9)

    panel(fig.add_subplot(gs[1, 2]), "Finance reading", [
        "Price and yield are the same information.",
        "At a constant yield every bond returns",
        f"exactly its yield: 106.70 → {p_aged:.2f} plus a",
        "coupon of 1.50 is +0.80% in a year.",
        "",
        "Misreadings:",
        "• \"A premium bond is a bad deal.\" Same yield,",
        "  same return: the coupons pay for the premium.",
        f"• \"Bonds don't move.\" A 30-year 2% at par falls",
        f"  to {p_pension:.2f} if yields rise to 3% ({p_pension - 100:.1f}%).",
        f"• At −0.6% a 10-year 0.5% bond cost {p_neg:.2f}",
        "  for CHF 105 of future cash.",
    ], spacing=0.072, fontsize=11.3)
    save01(fig, name="01_bond_price_as_a_function_of_yield.png")


# ================================================================ module 01, notebook 02
def sheet_01_02_duration_and_convexity():
    bonds = {
        "2y 0.5% @0.6%": (bond_cash_flows(0.005, 2), 0.006),
        "10y 1.5% @0.8%": (bond_cash_flows(0.015, 10), 0.008),
        "10y zero @2%": (bond_cash_flows(0.0, 10), 0.02),
        "30y 2% @2%": (bond_cash_flows(0.02, 30), 0.02),
        "30y zero @2%": (bond_cash_flows(0.0, 30), 0.02),
    }
    table = {k: analytics(*v) for k, v in bonds.items()}
    assert [round(table[k]["d_mac"], 4) for k in table] == [1.9950, 9.3855, 10.0, 22.8444, 30.0]
    assert [round(table[k]["conv"], 4) for k in table] == [5.9090, 99.4144, 105.7286, 615.9076, 893.8870]
    assert [round(table[k]["dv01"], 4) for k in table] == [0.0198, 0.0994, 0.0804, 0.2240, 0.1624]

    a10, a2 = table["10y 1.5% @0.8%"], table["2y 0.5% @0.6%"]
    face_10 = 10_000_000
    dv01_position = a10["dv01"] * face_10 / 100
    hedge_face = dv01_position / a2["dv01"] * 100
    assert round(dv01_position) == 9935 and round(hedge_face) == 50197368

    def pnl(shift):
        bond = (cf_price(bonds["10y 1.5% @0.8%"][0], 0.008 + shift) - a10["price"]) * face_10 / 100
        hedge = -(cf_price(bonds["2y 0.5% @0.6%"][0], 0.006 + shift) - a2["price"]) * hedge_face / 100
        return bond, hedge

    assert [round(sum(pnl(s / 1e4))) for s in (-100, -25, 25, 100)] == [40189, 2420, 2361, 36414]

    y0 = 0.02
    L_face, T = 10_000_000, 7
    L_pv = L_face / (1 + y0) ** T
    w_short = (20 - T) / (20 - 2)
    face_2 = w_short * L_pv * (1 + y0) ** 2
    face_20 = (1 - w_short) * L_pv * (1 + y0) ** 20

    def zero_pv(face, years, y):
        return face / (1 + y) ** years

    def conv_zero(n):
        return n * (n + 1) / (1 + y0) ** 2

    conv_barbell = w_short * conv_zero(2) + (1 - w_short) * conv_zero(20)
    assert round(L_pv) == 8705602 and round(conv_zero(7), 1) == 53.8 and round(conv_barbell, 1) == 116.3
    shifts = np.linspace(-0.02, 0.02, 81)
    surplus_barbell = (zero_pv(face_2, 2, y0 + shifts) + zero_pv(face_20, 20, y0 + shifts)
                       - zero_pv(L_face, 7, y0 + shifts))
    checks = [surplus_barbell[np.argmin(np.abs(shifts - s))] for s in (-0.02, -0.01, 0.01, 0.02)]
    assert [round(v) for v in checks] == [134741, 30229, 24523, 88663]
    twist = zero_pv(face_2, 2, y0 - 0.01) + zero_pv(face_20, 20, y0 + 0.01) - zero_pv(L_face, 7, y0)
    assert round(twist) == -303552

    fig = new_figure("Duration is the slope, convexity the curvature of the price–yield curve",
                     r"$D_{mod} = -P'/P = D_{mac}/(1+y)$,  $D_{mac} = \sum_t t\,w_t$ (PV weights),  "
                     r"$\mathrm{Conv} = P''/P$:   $\Delta P/P \approx -D_{mod}\,\Delta y + \frac{1}{2}\,\mathrm{Conv}\,\Delta y^2$")
    gs = grid(fig, top=0.84, wspace=0.3)

    ax = fig.add_subplot(gs[0, 0])
    cf, y = bonds["10y 1.5% @0.8%"]
    t = np.arange(1, len(cf) + 1)
    pv = cf / (1 + y) ** t
    ax.bar(t, pv, color=BLUE, width=0.6, zorder=2, label="PV of each cash flow")
    ax.plot(a10["d_mac"], -2.5, "^", color=ORANGE, markersize=18, clip_on=False, zorder=5)
    ax.annotate(f"balance point:\nMacaulay {a10['d_mac']:.2f} years", (a10["d_mac"], -1), xytext=(4.2, 50),
                fontsize=10, color=ORANGE, arrowprops=dict(arrowstyle="-", color=ORANGE, linewidth=0.9))
    for tt, v in zip(t[:-1], pv[:-1]):
        ax.text(tt, v + 1.2, f"{v:.2f}", ha="center", fontsize=8.5, color=INK2)
    ax.text(10, pv[-1] + 1.2, f"{pv[-1]:.2f}", ha="center", fontsize=8.5, color=INK2)
    ax.set_xticks(t)
    ax.set_ylim(-5, 105)
    ax.grid(axis="y", zorder=0)
    ax.set_title("10-year 1.5% bond at 0.8%: D as a centre of mass")
    ax.set_xlabel("payment time (years)")
    ax.set_ylabel("present value (CHF per 100 face)")

    ax = fig.add_subplot(gs[0, 1])
    maturities = np.arange(1, 51)
    for c, color in [(0.0, ORANGE), (0.01, BLUE), (0.03, AQUA), (0.06, INK2)]:
        d = [analytics(bond_cash_flows(c, n), 0.03)["d_mac"] for n in maturities]
        ax.plot(maturities, d, color=color, linewidth=2.2, label=f"coupon {c:.0%}")
    ax.axhline(1.03 / 0.03, color=MUTED, linestyle=":", linewidth=1.4, label="perpetuity (1+y)/y = 34.3")
    style_axes(ax, "Macaulay duration at a 3% yield", "maturity (years)", "duration (years)",
               legend_loc="upper left", legend_size=9)

    rows = [f"`{k:<15}{v['d_mac']:>6.2f}{v['d_mod']:>6.2f}{v['dv01']:>7.4f}{v['conv']:>7.1f}`"
            for k, v in table.items()]
    panel(fig.add_subplot(gs[0, 2]), "Five bonds, per CHF 100 face", [
        "`bond           D_mac D_mod  DV01   Conv`",
        *rows,
        "",
        "Zeros: D_mac = maturity. A coupon bond's",
        "duration is below its maturity.",
        "DV01 = D_mod × P × 0.0001: CHF change per",
        "basis point. Durations add with value",
        "weights, DV01s add directly.",
    ], spacing=0.077, fontsize=11.5)

    ax = fig.add_subplot(gs[1, 0])
    sh = np.linspace(-0.01, 0.01, 81)
    pb = np.array([pnl(s) for s in sh])
    ax.plot(sh * 100, pb[:, 0] / 1e6, color=BLUE, linewidth=2, label="long CHF 10 m face 10-year")
    ax.plot(sh * 100, pb[:, 1] / 1e6, color=ORANGE, linewidth=2,
            label=f"short CHF {hedge_face / 1e6:.1f} m face 2-year")
    ax.plot(sh * 100, pb.sum(axis=1) / 1e6, color=AQUA, linewidth=3, label="hedged total")
    ax.axhline(0, color=INK2, linewidth=0.9)
    ax.annotate(f"+CHF {sum(pnl(0.01)) / 1e3:.0f}k", (1, sum(pnl(0.01)) / 1e6), xytext=(-62, 20),
                textcoords="offset points", fontsize=10, color=AQUA, weight="bold")
    ax.annotate(f"+CHF {sum(pnl(-0.01)) / 1e3:.0f}k", (-1, sum(pnl(-0.01)) / 1e6), xytext=(4, 20),
                textcoords="offset points", fontsize=10, color=AQUA, weight="bold")
    style_axes(ax, f"DV01 hedge: CHF {dv01_position:,.0f} per bp each side", "parallel yield shift (points)",
               "P&L (CHF million)", legend_loc="lower left", legend_size=9)

    ax = fig.add_subplot(gs[1, 1])
    ax.plot(shifts * 100, surplus_barbell / 1e3, color=ORANGE, linewidth=2.4,
            label=f"barbell 2y + 20y zeros (Conv {conv_barbell:.0f})")
    ax.plot(shifts * 100, np.zeros_like(shifts), color=BLUE, linewidth=2.4,
            label=f"bullet 7y zero (Conv {conv_zero(7):.0f})")
    ax.axhline(0, color=INK2, linewidth=0.9)
    ax.axhline(twist / 1e3, color=ORANGE, linestyle=":", linewidth=1.4)
    ax.text(-1.95, twist / 1e3 + 10, minus(f"barbell after a 1-point steepening twist: CHF {twist:,.0f}"),
            fontsize=9.3, color=ORANGE)
    ax.set_ylim(-340, 180)
    style_axes(ax, "Immunizing CHF 10 m due in 7 years (PV 8.71 m)", "parallel yield shift (points)",
               "surplus vs liability (CHF thousand)", legend_loc="upper center", legend_size=9)

    panel(fig.add_subplot(gs[1, 2]), "Finance reading", [
        "Duration ≈ % price loss per point of yield:",
        f"the 10-year loses about {a10['d_mod']:.1f}% per point of rise.",
        "",
        "Hedged with DV01s, the position keeps only",
        "convexity: a few CHF thousand for ±25 bp.",
        "Matched PV + duration immunizes a liability;",
        "extra convexity helps after parallel shifts,",
        "a twist costs ten times more.",
        "",
        "Misreading: \"duration is the time until the",
        "bond pays back\". It is a rate sensitivity.",
    ], spacing=0.072, fontsize=11.3)
    save01(fig, name="02_duration_and_convexity.png")


# ================================================================ module 01, notebook 03
def sheet_01_03_taylor_approximation():
    zero30 = bond_cash_flows(0.0, 30)
    cf10 = bond_cash_flows(0.015, 10)
    y0 = 0.02
    p0 = cf_price(zero30, y0)
    res = {}
    for dy in [0.0025, 0.02]:
        exact = cf_price(zero30, y0 + dy) / p0 - 1
        res[dy] = (exact, *[taylor_change(zero30, y0, dy, k) for k in (1, 2, 3)])
    assert [f"{v:.4%}" for v in res[0.02]] == ["-44.1523%", "-58.8235%", "-40.9458%", "-44.6849%"]
    assert [f"{v:.4%}" for v in res[0.0025]] == ["-7.0808%", "-7.3529%", "-7.0736%", "-7.0809%"]
    p3 = cf_derivative(zero30, y0, 3) / p0
    assert round(p3, 1) == -28043.5

    errs = {}
    for dy in [0.001, 0.0025, 0.005, 0.01, 0.02, 0.03]:
        for name, cf in [("10y", cf10), ("30y", zero30)]:
            exact = cf_price(cf, y0 + dy) / cf_price(cf, y0) - 1
            errs[(name, dy)] = [(taylor_change(cf, y0, dy, k) - exact) * 100 for k in (1, 2)]
    assert round(errs[("30y", 0.02)][0], 4) == -14.6712 and round(errs[("30y", 0.03)][1], 4) == 10.0788
    assert round(errs[("10y", 0.01)][1], 4) == 0.0181 and round(errs[("10y", 0.03)][1], 4) == 0.4608

    true_D = -cf_derivative(zero30, y0, 1) / p0
    true_C = cf_derivative(zero30, y0, 2) / p0
    bumps = np.array([1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8])
    d_err, c_err = [], []
    for h in bumps:
        p_up, p_dn = cf_price(zero30, y0 + h), cf_price(zero30, y0 - h)
        d_err.append(abs((p_dn - p_up) / (2 * h * p0) - true_D))
        c_err.append(abs((p_up - 2 * p0 + p_dn) / (h ** 2 * p0) - true_C))
    assert bumps[np.argmin(c_err)] == 1e-5
    assert round(cf_price(zero30, 0.0199), 4) == 55.3697 and round(cf_price(zero30, 0.0201), 4) == 55.0450

    cf_call = bond_cash_flows(0.03, 10)
    K, s = 102.0, 1.0

    def callable_price(y):
        return -s * np.logaddexp(-cf_price(cf_call, y) / s, -K / s)

    def effective(f, y, h=1e-4):
        p0_, p_up, p_dn = f(y), f(y + h), f(y - h)
        return (p_dn - p_up) / (2 * h * p0_), (p_up - 2 * p0_ + p_dn) / (h ** 2 * p0_)

    call_tab = {yv: (effective(lambda x: cf_price(cf_call, x), yv), effective(callable_price, yv))
                for yv in [0.02, 0.025, 0.03, 0.04]}
    assert round(call_tab[0.03][1][1], 4) == -688.3625 and round(call_tab[0.03][1][0], 4) == 7.5221
    assert round(call_tab[0.025][1][1], 4) == -607.8007 and round(call_tab[0.04][1][1], 4) == 84.3381

    fig = new_figure("Duration + convexity is a Taylor polynomial: each order buys one power of Δy",
                     r"$\Delta P/P = -D_{mod}\,\Delta y + \frac{1}{2}\,\mathrm{Conv}\,\Delta y^2"
                     r" + \frac{1}{6}\,(P'''/P)\,\Delta y^3 + \dots$    error of order $k$ $\propto \Delta y^{k+1}$")
    gs = grid(fig, top=0.84, wspace=0.3)

    ax = fig.add_subplot(gs[0, 0])
    dys = np.linspace(-0.03, 0.03, 200)
    ax.plot(dys * 100, [(cf_price(zero30, y0 + d) / p0 - 1) * 100 for d in dys], color=INK, linewidth=3,
            label="exact (full revaluation)")
    for k, color, ls in [(1, ORANGE, "--"), (2, BLUE, "-."), (3, AQUA, ":")]:
        ax.plot(dys * 100, [taylor_change(zero30, y0, d, k) * 100 for d in dys], color=color, linestyle=ls,
                linewidth=2.2, label=f"Taylor order {k}")
    ax.plot(2, res[0.02][0] * 100, "o", color=INK, markersize=6)
    ax.set_ylim(-100, 160)
    style_axes(ax, "30-year zero at 2%: price change", "yield change Δy (points)", "price change (%)",
               legend_loc="upper right", legend_size=9)

    ax = fig.add_subplot(gs[0, 1])
    small = np.logspace(-4, np.log10(0.03), 40)
    for k, color in [(1, ORANGE), (2, BLUE), (3, AQUA)]:
        e = [abs(taylor_change(zero30, y0, d, k) - (cf_price(zero30, y0 + d) / p0 - 1)) for d in small]
        ax.loglog(small * 100, np.array(e) * 100, color=color, linewidth=2.2, label=f"order {k}: slope {k + 1}")
    ax.loglog(small * 100, 0.5 * true_C * small ** 2 * 100, ":", color=INK, linewidth=1, label="leading terms")
    ax.loglog(small * 100, abs(p3) / 6 * small ** 3 * 100, ":", color=INK, linewidth=1)
    style_axes(ax, "Error vs size of the move (30-year zero)", "Δy (points, log)", "absolute error (points, log)",
               legend_loc="upper left", legend_size=9, grid_which="major")

    panel(fig.add_subplot(gs[0, 2]), "30-year zero, yields up 2 points", [
        f"price {p0:.2f};  D_mod {true_D:.2f},  Conv {true_C:.1f}",
        "",
        f"`order 1 (duration)   {res[0.02][1]:8.1%}   error {(res[0.02][1] - res[0.02][0]) * 100:+.1f}`",
        f"`order 2 (+ convex.)  {res[0.02][2]:8.1%}   error {(res[0.02][2] - res[0.02][0]) * 100:+.1f}`",
        f"`order 3 (P'''/P)     {res[0.02][3]:8.1%}   error {(res[0.02][3] - res[0.02][0]) * 100:+.1f}`",
        f"`exact                {res[0.02][0]:8.1%}`",
        "",
        f"For +0.25 points the 2nd-order error is only",
        f"{abs(res[0.0025][2] - res[0.0025][0]) * 100:.3f} points ({res[0.0025][2]:.3%} vs {res[0.0025][0]:.3%}).",
        "Doubling Δy: error ×4 (order 1), ×8 (order 2).",
    ], spacing=0.077, fontsize=11.5)

    ax = fig.add_subplot(gs[1, 0])
    ax.loglog(bumps, d_err, "o-", color=BLUE, linewidth=2, label="effective duration")
    ax.loglog(bumps, c_err, "s-", color=ORANGE, linewidth=2, label="effective convexity")
    ax.axvspan(1e-4, 1e-3, color=AQUA_LIGHT, alpha=0.5, zorder=0)
    ax.text(3.2e-4, 1e-11, "1–10 bp:\npractice", ha="center", fontsize=9.5, color=INK2)
    ax.text(2e-8, 20, "rounding error", fontsize=9.5, color=INK2)
    ax.text(1.4e-3, 1e-7, "truncation\nerror ∝ h²", fontsize=9.5, color=INK2)
    ax.set_ylim(1e-12, 1e3)
    style_axes(ax, "Bumping the yield: choose h", "bump h (decimal yield, log)", "absolute error (log)",
               legend_loc="lower left", legend_size=9, grid_which="major")

    ax = fig.add_subplot(gs[1, 1])
    ys = np.linspace(0.0, 0.06, 300)
    ax.plot(ys * 100, [cf_price(cf_call, v) for v in ys], color=BLUE, linewidth=2.2, label="straight 3% 10-year")
    ax.plot(ys * 100, [callable_price(v) for v in ys], color=ORANGE, linewidth=2.6, label="callable at 102")
    ax.axhline(K, color=MUTED, linestyle=":", linewidth=1.2)
    ax.text(5.0, 103.5, "call price 102", fontsize=9.5, color=INK2)
    ax.text(0.3, 92, "negative convexity:\nprice capped as yields fall", fontsize=9.5, color=ORANGE)
    style_axes(ax, "A callable bond bends the other way", "yield (% per year)", "price (CHF per 100 face)",
               legend_loc="upper right", legend_size=9)

    panel(fig.add_subplot(gs[1, 2]), "Finance reading", [
        "Stress tests (±1 to ±3 points): duration",
        "alone overstates the 2-point loss on a long",
        f"zero by {abs(errs[('30y', 0.02)][0]):.1f} points; for a 10-year 1.5% bond",
        f"the convexity estimate is within {errs[('10y', 0.01)][1]:.2f} points",
        "at 1 point. Report full revaluation.",
        "",
        "Effective convexity of the callable bond:",
        "`  yield     2%     2.5%     3%     4%`",
        "`  conv  " + "".join(f"{call_tab[v][1][1]:>7.0f}" for v in (0.02, 0.025, 0.03, 0.04)) + "`",
        "Duration-only hedges fail exactly when",
        "rates move most.",
    ], spacing=0.072, fontsize=11.3)
    save01(fig, name="03_taylor_approximation_of_price_changes.png")


# ================================================================ module 01, notebook 04
def sheet_01_04_yield_curves():
    beta0, beta1, beta2, tau = 0.013, -0.009, 0.004, 3.0

    def zero_rate(T):
        x = np.asarray(T, dtype=float) / tau
        L = np.where(x > 0, (1 - np.exp(-x)) / np.where(x > 0, x, 1), 1.0)
        return beta0 + beta1 * L + beta2 * (L - np.exp(-np.asarray(T) / tau))

    def forward_rate(T):
        x = np.asarray(T, dtype=float) / tau
        return beta0 + beta1 * np.exp(-x) + beta2 * x * np.exp(-x)

    def discount(T):
        return np.exp(-zero_rate(T) * np.asarray(T))

    def par_yield(T):
        t = np.arange(1, T + 1)
        return (1 - discount(T)) / discount(t).sum()

    mats = np.array([1, 2, 3, 5, 7, 10, 15, 20, 30])
    assert [round(float(v), 4) for v in zero_rate(mats)] == [0.0059, 0.0073, 0.0084, 0.0098, 0.0107, 0.0114,
                                                             0.0120, 0.0122, 0.0125]
    assert [round(float(v), 4) for v in forward_rate(mats)] == [0.0075, 0.0097, 0.0112, 0.0126, 0.0130, 0.0132,
                                                                0.0131, 0.0130, 0.0130]

    def forward_between(T1, T2):
        return (zero_rate(T2) * T2 - zero_rate(T1) * T1) / (T2 - T1)

    assert f"{zero_rate(1):.3%}" == "0.588%" and f"{forward_between(1, 2):.3%}" == "0.871%"

    rng = np.random.default_rng(42)
    coupons = np.array([0.25, 0.5, 0.75, 1.0, 1.0, 1.25, 1.5, 1.5, 1.75, 2.0]) / 100
    n_years = len(coupons)
    true_prices = np.array([coupons[k] * 100 * discount(np.arange(1, k + 2)).sum() + 100 * discount(k + 1)
                            for k in range(n_years)])
    years = np.arange(1, n_years + 1)

    def bootstrap(quoted):
        d = np.empty(n_years)
        for k in range(n_years):
            cpn = coupons[k] * 100
            d[k] = (quoted[k] - cpn * d[:k].sum()) / (cpn + 100)
        return d

    quoted = np.round(true_prices + rng.normal(0, 0.01, n_years), 2)
    z_boot = -np.log(bootstrap(quoted)) / years
    err1 = (z_boot - zero_rate(years)) * 1e4
    assert quoted[0] == 99.67 and quoted[-1] == 108.11
    assert [round(float(v), 4) for v in err1[:3]] == [-0.7951, 0.5588, -0.1017]
    quoted5 = np.round(true_prices + rng.normal(0, 0.05, n_years), 2)
    z5 = -np.log(bootstrap(quoted5)) / years
    fwd5 = np.diff(np.concatenate([[0], z5 * years]))
    err5 = (z5 - zero_rate(years)) * 1e4
    fwd_err5 = (fwd5 - np.diff(np.concatenate([[0], zero_rate(years) * years]))) * 1e4
    assert list(np.round(err5, 1)) == [-4.8, -2.0, -0.1, -1.5, -0.5, 0.8, -0.3, 0.6, -0.5, 0.0]
    assert list(np.round(fwd_err5, 1)) == [-4.8, 0.9, 3.7, -5.6, 3.3, 7.3, -6.9, 7.3, -9.7, 4.8]

    def price_from_curve(coupon, T):
        t = np.arange(1, T + 1)
        cf = np.full(T, coupon * 100.0)
        cf[-1] += 100
        return np.sum(cf * discount(t))

    def ytm(price, coupon, T):
        y = 0.01
        t = np.arange(1, T + 1)
        cf = np.full(T, coupon * 100.0)
        cf[-1] += 100
        for _ in range(50):
            y -= (np.sum(cf / (1 + y) ** t) - price) / -np.sum(t * cf / (1 + y) ** (t + 1))
        return y

    coupon_effect = {c: (price_from_curve(c, 10), ytm(price_from_curve(c, 10), c, 10)) for c in [0.0, 0.01, 0.04]}
    assert [round(v[0], 4) for v in coupon_effect.values()] == [89.2161, 98.6672, 127.0203]
    assert [round(v[1], 4) for v in coupon_effect.values()] == [0.0115, 0.0114, 0.0113]

    T_grid = np.linspace(0, 30, 30_001)
    h = T_grid[1] - T_grid[0]
    f_vals = forward_rate(T_grid)
    area = np.concatenate([[0.0], np.cumsum((f_vals[1:] + f_vals[:-1]) / 2 * h)])
    assert np.abs(area[1:] / T_grid[1:] - zero_rate(T_grid[1:])).max() < 1e-9

    beta_inv = (0.012, 0.018, -0.006, 1.5)

    def zero_ns(T, b0, b1, b2, t_):
        x = np.asarray(T, dtype=float) / t_
        L = (1 - np.exp(-x)) / x
        return b0 + b1 * L + b2 * (L - np.exp(-x))

    def fwd_ns(T, b0, b1, b2, t_):
        x = np.asarray(T, dtype=float) / t_
        return b0 + b1 * np.exp(-x) + b2 * x * np.exp(-x)

    fig = new_figure("The zero rate is the average of the forward rates up to T",
                     r"$d(T) = e^{-z(T)\,T}$,   $f(T) = \frac{d}{dT}[\,z(T)\,T\,] = z(T) + T\,z'(T)$,   "
                     r"$z(T) = \frac{1}{T}\int_0^T f(s)\,ds$")
    gs = grid(fig, top=0.84, wspace=0.3)
    T_plot = np.linspace(0.05, 30, 400)

    ax = fig.add_subplot(gs[0, 0])
    ax.plot(T_plot, zero_rate(T_plot) * 100, color=BLUE, linewidth=2.4, label="zero rate z(T)")
    ax.plot(T_plot, forward_rate(T_plot) * 100, color=ORANGE, linewidth=2.4, label="instantaneous forward f(T)")
    par_T = np.arange(1, 31)
    ax.plot(par_T, [np.log1p(par_yield(T)) * 100 for T in par_T], "o", color=AQUA, markersize=3.5,
            label="par yield (as continuous)")
    ax.plot(years, z_boot * 100, "x", color=INK, markersize=7, label="bootstrapped from 10 bonds")
    ax.set_ylim(0.2, 1.45)
    style_axes(ax, "Synthetic CHF curve (Nelson–Siegel)", "maturity (years)", "rate (% per year, continuous)",
               legend_loc="lower right", legend_size=9)

    ax = fig.add_subplot(gs[0, 1])
    T_star = 10
    s = np.linspace(0, 30, 400)
    ax.plot(s, forward_rate(s) * 100, color=ORANGE, linewidth=2.4, label="forward rate f(s)")
    mask = s <= T_star
    ax.fill_between(s[mask], 0, forward_rate(s[mask]) * 100, color=ORANGE_LIGHT, alpha=0.7,
                    label=f"area = z(10)·10 = {zero_rate(T_star) * T_star * 100:.2f} %-years")
    ax.plot([0, T_star], [zero_rate(T_star) * 100] * 2, "--", color=BLUE, linewidth=2,
            label=f"average height z(10) = {zero_rate(T_star):.3%}")
    ax.text(12, 0.5, f"d(10) = e^(−area) = {discount(T_star):.4f}", ha="left", fontsize=10.5, color=INK)
    ax.set_xlim(0, 30)
    ax.set_ylim(0, 1.75)
    style_axes(ax, "Zero rate = average forward rate", "time s (years)", "rate (% per year)",
               legend_loc="upper right", legend_size=9)

    panel(fig.add_subplot(gs[0, 2]), "Four views of one curve", [
        "Zero 0.50% (1 y), 0.70% (2 y): forward 1→2",
        "  = (0.70·2 − 0.50·1)/1 = 0.90%.",
        "Bootstrap: 1-y 0.5% at 99.90, 2-y 1% at 100.50",
        "  d(1) = 0.99403, d(2) = 0.98521, z(2) = 0.745%.",
        "",
        "Ten-year bonds priced off this curve:",
        "`  coupon   price    yield to maturity`",
        *[f"`  {c:>4.0%}  {v[0]:>8.2f}    {v[1]:.3%}`" for c, v in coupon_effect.items()],
        "Higher coupon, more weight on lower short",
        "rates: lower yield, same curve.",
    ], spacing=0.074, fontsize=11.3)

    ax = fig.add_subplot(gs[1, 0])
    ax.plot(T_plot, zero_ns(T_plot, *beta_inv) * 100, color=BLUE, linewidth=2.4, label="zero rate")
    ax.plot(T_plot, fwd_ns(T_plot, *beta_inv) * 100, color=ORANGE, linewidth=2.4, label="instantaneous forward")
    ax.axhline(beta_inv[0] * 100, color=MUTED, linestyle=":", linewidth=1.2)
    ax.text(29.5, beta_inv[0] * 100 - 0.07, "long-run level 1.2%", ha="right", fontsize=9.5, color=INK2)
    ax.set_ylim(1.08, 3.1)
    style_axes(ax, "Inverted curve: forwards below zero rates", "maturity (years)", "rate (% per year)",
               legend_loc="upper right", legend_size=9.5)

    ax = fig.add_subplot(gs[1, 1])
    width = 0.38
    ax.bar(years - width / 2, err5, width=width - 0.04, color=BLUE, label="zero rate error", zorder=2)
    ax.bar(years + width / 2, fwd_err5, width=width - 0.04, color=ORANGE, label="1-year forward error", zorder=2)
    ax.axhline(0, color=INK2, linewidth=0.9)
    ax.set_xticks(years)
    ax.grid(axis="y", zorder=0)
    ax.set_ylim(-12, 12)
    ax.set_title("Bootstrapping with price noise 0.05: forwards jagged")
    ax.set_xlabel("maturity (years)")
    ax.set_ylabel("error (basis points)")
    ax.legend(loc="upper left", fontsize=9.5, ncol=2)

    panel(fig.add_subplot(gs[1, 2]), "Finance reading", [
        "Every bond, swap or mortgage is priced with",
        "discount factors from the curve, one rate",
        "per cash-flow date, not one yield.",
        "",
        f"1-year rate {zero_rate(1):.3%}, 1y-in-1y forward {forward_between(1, 2):.3%}.",
        "Misreading: \"the market expects the SNB to",
        "hike\". A forward is a forecast plus a term",
        "premium.",
        "",
        "Bootstrapping errors are largest at the short",
        "end and get amplified in forward rates.",
    ], spacing=0.072, fontsize=11.3)
    save01(fig, name="04_yield_curves_and_forward_rates.png")


if __name__ == "__main__":
    sheet_00_01_simple_vs_log_returns()
    sheet_00_02_continuous_compounding()
    sheet_00_03_time_value_of_money()
    sheet_00_04_annualizing()
    sheet_01_01_bond_price()
    sheet_01_02_duration_and_convexity()
    sheet_01_03_taylor_approximation()
    sheet_01_04_yield_curves()
