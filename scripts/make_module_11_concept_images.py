#!/usr/bin/env python3
"""Concept sheet for module 11 (retirement planning).

Every number is computed here from the same parameters and random seed the notebook uses (same order
of random draws), and is checked against the notebook's printed outputs with asserts.
The image is written to modules/11_retirement_planning/img/<notebook stem>.png.

Run from anywhere:  python scripts/make_module_11_concept_images.py
"""
import numpy as np

from viz_style import REPO, SURFACE, INK, INK2, BLUE, BLUE_LIGHT, ORANGE, AQUA, new_figure, grid, panel, save

MOD11 = REPO / "modules" / "11_retirement_planning"

PLAN = {
    "age": 35, "retirement_age": 65, "final_age": 90,
    "spending": 84_000, "ahv": 13 * 2_520, "pension_fund": 27_240,
    "contribution_3a": 7_258, "extra_saving": 0,
    "price_growth": 0.04, "dividend_yield": 0.02, "inflation": 0.01,
    "vol_saving": 0.15, "real_return_retired": 0.025, "vol_retired": 0.08,
    "fee_3a": 0.0040, "fee_etf": 0.0020, "income_tax": 0.304, "wealth_tax": 0.0015,
    "accounts_3a": 5,
}
CAPITAL = np.array([0, 50_000, 100_000, 250_000, 500_000, 1_000_000, 2_000_000, 5_000_000])
RATE_ZH = np.array([0, 4.50, 4.88, 5.90, 7.16, 11.16, 15.77, 22.04]) / 100
N_PATHS, MAX_YEARS = 20_000, 40


# ================================================================ helpers
def check(value, fmt, expected):
    """Assert that value, formatted like the notebook printed it, equals the printed text."""
    got = format(value, fmt)
    assert got == expected, f"expected {expected}, got {got}"


def legend(ax, **kw):
    params = dict(fontsize=9, framealpha=0.92, frameon=True, facecolor=SURFACE, edgecolor="none")
    params.update(kw)
    ax.legend(**params)


# ================================================================ the notebook's model
def yearly_gaps(p):
    k = np.arange(p["final_age"] - p["retirement_age"])
    return np.maximum(p["spending"] - p["ahv"] - p["pension_fund"] / (1 + p["inflation"]) ** k, 0)


def capital_target(p):
    gap = yearly_gaps(p)
    return np.sum(gap / (1 + p["real_return_retired"]) ** np.arange(len(gap)))


def staggered_tax(capital, accounts):
    return accounts * np.interp(np.asarray(capital) / accounts, CAPITAL, CAPITAL * RATE_ZH)


def real_returns(p):
    gross = p["price_growth"] + p["dividend_yield"]
    r_3a = gross - p["fee_3a"]
    r_etf = gross - p["fee_etf"] - p["income_tax"] * p["dividend_yield"] - p["wealth_tax"]
    return (1 + r_3a) / (1 + p["inflation"]) - 1, (1 + r_etf) / (1 + p["inflation"]) - 1


def fv_factor(rate, years):
    return ((1 + rate) ** years - 1) / rate


def capital_at_retirement(p, use_3a=True):
    n = p["retirement_age"] - p["age"]
    r_3a, r_etf = real_returns(p)
    if not use_3a:
        return (p["contribution_3a"] + p["extra_saving"]) * fv_factor(r_etf, n)
    pot = p["contribution_3a"] * fv_factor(r_3a, n)
    etf = (p["income_tax"] * p["contribution_3a"] + p["extra_saving"]) * fv_factor(r_etf, n)
    return pot - staggered_tax(pot, p["accounts_3a"]) + etf


def simulate(p, z_saving, z_retired):
    r_3a, r_etf = real_returns(p)
    pot, etf = np.zeros(N_PATHS), np.zeros(N_PATHS)
    wealth = [pot + etf]
    for t in range(p["retirement_age"] - p["age"]):
        shock = np.exp(p["vol_saving"] * z_saving[:, t])
        pot = pot * (1 + r_3a) * shock + p["contribution_3a"]
        etf = etf * (1 + r_etf) * shock + p["extra_saving"] + p["income_tax"] * p["contribution_3a"]
        wealth.append(pot + etf)
    capital = pot - staggered_tax(pot, p["accounts_3a"]) + etf
    wealth[-1] = capital
    success = np.ones(N_PATHS, dtype=bool)
    for k, gap in enumerate(yearly_gaps(p)):
        success &= capital >= gap
        capital = np.maximum(capital - gap, 0) * (1 + p["real_return_retired"]) * np.exp(p["vol_retired"] * z_retired[:, k])
        wealth.append(capital)
    return np.column_stack(wealth), success


# ================================================================ 11/01
def sheet_1101_retirement_planning():
    p = PLAN
    gaps, target = yearly_gaps(p), capital_target(p)
    with_3a, etf_only = capital_at_retirement(p), capital_at_retirement(p, use_3a=False)
    r_3a, r_etf = real_returns(p)
    pot = p["contribution_3a"] * fv_factor(r_3a, 30)
    value_3a, small_etf = pot - staggered_tax(pot, 5), (1 - p["income_tax"]) * etf_only
    lead, rel_small, rel_full = with_3a - etf_only, value_3a / small_etf - 1, with_3a / etf_only - 1
    for value, fmt, expected in [
            (gaps[0], ",.0f", "24,000"), (gaps[-1], ",.0f", "29,787"), (target, ",.0f", "504,143"),
            (with_3a, ",.0f", "549,078"), (etf_only, ",.0f", "407,199"), (pot, ",.0f", "446,897"),
            (lead, ",.0f", "141,879"), (value_3a - small_etf, ",.0f", "141,879"),
            (rel_small, ".1%", "50.1%"), (rel_full, ".1%", "34.8%"),
            (staggered_tax(pot, 1), ",.0f", "31,329"), (staggered_tax(pot, 5), ",.0f", "21,607")]:
        check(value, fmt, expected)

    rng = np.random.default_rng(42)
    z_saving = rng.standard_normal((N_PATHS, MAX_YEARS))
    z_retired = rng.standard_normal((N_PATHS, MAX_YEARS))
    wealth, success = simulate(p, z_saving, z_retired)
    levers = [("inflation 2%", {"inflation": 0.02}, "39.5%"),
              ("live to 95", {"final_age": 95}, "46.7%"),
              ("one 3a account", {"accounts_3a": 1}, "55.6%"),
              ("base plan", {}, "56.9%"),
              ("no 3a fee", {"fee_3a": 0.0}, "60.2%"),
              ("retire at 67", {"retirement_age": 67}, "68.8%"),
              ("save 3,000 more", {"extra_saving": 3_000}, "74.4%"),
              ("spend 10% less", {"spending": 0.9 * p["spending"]}, "80.5%")]
    rates = []
    for _, change, expected in levers:
        rate = simulate({**p, **change}, z_saving, z_retired)[1].mean()
        check(rate, ".1%", expected)
        rates.append(rate)

    fig = new_figure("Retirement planning: goal, gap, target, saving, uncertainty, withdrawal, decision",
                     "Capital target  K = Σ Gₖ / (1 + q)ᵏ   with gap  Gₖ = spending − AHV − pension fund / (1 + π)ᵏ.   "
                     "Fictional person, CHF of today.")
    gs = grid(fig, top=0.84, wspace=0.3, hspace=0.42)

    ax = fig.add_subplot(gs[0, 0])
    ages = np.arange(65, 90)
    ahv = np.full(25, p["ahv"]) / 1000
    fund = p["pension_fund"] / (1 + p["inflation"]) ** np.arange(25) / 1000
    ax.bar(ages, ahv, color=BLUE, label="AHV (indexed)")
    ax.bar(ages, fund, bottom=ahv, color=BLUE_LIGHT, label="pension fund (fixed)")
    ax.bar(ages, gaps / 1000, bottom=ahv + fund, color=ORANGE, label="gap")
    ax.set_ylim(0, 110)
    ax.set_xlabel("age")
    ax.set_ylabel("CHF thousand per year")
    legend(ax, loc="upper center", ncol=3, fontsize=8.5, columnspacing=1.0, handlelength=1.2)
    ax.set_title(f"1–2  The gap grows: {gaps[0]:,.0f} to {gaps[-1]:,.0f}")

    ax = fig.add_subplot(gs[0, 1])
    saving_ages = np.arange(35, 66)
    for use, color, name in [(True, BLUE, "3a + refund in ETF"), (False, ORANGE, "ETF only")]:
        path = [capital_at_retirement({**p, "retirement_age": a}, use) / 1000 for a in saving_ages]
        ax.plot(saving_ages, path, color=color, linewidth=2.2, label=f"{name}: {path[-1]:,.0f}")
    ax.axhline(target / 1000, color=INK, linestyle="--", linewidth=1.2, label=f"target: {target / 1000:,.0f}")
    ax.set_xlabel("age")
    ax.set_ylabel("CHF thousand, after tax")
    ax.set_ylim(-20, 760)
    ax.grid(True)
    legend(ax, loc="upper left")
    ax.set_title("3–4  Same net saving, constant returns")

    panel(fig.add_subplot(gs[0, 2]), "One advantage, two percentages", [
        "Compare at the same net cost per year:",
        f"•  5,052:  {value_3a:,.0f} vs {small_etf:,.0f}  →  +{rel_small:.0%}",
        f"•  7,258:  {with_3a:,.0f} vs {etf_only:,.0f}  →  +{rel_full:.0%}",
        f"In francs, 3a leads by {lead:,.0f} both times.",
        "",
        "Why 3a wins: income is taxed at 30.4%,",
        f"the withdrawal at only {staggered_tax(pot, 5) / pot:.1%}.",
        "Dividends and wealth inside are untaxed.",
        "",
        "The price: the money is locked until shortly",
        "before retirement.",
    ], fontsize=12, spacing=0.083)

    ax = fig.add_subplot(gs[1, 0])
    percentiles = np.percentile(wealth / 1000, [10, 25, 50, 75, 90], axis=0)
    all_ages = np.arange(35, 91)
    ax.fill_between(all_ages, percentiles[0], percentiles[4], color=BLUE_LIGHT, alpha=0.5, linewidth=0, label="10–90% of futures")
    ax.fill_between(all_ages, percentiles[1], percentiles[3], color=BLUE_LIGHT, linewidth=0, label="25–75%")
    ax.plot(all_ages, percentiles[2], color=BLUE, linewidth=2.2, label="median")
    ax.axvline(65, color=INK2, linestyle="--", linewidth=1)
    ax.set_xlabel("age")
    ax.set_ylabel("CHF thousand")
    ax.grid(True)
    legend(ax, loc="upper left")
    ax.set_title(f"5  Random returns: it lasts in only {success.mean():.0%}")

    ax = fig.add_subplot(gs[1, 1])
    amounts = np.linspace(1_000, 1_000_000, 400)
    for accounts, color in [(1, ORANGE), (2, AQUA), (5, BLUE)]:
        ax.plot(amounts / 1000, staggered_tax(amounts, accounts) / 1000, color=color, linewidth=2.2,
                label=f"{accounts} withdrawal" + ("s" if accounts > 1 else ""))
    ax.set_xlabel("total 3a capital (CHF thousand)")
    ax.set_ylabel("total tax (CHF thousand)")
    ax.grid(True)
    legend(ax, loc="upper left")
    ax.set_title("6  Convex tax: split it (Zürich, approx.)")

    ax = fig.add_subplot(gs[1, 2])
    names = [name for name, _, _ in levers]
    colors = [INK2 if n == "base plan" else (BLUE if r > rates[3] else ORANGE) for n, r in zip(names, rates)]
    ax.barh(names, rates, color=colors, height=0.65)
    for row, rate in enumerate(rates):
        ax.text(rate + 0.012, row, f"{rate:.0%}", va="center", fontsize=10, color=INK)
    ax.tick_params(axis="y", labelsize=9.5)
    ax.set_xlim(0, 1)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1], ["0%", "25%", "50%", "75%", "100%"])
    ax.set_xlabel("futures in which the money lasts")
    ax.set_title("7  Decisions beat fine-tuning")
    save(fig, MOD11 / "img", "01_retirement_planning.png")


if __name__ == "__main__":
    sheet_1101_retirement_planning()
