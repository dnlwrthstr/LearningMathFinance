#!/usr/bin/env python3
"""Concept sheets for module 11 (retirement planning).

Every number is computed here from the same parameters and random seed the notebook uses (same order
of random draws), and is checked against the notebook's printed outputs with asserts.
Images are written to modules/11_retirement_planning/img/<notebook stem>.png.

Run from anywhere:  python scripts/make_module_11_concept_images.py
"""
import numpy as np
from matplotlib.patches import Rectangle
from scipy.optimize import brentq

from viz_style import (REPO, SURFACE, INK, INK2, BLUE, BLUE_LIGHT, ORANGE, AQUA, SEQ,
                       new_figure, grid, panel, save)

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


# ================================================================ 11/02: the notebook's model
CASE = {
    "start_age": 60, "pillar_3a": 100_000, "pension_fund": 1_200_000,
    "fixed_costs": 12 * 5_500, "ahv": 13 * 2_560,
    "other_pleasures": 12 * 500, "travel": 12 * 2_000, "travel_from": 65, "travel_until": 75,
    "contribution_pf": 25_000, "contribution_3a": 7_373, "interest_pf": 0.02,
    "conversion_65": 0.052, "conversion_step": 0.0015,
    "nominal_return": 0.035, "volatility": 0.08, "taxable_yield": 0.015,
    "inflation": 0.01, "final_age": 95, "wealth_tax": 0.002, "deductions": 5_000,
}
INCOME = np.array([0, 20_000, 40_000, 60_000, 80_000, 100_000, 120_000, 150_000, 200_000])
INCOME_TAX = np.array([0, 850, 3_200, 6_600, 10_800, 16_000, 21_600, 31_000, 48_750])
SHARES = np.arange(0, 1.01, 0.1)


def income_tax(x):
    return np.interp(x, INCOME, INCOME_TAX)


def real_rate(nominal, inflation):
    return (1 + nominal) / (1 + inflation) - 1


def pension_fund_at(age, p):
    balance = p["pension_fund"]
    for _ in range(age - p["start_age"]):
        balance = balance * (1 + real_rate(p["interest_pf"], p["inflation"])) + p["contribution_pf"]
    return balance


def conversion_rate(age, p):
    return p["conversion_65"] - p["conversion_step"] * (65 - age)


def ahv_contribution(wealth, pension):
    basis = wealth + 20 * pension
    return 530 + 106 * (np.floor(np.maximum(basis - 350_000, 0) / 50_000) + (basis >= 350_000))


def simulate_retirement(retirement_age, share, p, z):
    growth = (1 + real_rate(p["nominal_return"], p["inflation"])) * np.exp(p["volatility"] * z)
    pot = np.full(len(z), float(p["pillar_3a"]))
    for t in range(retirement_age - p["start_age"]):
        pot = pot * growth[:, t] + p["contribution_3a"]
    fund = pension_fund_at(retirement_age, p)
    lump_sum = share * fund
    first_pension = (fund - lump_sum) * conversion_rate(retirement_age, p)
    capital = pot - staggered_tax(pot, 1) + lump_sum - staggered_tax(lump_sum, 1)
    path, success = [capital], np.ones(len(z), dtype=bool)
    for age in range(retirement_age, p["final_age"]):
        pension = first_pension / (1 + p["inflation"]) ** (age - retirement_age)
        ahv = p["ahv"] if age >= 65 else 0
        spending = p["fixed_costs"] + p["other_pleasures"]
        if p["travel_from"] <= age < p["travel_until"]:
            spending += p["travel"]
        duties = income_tax(np.maximum(pension + ahv + p["taxable_yield"] * capital - p["deductions"], 0)) + p["wealth_tax"] * capital
        if age < 65:
            duties = duties + ahv_contribution(capital, pension)
        needed = spending + duties - pension - ahv
        success &= capital >= needed
        capital = np.maximum(capital - needed, 0) * growth[:, age - p["start_age"]]
        path.append(capital)
    return np.column_stack(path), success


def liquidity_low(path, retirement_age):
    first = 65 - retirement_age
    return np.percentile(path[:, first:first + 11], 10, axis=0).min()


def pension_irr(rate, years_paid):
    k = np.arange(years_paid)
    return brentq(lambda y: rate * np.sum((1 + y) ** -k) - 1, -0.5, 0.5)


def lifelong_income(retirement_age, share, age, p):
    pension = (1 - share) * pension_fund_at(retirement_age, p) * conversion_rate(retirement_age, p)
    gross = pension / (1 + p["inflation"]) ** (age - retirement_age) + p["ahv"]
    return gross - income_tax(max(gross - p["deductions"], 0))


def largest_cash_share(retirement_age, covered_until, p):
    return brentq(lambda s: lifelong_income(retirement_age, s, covered_until, p) - p["fixed_costs"], 0, 1)


def earliest_age(p, z):
    for age in range(60, 66):
        for share in SHARES:
            path, success = simulate_retirement(age, share, p, z)
            if success.mean() >= 0.90 and liquidity_low(path, age) >= p["fixed_costs"]:
                return age
    return None


# ================================================================ 11/02
def sheet_1102_retirement_simulation():
    p = CASE
    z = np.random.default_rng(42).standard_normal((N_PATHS, MAX_YEARS))
    ages = np.arange(60, 66)
    funds = np.array([pension_fund_at(a, p) for a in ages])
    pensions = funds * np.array([conversion_rate(a, p) for a in ages])
    pot = p["pillar_3a"]
    for _ in range(5):
        pot = pot * (1 + real_rate(p["nominal_return"], p["inflation"])) + p["contribution_3a"]
    free = pot - staggered_tax(pot, 1)
    tax = income_tax(pensions[-1] + p["ahv"] + p["taxable_yield"] * free - p["deductions"]) + p["wealth_tax"] * free
    balance = pensions[-1] + p["ahv"] - tax - p["fixed_costs"] - p["other_pleasures"] - p["travel"]
    for value, expected in [(funds[-1], "1,388,094"), (pot, "151,740"), (pensions[0], "53,400"), (pensions[-1], "72,181"),
                            (tax, "17,018"), (balance, "-7,558")]:
        check(value, ",.0f", expected)

    rate, passed = np.zeros((6, 11)), np.zeros((6, 11), dtype=bool)
    for i, age in enumerate(ages):
        for j, share in enumerate(SHARES):
            path, success = simulate_retirement(age, share, p, z)
            rate[i, j] = success.mean()
            passed[i, j] = success.mean() >= 0.90 and liquidity_low(path, age) >= p["fixed_costs"]
    for (i, j), expected in [((3, 4), "63.1%"), ((4, 2), "98.0%"), ((5, 1), "100.0%"), ((0, 10), "16.7%")]:
        check(rate[i, j], ".1%", expected)
    assert not passed[:4].any()
    assert list(np.flatnonzero(passed[4])) == [2, 3] and list(np.flatnonzero(passed[5])) == [1, 2, 3, 4, 5, 6]

    cash = {age: largest_cash_share(age, 85, p) for age in (64, 65)}
    check(cash[64], ".0%", "25%")
    check(cash[65], ".0%", "30%")

    budgets = [0, 1_000, 2_000, 3_000, 4_000]
    needed = [earliest_age({**p, "travel": 12 * b}, z) for b in budgets]
    assert needed == [62, 63, 64, 65, None]
    deaths = np.arange(75, 101)
    irr = np.array([pension_irr(p["conversion_65"], d - 65) for d in deaths])
    check(irr[deaths == 85][0], "+.1%", "+0.4%")
    check(irr[deaths == 95][0], "+.1%", "+3.4%")

    fig = new_figure("Retirement simulation: 64 is possible, 65 is safer",
                     "At 60: CHF 100,000 in pillar 3a, CHF 1.2 million in the pension fund, fixed costs CHF 5,500 a month, "
                     "travel CHF 2,000 a month from 65 to 75.   Fictional case, CHF of today.")
    gs = grid(fig, top=0.84, wspace=0.3, hspace=0.42)

    ax = fig.add_subplot(gs[0, 0])
    ax.bar(ages, pensions / 1000, color=[BLUE_LIGHT] * 5 + [BLUE], width=0.65)
    for age, value in zip(ages, pensions):
        ax.text(age, value / 1000 + 1.2, f"{value / 1000:.1f}", ha="center", fontsize=10, color=INK)
    ax.set_ylim(0, 90)
    ax.set_xlabel("retirement age")
    ax.set_ylabel("CHF thousand per year")
    ax.set_title("Full pension-fund pension by age")

    ax = fig.add_subplot(gs[0, 1])
    steps = [("fund\npension", pensions[-1], BLUE), ("AHV", p["ahv"], BLUE), ("taxes", -tax, ORANGE), ("fixed\ncosts", -p["fixed_costs"], ORANGE),
             ("other", -p["other_pleasures"], ORANGE), ("travel", -p["travel"], ORANGE)]
    level = 0
    for k, (_, amount, color) in enumerate(steps):
        ax.bar(k, amount / 1000, bottom=level / 1000, color=color, width=0.65)
        ax.text(k, max(level, level + amount) / 1000 + 2, f"{amount / 1000:+.1f}", ha="center", fontsize=10, color=INK)
        level += amount
    ax.axhline(0, color=INK2, linewidth=0.8)
    ax.set_xticks(range(len(steps)), [s[0] for s in steps], fontsize=9.5)
    ax.set_ylim(-15, 122)
    ax.set_ylabel("CHF thousand per year")
    ax.set_title(f"Budget at 65: {balance:,.0f}, paid from 3a")

    panel(fig.add_subplot(gs[0, 2]), "What is 'reasonable'? Two rules", [
        "1.  The money lasts to 95 in 90% of futures.",
        "2.  From 65 to 75, free capital is at least one",
        "     year of fixed costs in 90% of futures.",
        "",
        "Pension for the fixed costs, cash for the rest.",
        "Fixed costs covered until 85 allow as cash:",
        f"•  {cash[64]:.0%} when retiring at 64,",
        f"•  {cash[65]:.0%} when retiring at 65.",
        "",
        "Warning: fixed costs of 6,000 a month or 2%",
        "inflation push the answer beyond 65.",
    ], fontsize=12, spacing=0.083)

    ax = fig.add_subplot(gs[1, 0])
    ax.imshow(rate, cmap=SEQ, vmin=0, vmax=1, aspect="auto")
    for i in range(6):
        for j in range(11):
            ax.text(j, i, f"{rate[i, j] * 100:.0f}", ha="center", va="center", fontsize=9.5, color="white" if rate[i, j] > 0.55 else INK)
            if passed[i, j]:
                ax.add_patch(Rectangle((j - 0.46, i - 0.46), 0.92, 0.92, fill=False, edgecolor=ORANGE, linewidth=2.5))
    ax.set_xticks(range(0, 11, 2), [f"{s:.0%}" for s in SHARES[::2]])
    ax.set_yticks(range(6), ages)
    ax.set_xlabel("share of the pension fund taken as capital")
    ax.set_ylabel("retirement age")
    ax.set_title("Money lasts, in % (framed: both rules)")

    ax = fig.add_subplot(gs[1, 1])
    for age, color, light in [(62, ORANGE, "#f8c9b3"), (64, BLUE, BLUE_LIGHT)]:
        path, success = simulate_retirement(age, SHARES[3], p, z)
        q10, q50, q90 = np.percentile(path / 1000, [10, 50, 90], axis=0)
        x = np.arange(age, 96)
        ax.fill_between(x, q10, q90, color=light, alpha=0.45, linewidth=0)
        ax.plot(x, q50, color=color, linewidth=2.2, label=f"retire at {age}: lasts in {success.mean():.0%}")
    ax.axvspan(65, 75, color=AQUA, alpha=0.10, linewidth=0)
    ax.text(70, 20, "travel", ha="center", fontsize=10, color=INK2)
    ax.axhline(p["fixed_costs"] / 1000, color=INK2, linestyle="--", linewidth=1)
    ax.set_ylim(0, 760)
    ax.set_xlabel("age")
    ax.set_ylabel("free capital (CHF thousand)")
    legend(ax, loc="upper right")
    ax.set_title("30% as capital: median, 10–90% band")

    ax = fig.add_subplot(gs[1, 2])
    heights = [(n or 66) - 60 for n in needed]
    ax.bar(range(5), heights, bottom=60, color=[BLUE if n else ORANGE for n in needed], width=0.65)
    for k, n in enumerate(needed):
        ax.text(k, (n or 66) + 0.12, str(n) if n else "after 65", ha="center", fontsize=11, color=INK)
    ax.set_xticks(range(5), [f"{b:,}" for b in budgets])
    ax.set_ylim(60, 67)
    ax.set_xlabel("travel budget from 65 to 75 (CHF per month)")
    ax.set_ylabel("earliest reasonable age")
    ax.set_title("1,000 a month costs a year of work")
    save(fig, MOD11 / "img", "02_retirement_simulation.png")


if __name__ == "__main__":
    sheet_1101_retirement_planning()
    sheet_1102_retirement_simulation()
