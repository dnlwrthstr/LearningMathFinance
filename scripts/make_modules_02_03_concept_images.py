#!/usr/bin/env python3
"""Concept sheets for modules 02 (describing returns) and 03 (covariance and two assets).

One page per notebook that summarizes its central idea: the math result and its finance reading.
Every number is computed here from the same parameters and random seeds the notebook uses
(rng draws replayed in the notebook's order) and is checked against the notebook's printed
outputs with asserts.
Images are written to modules/02_describing_returns/img/ and modules/03_covariance_and_two_assets/img/.

Run from anywhere:  python scripts/make_modules_02_03_concept_images.py
"""
from functools import partial

import numpy as np
from matplotlib.ticker import FuncFormatter
from scipy import stats

from viz_style import (REPO, INK, INK2, MUTED, BLUE, BLUE_LIGHT, ORANGE, AQUA, GRID,
                       new_figure, grid, panel)
from viz_style import save as _save

MOD02 = REPO / "modules" / "02_describing_returns"
MOD03 = REPO / "modules" / "03_covariance_and_two_assets"
save02 = partial(_save, folder=MOD02 / "img")
save03 = partial(_save, folder=MOD03 / "img")

ORANGE_LIGHT = "#f8c9b3"
AQUA_LIGHT = "#a9e3cd"
PCT = FuncFormatter(lambda v, _: f"{v:.0%}")
PCT1 = FuncFormatter(lambda v, _: f"{v:.1%}")


# ================================================================ helpers
def finish(ax, title, xlabel, ylabel, legend_loc="best", legend_size=9.5):
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(True)
    ax.set_axisbelow(True)
    if legend_loc is not None:
        ax.legend(loc=legend_loc, fontsize=legend_size)


def moments(x):
    """02/03's moments(): z with ddof=0, reported sd with ddof=1."""
    x = np.asarray(x)
    z = (x - x.mean()) / x.std()
    return {"mean": x.mean(), "sd": x.std(ddof=1), "skewness": np.mean(z**3),
            "excess kurtosis": np.mean(z**4) - 3}


def correlated_normals(n, sigma_x, sigma_y, rho, rng):
    """03/02's helper: two standard normal draws, in this order."""
    z1 = rng.standard_normal(n)
    z2 = rng.standard_normal(n)
    return sigma_x * z1, sigma_y * (rho * z1 + np.sqrt(1 - rho**2) * z2)


def var_linear_combination(a, b, sigma_x, sigma_y, rho):
    return a**2 * sigma_x**2 + b**2 * sigma_y**2 + 2 * a * b * rho * sigma_x * sigma_y


# ================================================================ 02/01
def sheet_02_01_mean_median_mode():
    rng = np.random.default_rng(42)
    n_funds = 2000
    log_aum = rng.normal(np.log(150), 1.5, n_funds)
    aum = np.exp(log_aum)                                            # CHF million
    returns = 0.05 - 0.005 * (log_aum - log_aum.mean()) + rng.normal(0, 0.04, n_funds)

    edges = np.arange(aum.min(), aum.max() + 10, 10)
    counts, edges = np.histogram(aum, bins=edges)
    k = np.argmax(counts)
    mode_aum = (edges[k] + edges[k + 1]) / 2
    mean_aum, median_aum = aum.mean(), np.median(aum)
    assert [f"{v:.3f}" for v in (mean_aum, median_aum, mode_aum)] == ["415.110", "145.029", "15.630"]
    share_below_mean = (aum < mean_aum).mean()
    top_share = np.sort(aum)[::-1][: n_funds // 10].sum() / aum.sum()
    assert f"{share_below_mean:.1%}" == "77.8%" and f"{top_share:.1%}" == "58.0%"

    ew, aw, med_r = returns.mean(), np.average(returns, weights=aum), np.median(returns)
    assert [f"{v:.3%}" for v in (ew, aw, med_r)] == ["5.064%", "3.997%", "5.051%"]
    big = aum >= np.quantile(aum, 0.9)
    groups = {"all 2,000 funds": np.ones(n_funds, bool), "largest 10%": big, "other 90%": ~big}
    ew_g = [returns[m].mean() for m in groups.values()]
    aw_g = [np.average(returns[m], weights=aum[m]) for m in groups.values()]
    assert [f"{v:.3%}" for v in ew_g[1:] + aw_g[1:]] == ["3.858%", "5.199%", "3.465%", "4.730%"]

    peer = returns[:30].copy()
    peer_out = peer.copy()
    peer_out[0] = 3.0
    assert [f"{v:.3%}" for v in (peer.mean(), np.median(peer), peer_out.mean(), np.median(peer_out))] == \
        ["4.592%", "4.683%", "14.495%", "4.976%"]

    n_stocks, years, mu_log, vol = 1000, 20, 0.06, 0.40
    wealth = np.exp(rng.normal(mu_log * years, vol * np.sqrt(years), n_stocks))
    below = (wealth < wealth.mean()).mean()
    lost = (wealth < 1).mean()
    assert f"{wealth.mean():.2f}" == "16.84" and f"{np.median(wealth):.2f}" == "3.21"
    assert f"{below:.1%}" == "83.8%" and f"{lost:.1%}" == "25.8%"
    p_below_theory = stats.norm.cdf(vol * np.sqrt(years) / 2)
    assert f"{p_below_theory:.1%}" == "81.4%"

    fig = new_figure("Skewed data: mode < median < mean, and the mean is not the typical value",
                     r"Lognormal $X = e^Y$:  mode $e^{\mu-\sigma^2}$ < median $e^{\mu}$ < mean $e^{\mu+\sigma^2/2}$;   "
                     r"mean / median $= e^{\sigma^2/2}$ = 3.1 for fund sizes ($\sigma$ = 1.5)")
    gs = grid(fig, top=0.84)

    ax = fig.add_subplot(gs[0, 0])
    ax.hist(aum, bins=np.arange(0, 1510, 10), color=BLUE_LIGHT, zorder=2)
    for value, name, color, ls in [(mode_aum, "mode", AQUA, "-"), (median_aum, "median", INK, "--"),
                                   (mean_aum, "mean", ORANGE, "-")]:
        ax.axvline(value, color=color, linestyle=ls, linewidth=2.2, zorder=3,
                   label=f"{name}  CHF {value:,.0f} m")
    ax.set_xlim(0, 1500)
    finish(ax, "2,000 funds: AuM is right-skewed", "AuM (CHF million, CHF 10 m bins, cut at 1,500)",
           "number of funds", legend_loc="upper right")

    ax = fig.add_subplot(gs[0, 1])
    peer5 = np.array([-0.02, 0.03, 0.04, 0.05, 0.20])
    c = np.linspace(-0.05, 0.22, 400)
    sq = np.array([np.sum((peer5 - x) ** 2) for x in c])
    ab = np.array([np.sum(np.abs(peer5 - x)) for x in c])
    ax.plot(c * 100, sq / sq.min(), color=ORANGE, linewidth=2.2, label="squared error (min at mean 6%)")
    ax.plot(c * 100, ab / ab.min(), color=BLUE, linewidth=2.2, label="absolute error (min at median 4%)")
    ax.axvline(peer5.mean() * 100, color=ORANGE, linestyle="--", linewidth=1.2)
    ax.axvline(np.median(peer5) * 100, color=BLUE, linestyle="--", linewidth=1.2)
    ax.plot(peer5 * 100, np.ones(5), "o", color=INK, markersize=6, label="peer returns −2, 3, 4, 5, 20%", zorder=4)
    ax.set_ylim(0.8, 4.2)
    finish(ax, "Forecast a peer return: which loss?", "forecast c (% return)", "loss / its minimum",
           legend_loc="upper center", legend_size=9)

    panel(fig.add_subplot(gs[0, 2]), "What the fund universe shows", [
        f"Mean fund CHF {mean_aum:,.0f} m, median CHF {median_aum:,.0f} m:",
        f"  {share_below_mean:.1%} of funds are smaller than the mean;",
        f"  the largest 10% hold {top_share:.0%} of all AuM.",
        "So a CHF 200 m fund is below 'average'",
        "but larger than the typical fund.",
        "",
        "One +300% outlier among 30 peer funds:",
        f"  mean     {peer.mean():.2%}  →  {peer_out.mean():.2%}",
        f"  median   {np.median(peer):.2%}  →  {np.median(peer_out):.2%}",
        "The median is robust; the mean is not.",
    ], spacing=0.083)

    ax = fig.add_subplot(gs[1, 0])
    pos = np.arange(3)
    ax.bar(pos - 0.2, np.array(ew_g) * 100, width=0.38, color=BLUE, label="equal-weighted (average fund)", zorder=2)
    ax.bar(pos + 0.2, np.array(aw_g) * 100, width=0.38, color=ORANGE, label="asset-weighted (average franc)", zorder=2)
    for p, e, a in zip(pos, ew_g, aw_g):
        ax.text(p - 0.2, e * 100 + 0.08, f"{e:.2%}", ha="center", va="bottom", fontsize=10)
        ax.text(p + 0.2, a * 100 + 0.08, f"{a:.2%}", ha="center", va="bottom", fontsize=10)
    ax.set_xticks(pos, list(groups))
    ax.set_ylim(0, 7.2)
    finish(ax, "Peer-group return: fund or franc?", "", "annual return (%)",
           legend_loc="upper left", legend_size=9)
    ax.grid(axis="x", visible=False)

    ax = fig.add_subplot(gs[1, 1])
    ax.hist(wealth, bins=np.logspace(-2, 3, 60), color=BLUE_LIGHT, zorder=2)
    ax.set_xscale("log")
    ax.axvline(1, color=MUTED, linewidth=1.2, label=f"break-even: {lost:.1%} lost money")
    ax.axvline(np.median(wealth), color=INK, linestyle="--", linewidth=2.2,
               label=f"median CHF {np.median(wealth):.2f}")
    ax.axvline(wealth.mean(), color=ORANGE, linewidth=2.2, label=f"mean CHF {wealth.mean():.2f}")
    ax.set_ylim(0, 80)
    finish(ax, f"1,000 stocks, 20 years: {below:.1%} below the mean",
           "end wealth (CHF, log scale)", "number of stocks", legend_loc="upper left", legend_size=9)

    panel(fig.add_subplot(gs[1, 2]), "Finance reading", [
        f"Asset-weighted {aw:.2%} < equal-weighted {ew:.2%}:",
        "big funds return less here, so the average",
        "franc earned a point less than the average fund.",
        "Always say which average is reported.",
        "",
        "Stocks: log return 6% ± 40% a year, 20 years.",
        f"P(below mean) = Φ(σ√T / 2) = {p_below_theory:.1%}:",
        "the typical stock compounds far below the",
        "average stock (Bessembinder's finding).",
        "Misreading: 'the average is what I'll get'.",
    ], spacing=0.083)
    save02(fig, name="01_mean_median_mode_of_fund_returns_and_aum.png")


# ================================================================ 02/02
def sheet_02_02_volatility_units():
    rng = np.random.default_rng(42)
    periods_per_year, nu = 252, 4
    n_days = 10 * periods_per_year
    z = rng.standard_t(nu, n_days) / np.sqrt(nu / (nu - 2))
    r = 0.0003 + 0.012 * z
    prices = 100 * np.cumprod(1 + r)
    var_d, sd_d = r.var(ddof=1), r.std(ddof=1)
    assert f"{var_d:.6f}" == "0.000143" and f"{var_d * 1e4:.3f}" == "1.426" and f"{sd_d:.4%}" == "1.1942%"
    ann_vol = sd_d * np.sqrt(periods_per_year)
    assert f"{ann_vol:.2%}" == "18.96%" and f"{var_d * periods_per_year:.4f}" == "0.0359"
    assert f"{prices.std(ddof=1):.2f}" == "27.45"

    capital = 5_000_000
    lev_rows = []
    for leverage in [0.5, 1.0, 2.0, 3.0]:
        cost = (leverage - 1) * 0.02 / periods_per_year if leverage > 1 else 0.0
        r_lev = leverage * r - cost
        lev_rows.append((leverage, r_lev.std(ddof=1), r_lev.std(ddof=1) * capital))
    assert [f"{v[2]:,.0f}" for v in lev_rows] == ["29,855", "59,710", "119,420", "179,130"]

    zs = (r - r.mean()) / sd_d
    ks = np.arange(1, 6)
    observed = np.array([np.sum(np.abs(zs) > k) for k in ks])
    normal_days = 2 * stats.norm.sf(ks) * n_days
    assert observed.tolist() == [600, 118, 33, 9, 5]
    assert [f"{v:.4f}" for v in normal_days] == ["799.6225", "114.6607", "6.8035", "0.1596", "0.0014"]
    inside1, inside2 = np.mean(np.abs(zs) <= 1), np.mean(np.abs(zs) <= 2)
    years_per_4sigma = 1 / (2 * stats.norm.sf(4)) / periods_per_year

    ns = [3, 5, 12, 36, 120]
    v0, v1, s1 = [], [], []
    for n in ns:
        samples = rng.normal(0, 0.04, size=(20_000, n))
        v0.append(samples.var(axis=1, ddof=0).mean() / 0.04**2)
        v1.append(samples.var(axis=1, ddof=1).mean() / 0.04**2)
        s1.append(samples.std(axis=1, ddof=1).mean() / 0.04)
    assert [f"{v:.4f}" for v in v0] == ["0.6729", "0.8033", "0.9146", "0.9729", "0.9910"]
    assert [f"{v:.4f}" for v in v1] == ["1.0093", "1.0041", "0.9978", "1.0007", "0.9993"]
    assert [f"{v:.4f}" for v in s1] == ["0.8898", "0.9415", "0.9764", "0.9932", "0.9976"]

    mad = np.mean(np.abs(r - r.mean()))
    assert f"{mad / sd_d:.3f}" == "0.703"

    fig = new_figure("Volatility is the standard deviation of returns, and it always needs its units",
                     "sd(aX + b) = |a|·sd(X):  CHF volatility = position × return volatility,  leverage L multiplies it by L;  "
                     "annual σ = daily σ × √252;  variance is in squared units")
    gs = grid(fig, top=0.84)

    ax = fig.add_subplot(gs[0, 0])
    ax.hist(r * 100, bins=120, density=True, color=BLUE_LIGHT, zorder=2, label="10 years of daily returns")
    x = np.linspace(-8, 8, 400)
    ax.plot(x, stats.norm.pdf(x, r.mean() * 100, sd_d * 100), color=INK, linewidth=1.6,
            label="normal, same mean and sd", zorder=3)
    for k, shade in [(1, 0.22), (2, 0.10)]:
        ax.axvspan((r.mean() - k * sd_d) * 100, (r.mean() + k * sd_d) * 100, color=ORANGE, alpha=shade, zorder=1)
    ax.set_xlim(-6, 6)
    finish(ax, f"{inside1:.0%} of days within ±1 sd (normal 68%)", "daily return (%)",
           "density (per percentage point)", legend_loc="upper left", legend_size=9)
    ax.text(5.8, 0.36, f"±1 sd = ±{sd_d:.2%}\n±2 sd: {inside2:.1%} of days", ha="right", va="top",
            fontsize=9.5, color=INK2)

    ax = fig.add_subplot(gs[0, 1])
    pos = np.arange(4)
    chf = np.array([v[2] for v in lev_rows]) / 1e3
    ax.bar(pos, chf, width=0.6, color=[BLUE_LIGHT, BLUE, BLUE, ORANGE], zorder=2)
    for p, (lev, sd_l, v) in zip(pos, lev_rows):
        ax.text(p, v / 1e3 + 4, f"CHF {v:,.0f}", ha="center", va="bottom", fontsize=10)
    ax.set_xticks(pos, [f"L = {v[0]:g}\n{v[1] * np.sqrt(periods_per_year):.1%}" for v in lev_rows])
    ax.set_ylim(0, 215)
    finish(ax, "CHF 5 m capital: daily CHF volatility", "leverage L (position / capital) and annual vol on capital",
           "daily volatility (CHF thousand)", legend_loc=None)
    ax.grid(axis="x", visible=False)

    panel(fig.add_subplot(gs[0, 2]), "One fund, every unit", [
        f"daily variance  {var_d:.6f} = {var_d * 1e4:.3f} %²",
        f"daily vol       {sd_d:.2%}",
        f"annual vol      {sd_d:.2%} × √252 = {ann_vol:.2%}",
        f"annual variance {var_d * periods_per_year:.4f}  (decimal²)",
        f"CHF 5 m position: CHF {lev_rows[1][2]:,.0f} a day",
        "",
        "Rate 1.0% → 1.5%: +0.5 percentage points",
        "= +50 basis points = +50 percent.",
        f"sd of NAV prices: CHF {prices.std(ddof=1):.2f}: not a risk",
        "measure, it depends on where prices went.",
    ], spacing=0.083)

    ax = fig.add_subplot(gs[1, 0])
    ax.bar(ks - 0.2, observed, width=0.38, color=ORANGE, label="observed days (t with 4 df)", zorder=2)
    ax.bar(ks + 0.2, normal_days, width=0.38, color=BLUE, label="normal expectation", zorder=2)
    for k, o, e in zip(ks, observed, normal_days):
        ax.text(k - 0.22, o * 1.15, f"{o}", ha="center", va="bottom", fontsize=9)
        ax.text(k + 0.22, e * 1.15, f"{e:.0f}" if e >= 10 else (f"{e:.1f}" if e >= 0.1 else f"{e:.3f}"),
                ha="center", va="bottom", fontsize=9)
    ax.set_yscale("log")
    ax.set_ylim(5e-4, 5e3)
    ax.set_xticks(ks, [f"|z| > {k}" for k in ks])
    finish(ax, "Big days in 2,520: fat tails beat normal odds", "z = (r − mean) / sd",
           "number of days (log scale)", legend_loc="upper right", legend_size=9)
    ax.grid(axis="x", visible=False)

    ax = fig.add_subplot(gs[1, 1])
    ax.plot(ns, v0, "o-", color=ORANGE, linewidth=2, label="variance, divide by n")
    ax.plot(ns, v1, "o-", color=BLUE, linewidth=2, label="variance, divide by n − 1")
    ax.plot(ns, s1, "s--", color=AQUA, linewidth=1.6, label="sd, divide by n − 1")
    ax.plot(ns, (np.array(ns) - 1) / np.array(ns), color=MUTED, linestyle=":", label="(n − 1) / n")
    ax.axhline(1, color=INK, linewidth=0.8)
    ax.set_xscale("log")
    ax.set_xticks(ns, [str(n) for n in ns])
    ax.set_ylim(0.6, 1.08)
    finish(ax, "Bessel: 20,000 samples of n monthly returns", "sample size n (log scale)",
           "average estimate / true value", legend_loc="lower right", legend_size=9)

    panel(fig.add_subplot(gs[1, 2]), "Finance reading", [
        "'16% volatility' is one standard deviation,",
        "not a maximum loss: 2–3 sd years happen.",
        "",
        f"A four-sigma day: normal odds once in {years_per_4sigma:.0f} years;",
        f"here {observed[3]} such days in 10 years.",
        "",
        "Variance 4 vs 1 is twice the risk (sd 2 vs 1).",
        "Leverage scales sd by L, variance by L².",
        f"MAD / sd = {mad / sd_d:.3f} (normal 0.798):",
        "fat tails inflate sd more than MAD.",
    ], spacing=0.083)
    save02(fig, name="02_volatility_and_the_units_of_risk.png")


# ================================================================ 02/03
def bs_put(S, K, T, r, sigma):
    d1 = (np.log(S / K) + (r + sigma**2 / 2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    return K * np.exp(-r * T) * stats.norm.cdf(-d2) - S * stats.norm.cdf(-d1)


def aggregate(x, h):
    n = len(x) // h * h
    return x[:n].reshape(-1, h).sum(axis=1)


def sheet_02_03_skewness_kurtosis():
    values, probs = np.array([0.01, -0.09]), np.array([0.9, 0.1])
    mu = probs @ values
    sd = np.sqrt(probs @ (values - mu) ** 2)
    skew1, kurt1 = probs @ ((values - mu) / sd) ** 3, probs @ ((values - mu) / sd) ** 4 - 3
    assert f"{skew1:.3f}" == "-2.667" and f"{kurt1:.3f}" == "5.111"
    e2 = 0.9 * 0.008**2 + 0.1 * 0.025**2
    e4 = 0.9 * 0.008**4 + 0.1 * 0.025**4
    kurt2 = 3 * e4 / e2**2 - 3
    assert f"{kurt2:.3f}" == "5.891"

    rng = np.random.default_rng(42)
    periods_per_year = 252
    n_days = 40 * periods_per_year
    regime = np.empty(n_days, dtype=int)
    regime[0] = 0
    u = rng.uniform(size=n_days)
    for t in range(1, n_days):
        if regime[t - 1] == 0:
            regime[t] = 0 if u[t] < 0.995 else 1
        else:
            regime[t] = 1 if u[t] < 0.96 else 0
    vol = np.where(regime == 0, 0.008, 0.025)
    crash = rng.uniform(size=n_days) < 1 / 500
    jumps = np.where(crash, rng.normal(-0.05, 0.02, n_days), 0.0)
    daily = 0.0004 + vol * rng.standard_normal(n_days) + jumps
    m_daily = moments(daily)
    assert f"{regime.mean():.1%}" == "12.7%" and crash.sum() == 22
    assert f"{m_daily['skewness']:.3f}" == "-0.227" and f"{m_daily['excess kurtosis']:.3f}" == "6.189"

    shuffled = rng.permutation(daily)
    m_month, m_month_iid = moments(aggregate(daily, 21)), moments(aggregate(shuffled, 21))
    assert f"{m_month['excess kurtosis']:.3f}" == "2.936" and f"{m_month_iid['excess kurtosis']:.3f}" == "0.290"
    hs = np.array([1, 2, 5, 10, 21, 42, 63, 126])
    k_real = [moments(aggregate(daily, h))["excess kurtosis"] for h in hs]
    k_iid = [moments(aggregate(shuffled, h))["excess kurtosis"] for h in hs]

    monthly_index = aggregate(daily, 21)
    premium = bs_put(1.0, 0.95, 1 / 12, 0.005, 0.20)
    put_seller = premium - np.maximum(0.95 - np.exp(monthly_index), 0)
    m_put = moments(put_seller)
    assert f"{premium:.4%}" == "0.5694%"
    assert f"{m_put['skewness']:.3f}" == "-6.214" and f"{m_put['excess kurtosis']:.3f}" == "42.070"
    gain_share = np.mean(put_seller > 0)
    sharpe_idx = monthly_index.mean() / monthly_index.std() * np.sqrt(12)
    sharpe_put = put_seller.mean() / put_seller.std() * np.sqrt(12)
    assert f"{gain_share:.1%}" == "92.1%" and f"{put_seller.min():.2%}" == "-13.57%"
    assert f"{sharpe_idx:.2f}" == "0.33" and f"{sharpe_put:.2f}" == "0.47"
    q_normal = put_seller.mean() + stats.norm.ppf(0.01) * put_seller.std()
    q_actual = np.quantile(put_seller, 0.01)

    m_wo = moments(np.delete(daily, np.argmin(daily)))
    assert f"{m_wo['skewness']:.3f}" == "-0.165" and f"{m_wo['excess kurtosis']:.2f}" == "5.73"
    decades = [moments(w) for w in daily.reshape(4, -1)]
    assert [f"{d['excess kurtosis']:.2f}" for d in decades] == ["7.84", "4.58", "6.67", "4.95"]
    assert [f"{d['skewness']:6.2f}".strip() for d in decades] == ["-0.00", "-0.15", "-0.53", "-0.21"]

    fig = new_figure("Same volatility, different crash risk: skewness and fat tails",
                     "skew = E[z³],  excess kurtosis = E[z⁴] − 3  (normal: 0 and 0).   Changing volatility alone gives "
                     "kurt = 3E[σ⁴] / E[σ²]² ≥ 3;  iid sums: skew / √h,  excess kurt / h")
    gs = grid(fig, top=0.84)

    ax = fig.add_subplot(gs[0, 0])
    x = np.linspace(-8, 8, 800)
    ax.semilogy(x, stats.norm.pdf(x), color=INK, linewidth=2, label="normal")
    ax.semilogy(x, stats.t.pdf(x * np.sqrt(5 / 3), 5) * np.sqrt(5 / 3), color=BLUE, linewidth=2,
                label="t(5), unit variance")
    ax.semilogy(x, 0.9 * stats.norm.pdf(x, 0, 0.8 / np.sqrt(e2 * 1e4)) + 0.1 * stats.norm.pdf(x, 0, 2.5 / np.sqrt(e2 * 1e4)),
                color=ORANGE, linewidth=2, label="two regimes, each normal")
    ax.set_ylim(1e-7, 1)
    ax.set_xlim(-8, 8)
    finish(ax, "Variance 1 each; the difference is in the tails", "return in standard deviations",
           "density (log scale)", legend_loc="lower center", legend_size=9)

    ax = fig.add_subplot(gs[0, 1])
    ax.semilogx(hs, k_real, "o-", color=ORANGE, linewidth=2, label="persistent volatility regimes")
    ax.semilogx(hs, k_iid, "s-", color=BLUE, linewidth=2, label="same days shuffled (iid)")
    ax.semilogx(hs, m_daily["excess kurtosis"] / hs, "--", color=INK, linewidth=1.2, label="1/h rule")
    ax.axhline(0, color=MUTED, linewidth=0.8)
    ax.annotate(f"monthly: {m_month['excess kurtosis']:.2f} vs {m_month_iid['excess kurtosis']:.2f}",
                xy=(21, m_month["excess kurtosis"]), xytext=(24, 4.6), fontsize=9.5, color=INK2,
                arrowprops=dict(arrowstyle="-", color=MUTED))
    ax.set_xticks(hs, [str(h) for h in hs])
    finish(ax, "Excess kurtosis of h-day sums, 40 years", "horizon h (trading days, log scale)",
           "excess kurtosis", legend_loc="upper right", legend_size=9)

    panel(fig.add_subplot(gs[0, 2]), "Where shape comes from", [
        "+1% w.p. 0.9, −9% w.p. 0.1:  mean 0, σ = 3%,",
        f"  skew {skew1:.2f}, excess kurtosis {kurt1:.2f}.",
        "Calm 90% at σ 0.8%, turbulent 10% at 2.5%:",
        f"  excess kurtosis {kurt2:.2f}, each day normal.",
        "",
        f"40 simulated years (regimes + {crash.sum()} crashes):",
        f"  skew {m_daily['skewness']:.3f}, excess kurtosis {m_daily['excess kurtosis']:.2f}.",
        f"Drop the worst day: {m_wo['skewness']:.3f} and {m_wo['excess kurtosis']:.2f}.",
        "Decades of one process: kurtosis "
        f"{min(d['excess kurtosis'] for d in decades):.2f} to {max(d['excess kurtosis'] for d in decades):.2f}.",
    ], spacing=0.083)

    ax = fig.add_subplot(gs[1, 0])
    bins = np.linspace(put_seller.min(), put_seller.max(), 80)
    ax.hist(put_seller * 100, bins=bins * 100, color=BLUE_LIGHT, zorder=2, label="480 months")
    ax.axvline(q_normal * 100, color=INK, linestyle="--", linewidth=1.6,
               label=f"normal 1% quantile {q_normal:.1%}")
    ax.axvline(q_actual * 100, color=ORANGE, linewidth=2.2, label=f"actual 1% quantile {q_actual:.1%}")
    ax.set_yscale("log")
    finish(ax, "Selling 5% OTM puts, monthly", "monthly return per CHF 1 notional (%)",
           "months (log scale)", legend_loc="upper left", legend_size=9)

    ax = fig.add_subplot(gs[1, 1])
    labels = ["decade 1", "decade 2", "decade 3", "decade 4", "all 40 y", "minus\nworst day"]
    kurts = [d["excess kurtosis"] for d in decades] + [m_daily["excess kurtosis"], m_wo["excess kurtosis"]]
    skews = [d["skewness"] for d in decades] + [m_daily["skewness"], m_wo["skewness"]]
    pos = np.arange(len(labels))
    ax.bar(pos, kurts, width=0.6, color=[BLUE] * 4 + [ORANGE, ORANGE_LIGHT], zorder=2)
    for p, kv, sv in zip(pos, kurts, skews):
        ax.text(p, kv + 0.15, f"{kv:.2f}\nskew {sv:+.2f}", ha="center", va="bottom", fontsize=8.5)
    ax.set_xticks(pos, labels, fontsize=9.5)
    ax.set_ylim(0, 10.5)
    finish(ax, "Higher moments are noisy estimates", "", "excess kurtosis of daily returns", legend_loc=None)
    ax.grid(axis="x", visible=False)

    panel(fig.add_subplot(gs[1, 2]), "Finance reading: the put seller", [
        f"Wins {gain_share:.1%} of months (best +{put_seller.max():.2%}),",
        f"worst month {put_seller.min():.2%}.",
        f"skew {m_put['skewness']:.2f}, excess kurtosis {m_put['excess kurtosis']:.1f}.",
        f"Sharpe {sharpe_put:.2f} beats the index's {sharpe_idx:.2f}: volatility",
        "squares gains and losses alike and misses",
        "the asymmetry.",
        "",
        "Misreading: 'monthly data look normal, so",
        "tails don't matter'. The crash still happened",
        "inside the month. Check drawdowns and ES.",
    ], spacing=0.083)
    save02(fig, name="03_skewness_kurtosis_fat_tails.png")
    return q_normal, q_actual


# ================================================================ 02/04
def regime_returns(n_days, rng):
    regime = np.zeros(n_days, dtype=int)
    u = rng.uniform(size=n_days)
    for t in range(1, n_days):
        stay = 0.995 if regime[t - 1] == 0 else 0.96
        regime[t] = regime[t - 1] if u[t] < stay else 1 - regime[t - 1]
    vol = np.where(regime == 0, 0.008, 0.025)
    jumps = np.where(rng.uniform(size=n_days) < 1 / 500, rng.normal(-0.05, 0.02, n_days), 0.0)
    return 0.0004 + vol * rng.standard_normal(n_days) + jumps


def qq_points(x):
    z = np.sort((x - x.mean()) / x.std(ddof=1))
    p = (np.arange(1, len(z) + 1) - 0.5) / len(z)
    return stats.norm.ppf(p), z


def jarque_bera(x):
    z = (x - x.mean()) / x.std()
    S, K = np.mean(z**3), np.mean(z**4) - 3
    jb = len(x) / 6 * (S**2 + K**2 / 4)
    return S, K, jb, stats.chi2.sf(jb, 2)


def sheet_02_04_qq_plots():
    rng = np.random.default_rng(42)
    n_daily = 10 * 252
    normal_daily = rng.normal(0.0004, 0.012, n_daily)
    equity_daily = regime_returns(n_daily, rng)
    equity_monthly = regime_returns(60 * 21, rng).reshape(60, 21).sum(axis=1)
    samples = {"normal daily": normal_daily, "equity daily": equity_daily, "equity monthly": equity_monthly}

    theo, emp = qq_points(equity_daily)
    assert np.round(emp[:5], 2).tolist() == [-8.24, -5.86, -5.48, -5.02, -4.82]
    jb = {name: jarque_bera(x) for name, x in samples.items()}
    assert [f"{jb[k][2]:,.4f}" for k in samples] == ["1.0430", "4,560.1607", "2.8335"]
    assert [f"{jb[k][3]:.4f}" for k in samples] == ["0.5936", "0.0000", "0.2425"]
    assert [f"{jb[k][1]:.4f}" for k in samples] == ["0.0319", "6.5731", "0.1408"]

    def rejection_rate(draw, n, reps=2000):
        return np.mean([jarque_bera(draw(n))[3] < 0.05 for _ in range(reps)])

    ns = [24, 60, 120, 250, 1000]
    power = {"normal (size)": [], "t(5)": [], "t(10)": []}
    for n in ns:
        power["normal (size)"].append(rejection_rate(lambda m: rng.normal(size=m), n))
        power["t(5)"].append(rejection_rate(lambda m: rng.standard_t(5, m), n))
        power["t(10)"].append(rejection_rate(lambda m: rng.standard_t(10, m), n))
    assert [f"{v:.4f}" for v in power["t(5)"]] == ["0.2030", "0.4640", "0.6760", "0.9060", "1.0000"]
    assert [f"{v:.4f}" for v in power["t(10)"]] == ["0.0905", "0.1845", "0.3405", "0.4945", "0.9445"]
    assert [f"{v:.4f}" for v in power["normal (size)"]] == ["0.0305", "0.0385", "0.0370", "0.0425", "0.0525"]

    levels = [0.95, 0.99, 0.995]
    exceed = {}
    for name, x in [("normal daily", normal_daily), ("equity daily", equity_daily)]:
        exceed[name] = [int(np.sum(x < x.mean() + stats.norm.ppf(1 - lv) * x.std(ddof=1))) for lv in levels]
    assert exceed["normal daily"] == [137, 27, 13] and exceed["equity daily"] == [91, 49, 42]
    expected = [(1 - lv) * n_daily for lv in levels]

    rng.standard_t(5, n_daily)                                  # the notebook's t(5) Hill sample
    df_fit, loc_fit, scale_fit = stats.t.fit(equity_daily)
    assert f"{df_fit:.2f}" == "2.73"

    def simulation_band(n, reps=500, q=(0.025, 0.975)):
        sims = np.sort(rng.standard_normal((reps, n)), axis=1)
        sims = (sims - sims.mean(axis=1, keepdims=True)) / sims.std(axis=1, ddof=1, keepdims=True)
        return np.quantile(sims, q[0], axis=0), np.quantile(sims, q[1], axis=0)

    fig = new_figure("Are returns normal? Read the ends of the QQ plot",
                     "Plot sorted z-scores against Φ⁻¹((i − 0.5)/n): a straight line is normal, an S-shape is fat tails.   "
                     "JB = n/6 · (S² + K²/4) ≈ χ²₂, reject at 5% above 5.99")
    gs = grid(fig, top=0.84)

    titles = {"normal daily": f"Normal, n = 2,520: JB {jb['normal daily'][2]:.2f}, p = {jb['normal daily'][3]:.2f}",
              "equity daily": f"Equity daily, n = 2,520: JB {jb['equity daily'][2]:,.0f}, p ≈ 0",
              "equity monthly": f"Equity monthly, n = 60: JB {jb['equity monthly'][2]:.2f}, p = {jb['equity monthly'][3]:.2f}"}
    for col, (name, x) in enumerate(samples.items()):
        ax = fig.add_subplot(gs[0, col])
        theo, emp = qq_points(x)
        lo, hi = simulation_band(len(x))
        ax.fill_between(theo, lo, hi, color=GRID, zorder=1, label="95% band, normal samples")
        ax.plot(theo, emp, ".", color=ORANGE if name == "equity daily" else BLUE,
                markersize=4 if len(x) > 100 else 7, zorder=3, label="sample quantiles")
        lim = max(4, np.abs(emp).max() * 1.05)
        ax.plot([-lim, lim], [-lim, lim], color=INK, linewidth=0.9, zorder=2)
        ax.set_xlim(-4, 4)
        ax.set_ylim(-lim, lim)
        finish(ax, titles[name], "normal quantile", "standardized sample quantile",
               legend_loc="upper left" if col == 0 else None, legend_size=9)
        ax.title.set_fontsize(12)
    ax = fig.axes[-1]
    fig.axes[1].annotate(f"worst day {emp_min(equity_daily):.1f} sd\n(normal min ≈ −3.5)",
                         xy=(-3.54, emp_min(equity_daily)), xytext=(-1.0, -7.0), fontsize=9.5, color=INK2,
                         arrowprops=dict(arrowstyle="-", color=MUTED))

    ax = fig.add_subplot(gs[1, 0])
    colors = {"normal (size)": MUTED, "t(5)": ORANGE, "t(10)": BLUE}
    for key, vals in power.items():
        ax.semilogx(ns, vals, "o-", color=colors[key], linewidth=2, label=key)
    ax.axhline(0.05, color=INK, linestyle=":", linewidth=1, label="5% level")
    ax.annotate(f"n = 60 (5 years monthly):\nt(5) caught {power['t(5)'][1]:.0%} of the time",
                xy=(140, 0.1), fontsize=9.5, color=INK2)
    ax.set_xticks(ns, [str(n) for n in ns])
    ax.yaxis.set_major_formatter(PCT)
    finish(ax, "Jarque–Bera power: share of samples rejected", "sample size n (log scale)",
           "rejection rate", legend_loc="upper left", legend_size=9)

    ax = fig.add_subplot(gs[1, 1])
    pos = np.arange(3)
    ax.bar(pos - 0.2, expected, width=0.38, color=BLUE, label="expected if normal", zorder=2)
    ax.bar(pos + 0.2, exceed["equity daily"], width=0.38, color=ORANGE, label="equity daily, observed", zorder=2)
    for p, e, o in zip(pos, expected, exceed["equity daily"]):
        ax.text(p - 0.2, e + 2, f"{e:.1f}", ha="center", va="bottom", fontsize=10)
        ax.text(p + 0.2, o + 2, f"{o}", ha="center", va="bottom", fontsize=10)
    ax.set_xticks(pos, [f"{lv:.1%} VaR" for lv in levels])
    ax.set_ylim(0, 150)
    finish(ax, "Normal VaR exceedances over 2,520 days", "VaR level (normal, fitted mean and sd)",
           "days with a loss beyond VaR", legend_loc="upper right", legend_size=9)
    ax.grid(axis="x", visible=False)

    panel(fig.add_subplot(gs[1, 2]), "Finance reading", [
        "Daily equity: JB rejects by a mile; the worst",
        "day is 8 sd out. 99% VaR breached 49 times,",
        "not 25: the normal VaR is too optimistic in the",
        "tail and too cautious at 95% (91 vs 126).",
        "",
        f"Monthly, n = 60: p = {jb['equity monthly'][3]:.2f} means 'can't tell',",
        "not 'normal'. A t(5) passes half the time.",
        "",
        f"Student-t fit to the daily data: ν = {df_fit:.2f}.",
        "Check the tail at the horizon you use.",
    ], spacing=0.083)
    save02(fig, name="04_are_returns_normal_qq_plots_and_tail_checks.png")


def emp_min(x):
    return qq_points(x)[1][0]


# ================================================================ 03/01
def sheet_03_01_variance_of_sum_and_difference():
    rng = np.random.default_rng(42)
    n = 1_000_000
    x = rng.normal(0, 2, n)
    y = rng.normal(0, 2, n)
    assert f"{np.var(x - y):.3f}" == "7.993" and f"{np.var(x + y):.3f}" == "8.002"
    die_1 = rng.integers(1, 7, size=n)
    die_2 = rng.integers(1, 7, size=n)
    independent_sum, glued_sum = die_1 + die_2, 2 * die_1
    assert f"{independent_sum.var():.3f}" == "5.830" and f"{glued_sum.var():.3f}" == "11.672"

    fund_vol, bench_vol, rho = 0.15, 0.14, 0.98
    te = np.sqrt(var_linear_combination(1, -1, fund_vol, bench_vol, rho))
    assert f"{te:.2%}" == "3.07%"
    periods_per_year = 252
    dfv, dbv = fund_vol / np.sqrt(periods_per_year), bench_vol / np.sqrt(periods_per_year)
    cov_daily = np.array([[dfv**2, rho * dfv * dbv], [rho * dfv * dbv, dbv**2]])
    returns = rng.multivariate_normal(mean=[0.0003, 0.0003], cov=cov_daily, size=10 * periods_per_year)
    fund_r, bench_r = returns[:, 0], returns[:, 1]
    active_r = fund_r - bench_r
    ann = np.sqrt(periods_per_year)
    sim = [fund_r.std(ddof=1) * ann, bench_r.std(ddof=1) * ann, active_r.std(ddof=1) * ann]
    assert [f"{v:.2%}" for v in sim] == ["15.18%", "14.06%", "3.18%"]

    sigma = 0.20
    div = {r_: np.sqrt(var_linear_combination(0.5, 0.5, sigma, sigma, r_)) for r_ in [1.0, 0.5, 0.0, -0.5]}
    hedge = {r_: np.sqrt(var_linear_combination(1, -1, sigma, sigma, r_)) for r_ in [0.0, 0.9, 0.99]}
    assert [f"{v:.1%}" for v in div.values()] == ["20.0%", "17.3%", "14.1%", "10.0%"]
    assert [f"{v:.1%}" for v in hedge.values()] == ["28.3%", "8.9%", "2.8%"]

    fig = new_figure("Variances always add; only the covariance carries the sign",
                     r"$\mathrm{Var}(aX + bY) = a^2\sigma_X^2 + b^2\sigma_Y^2 + 2ab\,\rho\,\sigma_X\sigma_Y$.   "
                     "Sums (portfolios) want low ρ; differences (tracking error, hedges) want high ρ")
    gs = grid(fig, top=0.84)

    ax = fig.add_subplot(gs[0, 0])
    rho_grid = np.linspace(-1, 1, 201)
    ax.plot(rho_grid, np.sqrt(var_linear_combination(0.5, 0.5, sigma, sigma, rho_grid)), color=BLUE,
            linewidth=2.4, label="50/50 portfolio  σ(½X + ½Y)")
    ax.plot(rho_grid, np.sqrt(var_linear_combination(1, -1, sigma, sigma, rho_grid)), color=ORANGE,
            linewidth=2.4, label="hedged position  σ(X − Y)")
    ax.axhline(sigma, color=MUTED, linestyle="--", label="one asset, σ = 20%")
    for r_, v in div.items():
        ax.plot(r_, v, "o", color=BLUE, markersize=6)
    for r_, v in hedge.items():
        ax.plot(r_, v, "o", color=ORANGE, markersize=6)
    ax.annotate(f"uncorrelated hedge: {hedge[0.0]:.1%}", xy=(0, hedge[0.0]), xytext=(-0.97, 0.235),
                fontsize=9.5, color=INK2, arrowprops=dict(arrowstyle="-", color=MUTED))
    ax.yaxis.set_major_formatter(PCT)
    ax.set_ylim(0, 0.42)
    finish(ax, "Same formula, opposite wish (σ = 20% each)", "correlation ρ", "annual volatility",
           legend_loc="upper right", legend_size=9)

    ax = fig.add_subplot(gs[0, 1])
    faces = np.arange(2, 13)
    p_ind = np.array([np.mean(independent_sum == s) for s in faces])
    p_glu = np.array([np.mean(glued_sum == s) for s in faces])
    ax.bar(faces - 0.2, p_ind, width=0.38, color=BLUE, label=f"independent X₁ + X₂: var {independent_sum.var():.2f}",
           zorder=2)
    ax.bar(faces + 0.2, p_glu, width=0.38, color=ORANGE, label=f"glued 2X (ρ = 1): var {glued_sum.var():.2f}",
           zorder=2)
    ax.set_xticks(faces)
    ax.set_ylim(0, 0.25)
    finish(ax, "Two dice: same mean 7, double the variance", "sum of the two dice",
           "share of 1,000,000 throws", legend_loc="upper right", legend_size=9)
    ax.grid(axis="x", visible=False)

    panel(fig.add_subplot(gs[0, 2]), "The covariance term decides", [
        "Var(X − Y) = Var X + Var Y − 2 Cov(X, Y):",
        "the minus is squared away on the variances.",
        f"Var X = Var Y = 4, independent: Var(X − Y) = 8",
        f"(simulated {np.var(x - y):.3f}), not 0.",
        "",
        "Equal σ: Var(X − Y) = 2σ²(1 − ρ),",
        "zero at ρ = 1, largest (4σ²) at ρ = −1.",
        "",
        "50/50 of two 20% assets:",
        "  ρ = 1, 0.5, 0, −0.5",
        "  →  " + ", ".join(f"{v:.1%}" for v in div.values()),
    ], spacing=0.083)

    ax = fig.add_subplot(gs[1, 0])
    rr = np.linspace(0.8, 1.0, 201)
    ax.plot(rr, np.sqrt(var_linear_combination(1, -1, fund_vol, bench_vol, rr)), color=BLUE, linewidth=2.4,
            label=r"TE $= \sqrt{\sigma_F^2 + \sigma_B^2 - 2\rho\sigma_F\sigma_B}$")
    ax.axhline(abs(fund_vol - bench_vol), color=MUTED, linestyle="--", label=r"floor $|\sigma_F - \sigma_B|$ = 1%")
    ax.plot(rho, te, "o", color=ORANGE, markersize=8, zorder=4)
    ax.annotate(f"ρ = 0.98: TE {te:.2%}", xy=(rho, te), xytext=(0.81, 0.035), fontsize=10, color=INK2,
                arrowprops=dict(arrowstyle="-", color=MUTED))
    ax.yaxis.set_major_formatter(PCT)
    ax.set_ylim(0, 0.1)
    finish(ax, "Tracking error: fund 15%, benchmark 14%", "correlation fund–benchmark ρ",
           "annual tracking error", legend_loc="upper right", legend_size=9)

    ax = fig.add_subplot(gs[1, 1])
    bins = np.linspace(-4, 4, 81)
    ax.hist(fund_r * 100, bins=bins, color=BLUE_LIGHT, zorder=2, label=f"fund daily return: {sim[0]:.2%} a year")
    ax.hist(active_r * 100, bins=bins, color=ORANGE, alpha=0.75, zorder=3,
            label=f"fund − benchmark: {sim[2]:.2%} a year")
    finish(ax, "10 simulated years: two volatile streams, small gap", "daily return (%)",
           "number of days", legend_loc="upper left", legend_size=9)
    ax.title.set_fontsize(12)

    panel(fig.add_subplot(gs[1, 2]), "Finance reading", [
        f"TE {te:.2%} on a CHF 100 m mandate: in a",
        f"one-sd year about CHF {te * 100:.1f} m off the benchmark.",
        "TE under 1% against the SMI: a closet indexer.",
        "",
        "1:1 hedge, both σ = 20%:  ρ = 0, 0.9, 0.99",
        "  →  " + ", ".join(f"{v:.1%}" for v in hedge.values()),
        "Equal σ: a 1:1 hedge cuts risk only if ρ > 0.5.",
        "",
        "Misreading: 'subtracting the benchmark (or the",
        "hedge) removes its risk'. Only the co-moving part.",
    ], spacing=0.083)
    save03(fig, name="01_variance_of_sum_and_difference.png")


# ================================================================ 03/02
def sheet_03_02_correlation():
    rng = np.random.default_rng(42)
    periods_per_year = 252
    n_days = 10 * periods_per_year
    daily = lambda annual_vol: annual_vol / np.sqrt(periods_per_year)

    beta_rows = []
    for name, vol, rho in [("tech", 0.30, 0.5), ("utility", 0.10, 0.9)]:
        m, s = correlated_normals(n_days, daily(0.15), daily(vol), rho, rng)
        beta_rows.append((name, vol, rho, np.corrcoef(m, s)[0, 1], np.cov(m, s)[0, 1] / np.var(m, ddof=1)))
    assert [f"{b[3]:.3f}" for b in beta_rows] == ["0.495", "0.898"]
    assert [f"{b[4]:.3f}" for b in beta_rows] == ["0.975", "0.599"]

    market_r = rng.normal(0, 0.01, size=100_000)
    straddle = market_r**2 - 0.01**2
    c_lin, c_abs = np.corrcoef(market_r, straddle)[0, 1], np.corrcoef(np.abs(market_r), straddle)[0, 1]
    assert f"{c_lin:+.3f}" == "+0.005" and f"{c_abs:+.3f}" == "+0.935"

    n5 = 5 * periods_per_year
    level_corr, return_corr = [], []
    for _ in range(500):
        log_r = rng.normal(0.07 / periods_per_year, daily(0.20), size=(n5, 2))
        prices = 100 * np.exp(np.cumsum(log_r, axis=0))
        level_corr.append(np.corrcoef(prices[:, 0], prices[:, 1])[0, 1])
        return_corr.append(np.corrcoef(log_r[:, 0], log_r[:, 1])[0, 1])
    level_corr, return_corr = np.array(level_corr), np.array(return_corr)
    share_big = np.mean(np.abs(level_corr) > 0.5)
    assert f"{level_corr.mean():+.2f}" == "+0.17" and f"{share_big:.0%}" == "49%"
    assert f"{return_corr.mean():+.3f}" == "-0.001"

    fund_a, fund_b = correlated_normals(120, 0.04, 0.04, 0.95, rng)
    fund_a += 0.008
    fund_b += 0.003
    wealth_a, wealth_b = 1_000 * np.cumprod(1 + fund_a), 1_000 * np.cumprod(1 + fund_b)
    corr_ab = np.corrcoef(fund_a, fund_b)[0, 1]
    assert f"{corr_ab:.3f}" == "0.954" and f"{wealth_a[-1]:,.0f}" == "2,484" and f"{wealth_b[-1]:,.0f}" == "1,299"

    crisis = np.zeros(n_days, dtype=bool)
    for start, length in [(400, 80), (1300, 120), (2000, 60)]:
        crisis[start:start + length] = True
    calm_x, calm_y = correlated_normals(n_days, 0.01, 0.01, 0.2, rng)
    crisis_x, crisis_y = correlated_normals(n_days, 0.03, 0.03, 0.9, rng)
    ax_r, ay_r = np.where(crisis, crisis_x, calm_x), np.where(crisis, crisis_y, calm_y)
    full = np.corrcoef(ax_r, ay_r)[0, 1]
    calm_c = np.corrcoef(ax_r[~crisis], ay_r[~crisis])[0, 1]
    crisis_c = np.corrcoef(ax_r[crisis], ay_r[crisis])[0, 1]
    assert f"{full:.2f}" == "0.56" and f"{calm_c:.2f}" == "0.19" and f"{crisis_c:.2f}" == "0.90"
    window = 63
    rolling = np.full(n_days, np.nan)
    for t in range(window - 1, n_days):
        rolling[t] = np.corrcoef(ax_r[t - window + 1:t + 1], ay_r[t - window + 1:t + 1])[0, 1]

    z = np.arctanh(0.3)
    lo, hi = np.tanh(z - 1.96 / np.sqrt(33)), np.tanh(z + 1.96 / np.sqrt(33))
    assert f"[{lo:+.2f}, {hi:+.2f}]" == "[-0.03, +0.57]"
    sample_rhos = np.empty(10_000)
    for i in range(10_000):
        xs, ys = correlated_normals(36, 0.04, 0.04, 0.3, rng)
        sample_rhos[i] = np.corrcoef(xs, ys)[0, 1]
    assert f"{sample_rhos.std():.3f}" == "0.156" and f"{np.mean(sample_rhos < 0.1):.0%}" == "12%"

    xc, yc = correlated_normals(periods_per_year, 0.01, 0.01, 0.0, rng)
    xw, yw = np.append(xc, -0.15), np.append(yc, -0.15)
    pear = [np.corrcoef(xc, yc)[0, 1], np.corrcoef(xw, yw)[0, 1]]
    spear = [stats.spearmanr(xc, yc)[0], stats.spearmanr(xw, yw)[0]]
    assert [f"{v:+.2f}" for v in pear + spear] == ["-0.10", "+0.41", "-0.13", "-0.12"]

    fig = new_figure("Correlation measures linear co-movement of standardized returns, nothing more",
                     r"$\rho = \mathrm{Cov}(X,Y)\,/\,(\sigma_X\sigma_Y)$ discards means and volatilities.   "
                     r"Size of co-movement: $\beta = \rho\,\sigma_Y/\sigma_X$;  hedgeable share $\rho^2$;  "
                     r"95% CI $\tanh(\mathrm{artanh}\,\hat\rho \pm 1.96/\sqrt{n-3})$")
    gs = grid(fig, top=0.84)

    ax = fig.add_subplot(gs[0, 0])
    ax.scatter(market_r[:3000] * 100, straddle[:3000] * 1e4, s=5, color=BLUE, alpha=0.5, zorder=2)
    ax.axhline(0, color=MUTED, linewidth=0.8)
    ax.text(0.03, 0.95, f"ρ(market, P&L) = {c_lin:+.3f}\nρ(|market|, P&L) = {c_abs:+.3f}",
            transform=ax.transAxes, va="top", fontsize=10, color=INK)
    finish(ax, "Delta-hedged straddle: ρ ≈ 0, fully dependent", "daily market return (%)",
           "P&L (basis points of notional)", legend_loc=None)
    ax.title.set_fontsize(12)

    ax = fig.add_subplot(gs[0, 1])
    bins = np.linspace(-1, 1, 41)
    ax.hist(level_corr, bins=bins, color=ORANGE, alpha=0.8, zorder=2,
            label=f"price levels: {share_big:.0%} have |ρ| > 0.5")
    ax.hist(return_corr, bins=bins, color=BLUE, alpha=0.8, zorder=3, label="daily returns: all near 0")
    finish(ax, "500 pairs of independent assets, 5 years", "sample correlation",
           "number of pairs", legend_loc="upper left", legend_size=9)

    ax = fig.add_subplot(gs[0, 2])
    months = np.arange(1, 121)
    ax.plot(months, wealth_a, color=AQUA, linewidth=2, label=f"fund A, 0.8%/month: CHF {wealth_a[-1]:,.0f}")
    ax.plot(months, wealth_b, color=ORANGE, linewidth=2, label=f"fund B, 0.3%/month: CHF {wealth_b[-1]:,.0f}")
    ax.axhline(1000, color=MUTED, linewidth=0.8)
    finish(ax, f"Return correlation {corr_ab:.2f}, wealth ratio {wealth_a[-1] / wealth_b[-1]:.2f}",
           "month", "wealth of CHF 1,000 invested (CHF)", legend_loc="upper left", legend_size=9)

    ax = fig.add_subplot(gs[1, 0])
    days = np.arange(n_days)
    ax.fill_between(days, -0.4, 1.0, where=crisis, color=ORANGE_LIGHT, zorder=1, label="crisis regime")
    ax.plot(days, rolling, color=BLUE, linewidth=1.3, zorder=2, label="63-day rolling ρ")
    ax.axhline(full, color=INK, linestyle="--", linewidth=1.2, label=f"full sample {full:.2f}")
    ax.set_ylim(-0.4, 1.0)
    finish(ax, f"One number hides two regimes: calm {calm_c:.2f}, crisis {crisis_c:.2f}", "trading day",
           "correlation", legend_loc="lower right", legend_size=9)
    ax.title.set_fontsize(12)

    ax = fig.add_subplot(gs[1, 1])
    ax.hist(sample_rhos, bins=60, density=True, color=BLUE_LIGHT, zorder=2)
    ax.axvline(0.3, color=INK, linestyle="--", linewidth=1.5, label="true ρ = 0.3")
    ax.axvline(0, color=ORANGE, linestyle=":", linewidth=2, label="ρ = 0")
    ax.axvspan(lo, hi, color=AQUA, alpha=0.15, zorder=1, label=f"Fisher 95% CI for ρ̂ = 0.3: [{lo:.2f}, {hi:.2f}]")
    finish(ax, f"36 monthly returns: sd of ρ̂ = {sample_rhos.std():.3f}", "sample correlation",
           "density", legend_loc="upper left", legend_size=9)
    ax.set_ylim(0, 3.6)

    panel(fig.add_subplot(gs[1, 2]), "Beta, not ρ, sets the hedge size", [
        r"Market σ 15%,  $\beta = \rho\,\sigma_{stock}/\sigma_{market}$:",
        f"  tech     σ 30%, ρ 0.5  →  β = 1.0 (sim. {beta_rows[0][4]:.3f})",
        f"  utility  σ 10%, ρ 0.9  →  β = 0.6 (sim. {beta_rows[1][4]:.3f})",
        "Utility: more reliable; tech: moves more.",
        "",
        "One −15% crash day added to a year:",
        f"  Pearson {pear[0]:+.2f} → {pear[1]:+.2f},",
        f"  Spearman (ranks) {spear[0]:+.2f} → {spear[1]:+.2f}.",
        "",
        "Misreading: 'low ρ, so it diversifies'. Check",
        "returns, sample size, left tail, linearity.",
    ], spacing=0.08)
    save03(fig, name="02_correlation_and_what_it_does_not_tell_you.png")


# ================================================================ 03/03
def hedged_variance(h, sigma_s, sigma_f, rho):
    return sigma_s**2 + h**2 * sigma_f**2 - 2 * h * rho * sigma_s * sigma_f


def sheet_03_03_hedge_ratio():
    rng = np.random.default_rng(42)
    periods_per_year = 252
    value, sigma_s, sigma_f, rho = 10_000_000, 0.18, 0.15, 0.95
    contract = 12_000 * 10
    h_opt = rho * sigma_s / sigma_f
    rows = [(lab, h, h * value / contract, np.sqrt(hedged_variance(h, sigma_s, sigma_f, rho)))
            for lab, h in [("none", 0.0), ("1:1", 1.0), ("min variance", h_opt)]]
    assert [f"{r_[2]:.1f}" for r_ in rows] == ["0.0", "83.3", "95.0"]
    assert [f"{r_[3]:.4f}" for r_ in rows] == ["0.1800", "0.0600", "0.0562"]
    assert f"{rows[2][3] * value:.0f}" == "562050"

    def simulate(n):
        ds, df = sigma_s / np.sqrt(periods_per_year), sigma_f / np.sqrt(periods_per_year)
        cov = np.array([[ds**2, rho * ds * df], [rho * ds * df, df**2]])
        ret = rng.multivariate_normal(mean=[0.0, 0.0], cov=cov, size=n)
        return ret[:, 0], ret[:, 1]

    def est(s, f):
        return np.cov(s, f)[0, 1] / np.var(f, ddof=1)

    spot_r, fut_r = simulate(2 * periods_per_year)
    h_cov = est(spot_r, fut_r)
    h_ols, intercept = np.polyfit(fut_r, spot_r, deg=1)
    eff = 1 - (spot_r - h_cov * fut_r).var(ddof=1) / spot_r.var(ddof=1)
    assert f"{h_cov:.4f}" == "1.1945" and f"{h_ols:.4f}" == "1.1945" and f"{eff:.3f}" == "0.903"

    results = {}
    for label, n_est in [("63 days", 63), ("504 days", 504)]:
        trials = []
        for _ in range(2_000):
            s, f = simulate(n_est + periods_per_year)
            h_est = est(s[:n_est], f[:n_est])
            st, ft = s[n_est:], f[n_est:]
            trials.append((h_est, 1 - np.var(st - h_est * ft) / np.var(st)))
        results[label] = np.array(trials)
    assert [f"{results[k][:, 0].std():.4f}" for k in results] == ["0.0481", "0.0161"]
    assert [f"{results[k][:, 1].mean():.4f}" for k in results] == ["0.8999", "0.9016"]

    fig = new_figure(r"Minimum-variance hedge: short $h^* = \rho\,\sigma_S/\sigma_F$, the regression beta",
                     r"$V(h) = \sigma_S^2 + h^2\sigma_F^2 - 2h\rho\sigma_S\sigma_F$ is a parabola:  minimum "
                     r"$\sigma_S^2(1-\rho^2)$ at $h^* = \mathrm{Cov}(S,F)/\mathrm{Var}(F)$;  hedge effectiveness $= \rho^2$")
    gs = grid(fig, top=0.84)

    ax = fig.add_subplot(gs[0, 0])
    h_grid = np.linspace(0, 1.6, 321)
    ax.plot(h_grid, np.sqrt(hedged_variance(h_grid, sigma_s, sigma_f, rho)) * value / 1e6, color=BLUE, linewidth=2.4,
            label="σ(S − hF) in CHF")
    for (lab, h, n_c, v), color in zip(rows, [MUTED, INK, ORANGE]):
        ax.plot(h, v * value / 1e6, "o", color=color, markersize=8, zorder=4)
    ax.annotate(f"none: CHF {rows[0][3] * value / 1e6:.1f} m", xy=(0, 1.8), xytext=(0.12, 1.75), fontsize=9.5,
                color=INK2)
    ax.annotate(f"1:1, {rows[1][2]:.0f} contracts:\nCHF {rows[1][3] * value:,.0f}", xy=(1.0, 0.6),
                xytext=(0.3, 0.25), fontsize=9.5, color=INK2, arrowprops=dict(arrowstyle="-", color=MUTED))
    ax.annotate(f"h* = {h_opt:.2f}, {rows[2][2]:.0f} contracts:\nCHF {rows[2][3] * value:,.0f}",
                xy=(h_opt, rows[2][3] * value / 1e6), xytext=(1.0, 1.25), fontsize=9.5, color=ORANGE,
                arrowprops=dict(arrowstyle="-", color=ORANGE))
    ax.set_ylim(0, 2.0)
    finish(ax, "CHF 10 m portfolio, SMI futures (ρ = 0.95)", "hedge ratio h (futures value per CHF of portfolio)",
           "annual volatility (CHF million)", legend_loc="upper right", legend_size=9)

    ax = fig.add_subplot(gs[0, 1])
    rg = np.linspace(0, 1, 201)
    ax.plot(rg, np.sqrt(1 - rg**2), color=BLUE, linewidth=2.4, label="minimum variance  √(1 − ρ²)")
    ax.plot(rg, np.sqrt(2 * (1 - rg)), color=ORANGE, linewidth=2.4, label="1:1 hedge  √(2(1 − ρ))")
    ax.axhline(1, color=MUTED, linestyle="--", label="unhedged")
    for r_ in [0.9, 0.99]:
        ax.plot(r_, np.sqrt(1 - r_**2), "o", color=BLUE, markersize=6)
        ax.annotate(f"ρ = {r_}: {np.sqrt(1 - r_**2):.0%} left", xy=(r_, np.sqrt(1 - r_**2)),
                    xytext=(r_ - 0.42, np.sqrt(1 - r_**2) - 0.06 + (0.12 if r_ == 0.9 else 0)), fontsize=9.5,
                    color=INK2, arrowprops=dict(arrowstyle="-", color=MUTED))
    ax.yaxis.set_major_formatter(PCT)
    ax.set_ylim(0, 1.45)
    finish(ax, "Residual risk, equal volatilities", "correlation ρ between spot and hedge",
           "hedged vol / unhedged vol", legend_loc="upper right", legend_size=9)

    panel(fig.add_subplot(gs[0, 2]), "Example 2 in francs", [
        r"Portfolio CHF 10,000,000, $\sigma_S$ = 18%;",
        r"SMI futures $\sigma_F$ = 15%, ρ = 0.95.",
        "1 contract = 12,000 × CHF 10 = CHF 120,000.",
        "",
        f"h* = 0.95 × 18/15 = {h_opt:.2f}  →  N* = {rows[2][2]:.0f} contracts",
        f"Volatility CHF 1,800,000 → CHF {rows[2][3] * value:,.0f}",
        f"Effectiveness ρ² = {rho**2:.2%}.",
        "",
        "The portfolio is more volatile than the",
        "index, so it needs more than 1 unit per franc.",
    ], spacing=0.083)

    ax = fig.add_subplot(gs[1, 0])
    ax.scatter(fut_r * 100, spot_r * 100, s=6, color=BLUE, alpha=0.45, zorder=2, label="504 simulated days")
    xl = np.array([fut_r.min(), fut_r.max()])
    ax.plot(xl * 100, (intercept + h_ols * xl) * 100, color=ORANGE, linewidth=2.2,
            label=f"OLS slope = Cov/Var = {h_ols:.4f}", zorder=3)
    ax.plot(xl * 100, h_opt * xl * 100, color=INK, linestyle="--", linewidth=1.4, label=f"true h* = {h_opt:.2f}",
            zorder=3)
    finish(ax, f"h* is a regression slope (fit removes {eff:.1%})", "futures daily return (%)",
           "portfolio daily return (%)", legend_loc="upper left", legend_size=9)

    ax = fig.add_subplot(gs[1, 1])
    for (label, t), color in zip(results.items(), [ORANGE, BLUE]):
        ax.hist(t[:, 0], bins=60, density=True, alpha=0.7, color=color, zorder=2,
                label=f"estimated on {label}: sd {t[:, 0].std():.3f}")
    ax.axvline(h_opt, color=INK, linestyle="--", label="true h* = 1.14")
    ax.set_ylim(0, 36)
    finish(ax, "2,000 estimates of h*", "estimated hedge ratio", "density", legend_loc="upper left",
           legend_size=9)
    ax.text(0.97, 0.62, "next-year effectiveness:\n"
            + "\n".join(f"{k}: {v[:, 1].mean():.2%}" for k, v in results.items()),
            transform=ax.transAxes, va="top", ha="right", fontsize=9.5, color=INK2)

    panel(fig.add_subplot(gs[1, 2]), "Finance reading", [
        "Cross hedge: corporate bonds σ 6% with govt.",
        "bond futures σ 5%, ρ = 0.7: h* = 0.84,",
        f"effectiveness 49%: {0.06 * np.sqrt(0.51):.1%} of the 6% vol is",
        "left. That residual is basis risk.",
        "",
        "'Effectiveness 64%' means ρ = 0.8 and 60% of",
        "the volatility is still there.",
        "",
        "Misreadings: '1:1 is neutral' (it can add risk);",
        "'hedged means riskless' (only at |ρ| = 1);",
        "'h* is a constant' (re-estimate, rebalance).",
    ], spacing=0.083)
    save03(fig, name="03_minimum_variance_hedge_ratio.png")


# ================================================================ 03/04
def portfolio_stats(w, mu_a, mu_b, sigma_a, sigma_b, rho):
    w = np.asarray(w, dtype=float)
    mu_p = w * mu_a + (1 - w) * mu_b
    var_p = w**2 * sigma_a**2 + (1 - w)**2 * sigma_b**2 + 2 * w * (1 - w) * rho * sigma_a * sigma_b
    return mu_p, np.sqrt(var_p)


def min_variance_weight(sigma_a, sigma_b, rho):
    return (sigma_b**2 - rho * sigma_a * sigma_b) / (sigma_a**2 + sigma_b**2 - 2 * rho * sigma_a * sigma_b)


def sheet_03_04_two_asset_frontier():
    mu_a, sigma_a, mu_b, sigma_b, rho = 0.07, 0.16, 0.02, 0.05, 0.1
    stats_ = lambda w, r_=rho: tuple(float(v) for v in portfolio_stats(w, mu_a, mu_b, sigma_a, sigma_b, r_))
    w_mv = min_variance_weight(sigma_a, sigma_b, rho)
    mu_mv, s_mv = stats_(w_mv)
    mu_64, s_64 = stats_(0.6)
    assert f"{w_mv:.1%}" == "6.4%" and f"{mu_mv:.2%}" == "2.32%" and f"{s_mv:.1%}" == "4.9%"
    assert f"{mu_64:.1%}" == "5.0%" and f"{s_64:.1%}" == "10.0%"
    corr_list = [-0.5, 0.0, 0.3, 0.3125, 0.5, 0.9]
    assert [f"{min_variance_weight(sigma_a, sigma_b, c):+.2%}" for c in corr_list] == \
        ["+18.01%", "+8.90%", "+0.43%", "+0.00%", "-7.46%", "-34.31%"]
    w0 = sigma_b / (sigma_a + sigma_b)
    assert f"{w0:.1%}" == "23.8%" and f"{stats_(w0)[0]:.2%}" == "3.19%"
    s_neg, s_pos = stats_(0.6, -0.3)[1], stats_(0.6, 0.5)[1]
    assert f"{s_neg:.2%}" == "9.20%" and f"{s_pos:.2%}" == "10.74%"
    w_grid = np.linspace(0, 1, 100_001)
    w_target = w_grid[portfolio_stats(w_grid, mu_a, mu_b, sigma_a, sigma_b, 0.5)[1] <= 0.10].max()
    assert f"{w_target:.1%}" == "54.1%"

    rng = np.random.default_rng(42)
    periods_per_year = 12
    mu_m = np.array([mu_a, mu_b]) / periods_per_year
    sd_m = np.array([sigma_a, sigma_b]) / np.sqrt(periods_per_year)
    cov_m = np.array([[sd_m[0]**2, rho * sd_m[0] * sd_m[1]], [rho * sd_m[0] * sd_m[1], sd_m[1]**2]])
    estimates = []
    for _ in range(8):
        r = rng.multivariate_normal(mu_m, cov_m, size=120)
        estimates.append((r.mean(axis=0) * periods_per_year, r.std(axis=0, ddof=1) * np.sqrt(periods_per_year),
                          np.corrcoef(r[:, 0], r[:, 1])[0, 1]))
    assert [f"{e[0][0]:.3f}" for e in estimates] == ["0.103", "0.018", "0.132", "0.083", "0.088", "0.100", "0.088", "0.204"]
    assert [f"{e[2]:.3f}" for e in estimates] == ["-0.104", "0.075", "-0.060", "-0.098", "-0.106", "0.129", "0.269", "0.128"]
    mu_hats = [e[0][0] for e in estimates]

    fig = new_figure("Two-asset frontier: return is linear in the weight, variance quadratic, so the curve bends left",
                     r"$\mu_p = w\mu_A + (1-w)\mu_B$,   $\sigma_p^2 = w^2\sigma_A^2 + (1-w)^2\sigma_B^2 + "
                     r"2w(1-w)\rho\sigma_A\sigma_B$,   $w_{mv} = (\sigma_B^2 - \rho\sigma_A\sigma_B)\,/\,"
                     r"(\sigma_A^2 + \sigma_B^2 - 2\rho\sigma_A\sigma_B)$")
    fig.texts[0].set_fontsize(20)
    gs = grid(fig, top=0.84)

    w_long = np.linspace(0, 1, 201)
    ax = fig.add_subplot(gs[0, 0])
    corr_colors = {-1.0: AQUA, -0.5: "#5cc79f", 0.1: BLUE, 0.5: "#86b6ef", 1.0: ORANGE}
    for corr, color in corr_colors.items():
        mu_p, sigma_p = portfolio_stats(w_long, mu_a, mu_b, sigma_a, sigma_b, corr)
        ax.plot(sigma_p, mu_p, color=color, linewidth=2.2 if corr in (0.1, 1.0, -1.0) else 1.5,
                label=f"ρ = {corr:+.1f}")
    ax.plot([sigma_a, sigma_b], [mu_a, mu_b], "o", color=INK, zorder=4)
    ax.annotate("equities", (sigma_a, mu_a), textcoords="offset points", xytext=(-55, 4), fontsize=10)
    ax.annotate("bonds", (sigma_b, mu_b), textcoords="offset points", xytext=(6, -12), fontsize=10)
    ax.xaxis.set_major_formatter(PCT)
    ax.yaxis.set_major_formatter(PCT)
    ax.set_xlim(0, 0.175)
    finish(ax, "Lower ρ bends the frontier further left", "annual volatility", "annual expected return",
           legend_loc="lower right", legend_size=9)

    ax = fig.add_subplot(gs[0, 1])
    mu_p, sigma_p = portfolio_stats(w_long, mu_a, mu_b, sigma_a, sigma_b, rho)
    eff = w_long >= w_mv
    ax.plot(sigma_p[eff], mu_p[eff], color=AQUA, linewidth=2.6, label="efficient branch")
    ax.plot(sigma_p[~eff], mu_p[~eff], color=ORANGE, linewidth=2.6, linestyle="--", label="inefficient branch")
    points = [("100% bonds", 0.0, (8, -12)), ("min variance", w_mv, (8, 2)), ("60/40", 0.6, (8, -4)),
              ("100% equities", 1.0, (-88, -4))]
    for label, w, off in points:
        m, s = stats_(w)
        ax.plot(s, m, "o", color=INK, zorder=4)
        ax.annotate(f"{label}\n{m:.2%} / {s:.2%}" if label in ("min variance", "100% bonds") else label, (s, m),
                    textcoords="offset points", xytext=off, fontsize=9.5)
    ax.xaxis.set_major_formatter(PCT)
    ax.yaxis.set_major_formatter(PCT)
    ax.set_xlim(0.03, 0.175)
    ax.set_ylim(0.015, 0.075)
    finish(ax, f"Stocks 7% / 16%, bonds 2% / 5%, ρ = {rho}", "annual volatility", "annual expected return",
           legend_loc="upper left", legend_size=9)

    panel(fig.add_subplot(gs[0, 2]), "Worked numbers (annual)", [
        f"60/40: return {mu_64:.1%}, volatility {s_64:.1%}",
        "  (straight line at ρ = 1 would give 11.6%).",
        "",
        f"Min variance: {w_mv:.1%} in equities,",
        f"  return {mu_mv:.2%} at {s_mv:.2%} volatility: more",
        "  return and less risk than 100% bonds.",
        "",
        f"ρ = −1: {w0:.1%} equities is riskless at {stats_(w0)[0]:.2%},",
        "  an arbitrage, so it does not occur.",
    ], spacing=0.085)

    ax = fig.add_subplot(gs[1, 0])
    rg = np.linspace(-1, 0.95, 400)
    ax.plot(rg, min_variance_weight(sigma_a, sigma_b, rg), color=BLUE, linewidth=2.4)
    ax.axhline(0, color=INK, linewidth=0.9)
    ax.axvline(sigma_b / sigma_a, color=ORANGE, linestyle="--", linewidth=1.4,
               label=r"$\rho = \sigma_B/\sigma_A$ = 0.3125: short beyond")
    for c in corr_list:
        ax.plot(c, min_variance_weight(sigma_a, sigma_b, c), "o", color=INK, markersize=5, zorder=4)
    ax.plot(rho, w_mv, "o", color=AQUA, markersize=8, zorder=5, label=f"ρ = 0.1: {w_mv:.1%} equities")
    ax.yaxis.set_major_formatter(PCT)
    finish(ax, "Equity weight of the min-variance portfolio", "stock–bond correlation ρ", r"$w_{mv}$ in equities",
           legend_loc="lower left", legend_size=9)

    ax = fig.add_subplot(gs[1, 1])
    for i, (m, s, c) in enumerate(estimates):
        em, es = portfolio_stats(w_long, m[0], m[1], s[0], s[1], c)
        ax.plot(es, em, color=BLUE_LIGHT if i else BLUE_LIGHT, linewidth=1.6,
                label="estimated from 10 years of monthly data" if i == 0 else None)
    ax.plot(sigma_p, mu_p, color=INK, linewidth=2.6, label="true frontier")
    ax.xaxis.set_major_formatter(PCT)
    ax.yaxis.set_major_formatter(PCT)
    finish(ax, "8 independent 10-year histories", "annual volatility", "annual expected return",
           legend_loc="upper left", legend_size=9)

    panel(fig.add_subplot(gs[1, 2]), "Finance reading", [
        "'All bonds' is not the safest portfolio: at",
        "ρ = 0.1 it sits on the inefficient branch.",
        "",
        f"60/40 vol: {s_neg:.2%} at ρ = −0.3, {s_pos:.2%} at +0.5",
        f"(CHF {s_neg * 1e3:,.0f}k vs CHF {s_pos * 1e3:,.0f}k a year on CHF 1 m);",
        f"back to 10% needs {w_target:.1%} equities.",
        "",
        f"Estimated equity means: {min(mu_hats):.1%} to {max(mu_hats):.1%}",
        "(true 7%). The frontier says what not to hold,",
        "not which point to pick.",
    ], spacing=0.083)
    save03(fig, name="04_two_asset_frontier.png")


if __name__ == "__main__":
    sheet_02_01_mean_median_mode()
    sheet_02_02_volatility_units()
    q_normal, q_actual = sheet_02_03_skewness_kurtosis()
    print(f"02/03 put seller 1% quantiles: normal {q_normal:.2%}, actual {q_actual:.2%}")
    sheet_02_04_qq_plots()
    sheet_03_01_variance_of_sum_and_difference()
    sheet_03_02_correlation()
    sheet_03_03_hedge_ratio()
    sheet_03_04_two_asset_frontier()
