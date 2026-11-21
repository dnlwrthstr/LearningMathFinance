#!/usr/bin/env python3
"""Concept sheets for modules 07 (regression and factor models) and 08 (robust portfolio construction).

One page per notebook that summarizes its central idea. Every number is computed here from the same
parameters, random seeds and order of random draws the notebook uses, and is checked against the
notebook's printed outputs with asserts. Returns are decimals unless a label says %, currency CHF.
Images are written to modules/07_regression_and_factor_models/img/ and
modules/08_robust_portfolio_construction/img/.

Run from anywhere:  python scripts/make_modules_07_08_concept_images.py
"""
from functools import partial

import numpy as np
from matplotlib.ticker import FuncFormatter
from scipy import stats
from scipy.optimize import minimize

from viz_style import (REPO, SURFACE, INK, INK2, MUTED, BLUE, BLUE_LIGHT, ORANGE, AQUA, GRID,
                       new_figure, grid, panel)
from viz_style import save as _save

MOD07 = REPO / "modules" / "07_regression_and_factor_models"
MOD08 = REPO / "modules" / "08_robust_portfolio_construction"
save07 = partial(_save, folder=MOD07 / "img")
save08 = partial(_save, folder=MOD08 / "img")

ORANGE_LIGHT = "#f8c9b3"
AQUA_LIGHT = "#a9e3cd"
GRAY = "#b5b3ad"

PCT0 = FuncFormatter(lambda v, _: f"{v:.0%}")
PCT1 = FuncFormatter(lambda v, _: f"{v:.1%}")


# ================================================================ helpers
def r(value, digits):
    """Round half away from zero like the printed formats, as a float."""
    return float(f"{value:.{digits}f}")


def close(value, printed, digits):
    return abs(value - printed) <= 0.5 * 10 ** (-digits) + 1e-12


def legend(ax, **kw):
    params = dict(fontsize=9, frameon=True, framealpha=0.92, facecolor=SURFACE, edgecolor="none")
    params.update(kw)
    ax.legend(**params)


def step_hist(ax, values, bins, color, label, linewidth=1.8):
    ax.hist(values, bins=bins, histtype="step", linewidth=linewidth, color=color, label=label)


def ols(x, y):
    xc = x - x.mean(axis=-1, keepdims=True)
    yc = y - y.mean(axis=-1, keepdims=True)
    b = (xc * yc).sum(axis=-1) / (xc ** 2).sum(axis=-1)
    a = y.mean(axis=-1) - b * x.mean(axis=-1)
    return a, b


def gmv(S):
    w = np.linalg.solve(S, np.ones(S.shape[0]))
    return w / w.sum()


# the four-factor setup shared by 07/03, 07/04 and 08/02
FACTORS = ["MKT", "SMB", "HML", "MOM"]
F_MU = np.array([0.06, 0.02, 0.03, 0.05])
F_VOL = np.array([0.16, 0.08, 0.09, 0.12])
F_CORR = np.array([[1.00, 0.20, -0.10, -0.15],
                   [0.20, 1.00, 0.05, 0.00],
                   [-0.10, 0.05, 1.00, -0.30],
                   [-0.15, 0.00, -0.30, 1.00]])
SIGMA_F = np.outer(F_VOL, F_VOL) * F_CORR


def eight_asset_universe():
    """The eight asset classes of 08/01, 08/03 and 08/04 (annual, decimal, CHF investor)."""
    assets = ["Swiss eq", "global eq", "EM eq", "Swiss small caps", "CHF bonds",
              "global bonds (hedged)", "CHF corporates", "Swiss real estate"]
    n = len(assets)
    vols = np.array([0.16, 0.17, 0.22, 0.19, 0.05, 0.045, 0.06, 0.12])
    mu = np.array([0.065, 0.07, 0.08, 0.075, 0.02, 0.022, 0.028, 0.05])
    corr = np.eye(n)
    for (i, j), v in {(0, 1): 0.80, (0, 2): 0.65, (0, 3): 0.85, (1, 2): 0.75, (1, 3): 0.70,
                      (2, 3): 0.60, (4, 5): 0.75, (4, 6): 0.85, (5, 6): 0.70}.items():
        corr[i, j] = corr[j, i] = v
    for i in range(4):
        for j in range(4, 7):
            corr[i, j] = corr[j, i] = 0.25 if j == 6 else 0.10
        corr[i, 7] = corr[7, i] = 0.5
    for j in range(4, 7):
        corr[j, 7] = corr[7, j] = 0.3
    return assets, vols, mu, np.outer(vols, vols) * corr


SHORT8 = ["Swiss\neq", "global\neq", "EM\neq", "Swiss\nsmall", "CHF\nbonds", "global\nbonds",
          "CHF\ncorp", "Swiss\nreal est."]


# ================================================================ 07/01
def sheet_07_01_beta():
    rng = np.random.default_rng(42)
    mkt_mu, mkt_vol = 0.065, 0.17
    beta_true, alpha_true, idio_vol = 1.2, 0.0, 0.20

    def simulate_stock(n_obs, beta=beta_true, alpha=alpha_true, idio=idio_vol, ppy=12, n_paths=None):
        shape = (n_obs,) if n_paths is None else (n_paths, n_obs)
        x = mkt_mu / ppy + mkt_vol / np.sqrt(ppy) * rng.standard_normal(shape)
        y = alpha / ppy + beta * x + idio / np.sqrt(ppy) * rng.standard_normal(shape)
        return x, y

    # one stock, five years monthly
    x, y = simulate_stock(60)
    a_hat, b_hat = ols(x, y)
    lr = stats.linregress(x, y)
    resid = y - a_hat - b_hat * x
    idio_hat = resid.std(ddof=2) * np.sqrt(12)
    assert f"{b_hat:.4f}" == "1.1157" and f"{lr.stderr:.4f}" == "0.1510"
    assert f"{a_hat * 12:.2%}" == "-12.02%" and f"{lr.intercept_stderr * 12:.2%}" == "7.10%"
    assert f"{lr.rvalue ** 2:.3f}" == "0.485" and f"{idio_hat:.2%}" == "15.49%"

    # 5,000 histories
    X, Y = simulate_stock(60, n_paths=5_000)
    A_hat, B_hat = ols(X, Y)
    se_b_sim, se_a_sim = B_hat.std(), (A_hat * 12).std()
    se_beta, se_alpha = idio_vol / (mkt_vol * np.sqrt(60)), idio_vol / np.sqrt(5)
    assert f"{se_b_sim:.4f}" == "0.1535" and f"{se_a_sim:.4f}" == "0.0882"
    assert f"{se_beta:.4f}" == "0.1519" and f"{se_alpha:.4f}" == "0.0894"

    # zero-alpha, beta-1.2 funds: active-return test vs regression alpha
    Xf, Yf = simulate_stock(120, n_paths=1_000)
    active = Yf - Xf
    t_active = active.mean(axis=1) / (active.std(axis=1, ddof=1) / np.sqrt(120))
    Af, Bf = ols(Xf, Yf)
    res_f = Yf - Af[:, None] - Bf[:, None] * Xf
    s_eps = np.sqrt((res_f ** 2).sum(axis=1) / 118)
    sxx = ((Xf - Xf.mean(axis=1, keepdims=True)) ** 2).sum(axis=1)
    t_alpha = Af / (s_eps * np.sqrt(1 / 120 + Xf.mean(axis=1) ** 2 / sxx))
    flag_active, flag_alpha = np.mean(t_active > 1.645), np.mean(t_alpha > 1.645)
    assert f"{active.mean() * 12:.2%}" == "1.35%" and f"{flag_active:.1%}" == "8.2%"
    assert f"{flag_alpha:.1%}" == "5.2%"

    # rolling beta, true beta 0.8 then 1.3
    x1, y1 = simulate_stock(120, beta=0.8)
    x2, y2 = simulate_stock(120, beta=1.3)
    x_roll, y_roll = np.concatenate([x1, x2]), np.concatenate([y1, y2])
    true_path = np.r_[np.full(120, 0.8), np.full(120, 1.3)]

    def rolling_beta(window):
        out = np.full(x_roll.size, np.nan)
        for t in range(window, x_roll.size + 1):
            out[t - 1] = ols(x_roll[t - window:t], y_roll[t - window:t])[1]
        return out

    roll36, roll60 = rolling_beta(36), rolling_beta(60)
    assert [f"{roll36[m]:.2f}" for m in (119, 131, 239)] == ["0.66", "0.69", "1.73"]
    assert [f"{roll60[m]:.2f}" for m in (119, 131, 239)] == ["0.94", "0.99", "1.54"]

    # non-synchronous prices (daily), 1,000 histories
    days = 252

    def nonsync(lag_share=0.4, n_years=5):
        n = n_years * days + 1
        xm = mkt_mu / days + mkt_vol / np.sqrt(days) * rng.standard_normal(n)
        ys = (beta_true * ((1 - lag_share) * xm[1:] + lag_share * xm[:-1])
              + idio_vol / np.sqrt(days) * rng.standard_normal(n - 1))
        xs = xm[1:]
        same_day = ols(xs, ys)[1]
        Z = np.column_stack([np.ones(n - 2), xs[1:], xs[:-1]])
        coef = np.linalg.lstsq(Z, ys[1:], rcond=None)[0]
        xm_m = xs[: n_years * days].reshape(-1, 21).sum(axis=1)
        ym_m = ys[: n_years * days].reshape(-1, 21).sum(axis=1)
        return same_day, coef[1] + coef[2], ols(xm_m, ym_m)[1]

    ns = np.array([nonsync() for _ in range(1_000)])
    assert [f"{v:.3f}" for v in ns.mean(axis=0)] == ["0.718", "1.198", "1.177"]

    # betas regress toward 1
    true_betas = 1 + 0.3 * rng.standard_normal(500)
    b1 = np.array([ols(*simulate_stock(60, beta=b))[1] for b in true_betas])
    b2 = np.array([ols(*simulate_stock(60, beta=b))[1] for b in true_betas])
    fit12 = stats.linregress(b1, b2)
    top = b1 >= np.quantile(b1, 0.9)
    top_vals = [b1[top].mean(), b2[top].mean(), true_betas[top].mean(), (2 / 3 * b1[top] + 1 / 3).mean()]
    assert f"{fit12.slope:.2f}" == "0.75"
    assert [f"{v:.2f}" for v in top_vals] == ["1.57", "1.43", "1.44", "1.38"]

    fig = new_figure("Beta is a regression slope: precise in five years, while alpha is not",
                     r"$y_t = \alpha + \beta x_t + \varepsilon_t$ on monthly excess returns.   "
                     r"$\hat\beta = \widehat{\mathrm{Cov}}(x,y)/\widehat{\mathrm{Var}}(x)$,   "
                     r"SE$(\hat\beta)\approx\sigma_\varepsilon/(\sigma_x\sqrt{n})$,   "
                     r"SE$(\hat\alpha_{ann})\approx\sigma_{\varepsilon,ann}/\sqrt{T}$")
    gs = grid(fig, top=0.84, wspace=0.3)

    ax = fig.add_subplot(gs[0, 0])
    ax.scatter(x * 100, y * 100, s=18, color=BLUE, alpha=0.7, zorder=2, label="60 monthly excess returns")
    xx = np.linspace(x.min(), x.max(), 50)
    ax.plot(xx * 100, (a_hat + b_hat * xx) * 100, color=ORANGE, linewidth=2.4, zorder=3,
            label=rf"fitted: $\hat\beta$ = {b_hat:.2f} (SE {lr.stderr:.2f})")
    ax.plot(xx * 100, beta_true * xx * 100, color=INK, linestyle="--", linewidth=1.4, zorder=3,
            label="true: β = 1.2, α = 0")
    ax.axhline(0, color=MUTED, linewidth=0.8)
    ax.axvline(0, color=MUTED, linewidth=0.8)
    ax.grid(True)
    ax.set_xlabel("market excess return (% per month)")
    ax.set_ylabel("stock excess return (% per month)")
    ax.set_title(rf"One stock, 5 years: R² {lr.rvalue ** 2:.3f}, $\hat\alpha$ {a_hat * 12:.0%} a year")
    legend(ax, loc="upper left", fontsize=8.8)

    sub = gs[0, 1].subgridspec(1, 2, wspace=0.35)
    ax = fig.add_subplot(sub[0, 0])
    ax.hist(B_hat, bins=50, color=BLUE, alpha=0.85, zorder=2)
    ax.axvline(beta_true, color=INK, linewidth=1.4)
    ax.set_xlabel("estimated β")
    ax.set_ylabel("histories (of 5,000)")
    ax.set_title(rf"$\hat\beta$: SE {se_b_sim:.2f}" + f"\n= {se_b_sim / beta_true:.0%} of β", fontsize=12)
    ax.grid(axis="y", zorder=0)
    ax = fig.add_subplot(sub[0, 1])
    ax.hist(A_hat * 12 * 100, bins=50, color=ORANGE, alpha=0.85, zorder=2)
    ax.axvline(0, color=INK, linewidth=1.4)
    ax.set_xlabel("estimated α (% a year)")
    ax.set_title(rf"$\hat\alpha$: SE {se_a_sim * 100:.1f} points" + "\naround a true 0", fontsize=12)
    ax.grid(axis="y", zorder=0)

    panel(fig.add_subplot(gs[0, 2]), "Alpha is not outperformance", [
        "Example 3: fund 10.6%, market 8.0% a year",
        "(excess returns), β = 1.2:",
        "  raw outperformance 2.6 points,",
        "  α = 10.6% − 1.2 · 8.0% = 1.0%.",
        "On CHF 1 million: CHF 26,000 ahead of the",
        "index, but only CHF 10,000 of it is alpha.",
        "",
        f"1,000 funds with β = 1.2 and α = 0 (10 years):",
        f"  active return +{active.mean() * 12:.2%} a year, no skill;",
        f"  active-return test flags {flag_active:.1%} as skilled,",
        f"  regression-α test {flag_alpha:.1%} (nominal 5%).",
    ], fontsize=12, spacing=0.078)

    ax = fig.add_subplot(gs[1, 0])
    months = np.arange(1, 241)
    ax.plot(months, true_path, color=INK, linewidth=2, label="true β", drawstyle="steps-mid")
    ax.plot(months, roll36, color=BLUE, linewidth=1.6, label="rolling 36 months")
    ax.plot(months, roll60, color=ORANGE, linewidth=1.6, label="rolling 60 months")
    ax.axvline(120.5, color=MUTED, linestyle=":", linewidth=1)
    ax.annotate(f"month 132: 36m {roll36[131]:.2f}, 60m {roll60[131]:.2f}", (132, roll60[131]),
                xytext=(114, 1.8), fontsize=9.5, color=INK2,
                arrowprops=dict(arrowstyle="-", color=MUTED, linewidth=0.8))
    ax.set_xlim(30, 245)
    ax.set_ylim(0.35, 1.9)
    ax.grid(True)
    ax.set_xlabel("month")
    ax.set_ylabel("β")
    ax.set_title("β jumps 0.8 → 1.3: windows lag by their length")
    legend(ax, loc="upper left", fontsize=9)

    ax = fig.add_subplot(gs[1, 1])
    ax.scatter(b1, b2, s=7, color=BLUE, alpha=0.45, zorder=2, label="500 stocks")
    bb = np.linspace(b1.min(), b1.max(), 20)
    ax.plot(bb, bb, color=MUTED, linestyle=":", linewidth=1.2, label="45° line (no regression)")
    ax.plot(bb, fit12.intercept + fit12.slope * bb, color=ORANGE, linewidth=2.2,
            label=f"fit: slope {fit12.slope:.2f}")
    ax.scatter([top_vals[0]], [top_vals[1]], s=90, marker="D", color=INK, zorder=4,
               label=f"top decile: {top_vals[0]:.2f} → {top_vals[1]:.2f} (true {top_vals[2]:.2f})")
    ax.grid(True)
    ax.set_xlabel("β̂, period 1 (5 years)")
    ax.set_ylabel("β̂, period 2 (5 years)")
    ax.set_title("Extreme betas regress toward 1 (Blume)")
    legend(ax, loc="upper left", fontsize=8.8)

    panel(fig.add_subplot(gs[1, 2]), "Reading a published beta", [
        r"Variance splits: $\sigma_y^2 = \beta^2\sigma_x^2 + \sigma_\varepsilon^2$,  $R^2 = \rho^2$.",
        "β measures systematic risk only: β 0.5 with",
        "60% volatility is still a very risky stock.",
        "",
        "Daily data, 40% of the reaction a day late",
        "(true β 1.2, 1,000 histories):",
        f"  same-day β {ns[:, 0].mean():.2f}, Dimson (lags 0+1) {ns[:, 1].mean():.2f},",
        f"  monthly {ns[:, 2].mean():.2f} but {ns[:, 2].std() / ns[:, 1].std():.1f}× as noisy as Dimson.",
        "",
        r"Blume: $\beta_{adj} = \frac{2}{3}\hat\beta + \frac{1}{3}$" + f" → top decile {top_vals[3]:.2f}.",
    ], fontsize=12, spacing=0.078)
    save07(fig, name="01_beta_as_a_regression_slope.png")



# ================================================================ 07/02
def sheet_07_02_normal_equations():
    rng = np.random.default_rng(42)
    assets = ["Swiss equities", "global equities", "Swiss bonds"]
    mu = np.array([0.065, 0.07, 0.02])
    vols = np.array([0.16, 0.17, 0.05])
    corr = np.array([[1.0, 0.8, 0.1], [0.8, 1.0, 0.0], [0.1, 0.0, 1.0]])
    Sigma = np.outer(vols, vols) * corr
    rf = 0.005

    # the balanced fund: 30/30/40, 1.5% tracking error, 1% fee
    n = 120
    w_fund = np.array([0.3, 0.3, 0.4])
    alpha_fund, te_fund = -0.01, 0.015
    R = (mu - rf) / 12 + rng.standard_normal((n, 3)) @ np.linalg.cholesky(Sigma / 12).T
    y = alpha_fund / 12 + R @ w_fund + te_fund / np.sqrt(12) * rng.standard_normal(n)
    X = np.column_stack([np.ones(n), R])
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    b_inv = np.linalg.inv(X.T @ X) @ X.T @ y
    e = y - X @ b
    s2 = e @ e / (n - 4)
    se = np.sqrt(s2 * np.diag(np.linalg.inv(X.T @ X)))
    r2 = 1 - e @ e / ((y - y.mean()) @ (y - y.mean()))
    assert np.abs(b_inv - b).max() < 1e-14
    assert f"{b[0] * 12:.2%}" == "-1.05%" and f"{se[0] * 12:.2%}" == "0.49%" and f"{r2:.3f}" == "0.974"
    assert [f"{v:.4f}" for v in b[1:]] == ["0.3079", "0.2891", "0.4061"]
    assert [f"{v:.4f}" for v in se[1:]] == ["0.0153", "0.0141", "0.0318"]
    t_alpha = b[0] / se[0]
    assert f"{t_alpha:.4f}" == "-2.1252"

    H = X @ np.linalg.solve(X.T @ X, X.T)
    y_hat = H @ y
    ss_tot, ss_exp, ss_res = ((y - y.mean()) ** 2).sum(), ((y_hat - y.mean()) ** 2).sum(), (e ** 2).sum()
    assert np.allclose(H @ H, H) and f"{np.trace(H):.6f}" == "4.000000"
    assert [f"{v:.6f}" for v in (ss_tot, ss_exp, ss_res)] == ["0.088286", "0.085995", "0.002291"]

    # multicollinearity: two equity indices, 2,000 histories per correlation
    def collinear_slopes(rho, n_paths=2_000, n_obs=120):
        C = np.array([[1, rho], [rho, 1]]) * 0.16 ** 2 / 12
        L = np.linalg.cholesky(C)
        out = np.empty((n_paths, 2))
        for p in range(n_paths):
            Z = rng.standard_normal((n_obs, 2)) @ L.T
            yy = Z @ np.array([0.5, 0.5]) + 0.05 / np.sqrt(12) * rng.standard_normal(n_obs)
            out[p] = np.linalg.lstsq(np.column_stack([np.ones(n_obs), Z]), yy, rcond=None)[0][1:]
        return out

    slopes = {rho: collinear_slopes(rho) for rho in [0.0, 0.8, 0.98]}
    se1 = {rho: s[:, 0].std() for rho, s in slopes.items()}
    se_sum = {rho: s.sum(axis=1).std() for rho, s in slopes.items()}
    assert [f"{se1[k]:.3f}" for k in (0.0, 0.8, 0.98)] == ["0.030", "0.050", "0.149"]
    assert [f"{se_sum[k]:.3f}" for k in (0.0, 0.8, 0.98)] == ["0.041", "0.031", "0.029"]
    assert f"{np.corrcoef(slopes[0.98].T)[0, 1]:.3f}" == "-0.981"
    ratio = {rho: se1[rho] / se1[0.0] for rho in slopes}
    assert f"{ratio[0.8]:.3f}" == "1.680" and f"{ratio[0.98]:.3f}" == "5.039"

    # numerical accuracy: normal equations vs QR vs lstsq
    def accuracy(one_minus_rho, n_obs=500):
        rho = 1 - one_minus_rho
        z1 = rng.standard_normal(n_obs)
        z2 = rho * z1 + np.sqrt(1 - rho ** 2) * rng.standard_normal(n_obs)
        Xa = np.column_stack([np.ones(n_obs), z1, z2])
        b_true = np.array([0.1, 0.5, 0.5])
        ya = Xa @ b_true
        Qa, Ra = np.linalg.qr(Xa)
        sols = {"normal equations": np.linalg.solve(Xa.T @ Xa, Xa.T @ ya),
                "QR": np.linalg.solve(Ra, Qa.T @ ya),
                "lstsq": np.linalg.lstsq(Xa, ya, rcond=None)[0]}
        rel = {k: np.linalg.norm(v - b_true) / np.linalg.norm(b_true) for k, v in sols.items()}
        rel["cond"] = np.linalg.cond(Xa)
        return rel

    gaps = [1e-2, 1e-4, 1e-6, 1e-8, 1e-10]
    acc = [accuracy(g) for g in gaps]
    cond = np.array([a["cond"] for a in acc])
    # the notebook's text: normal equations 7e-6 at cond(X) = 1.4e5, QR and lstsq below 1e-11
    assert f"{cond[-1]:.1e}" == "1.4e+05" and f"{acc[-1]['normal equations']:.0e}" == "7e-06"
    assert max(a[k] for a in acc for k in ("QR", "lstsq")) < 1e-11

    # style analysis: weights >= 0 summing to 1
    obj = lambda w: np.sum((y - R @ w) ** 2)
    w_style = minimize(obj, np.full(3, 1 / 3), method="SLSQP", bounds=[(0, 1)] * 3,
                       constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1}]).x
    selection = y - R @ w_style
    assert [f"{v:.3f}" for v in w_style] == ["0.305", "0.289", "0.406"]
    assert f"{selection.mean() * 12:.2%}" == "-1.03%"

    fig = new_figure("Least squares projects the returns onto the regressors",
                     r"$\min_b \Vert y - Xb\Vert^2$  →  normal equations $X^\top X\hat b = X^\top y$,   "
                     r"$\mathrm{Cov}(\hat b) = \sigma^2(X^\top X)^{-1}$,   "
                     r"correlated regressors: SE × $\sqrt{\mathrm{VIF}} = 1/\sqrt{1-\rho^2}$,   "
                     r"$\kappa(X^\top X) = \kappa(X)^2$")
    gs = grid(fig, top=0.84, wspace=0.3)

    ax = fig.add_subplot(gs[0, 0])
    pos = np.arange(3)
    ax.bar(pos - 0.2, w_fund, width=0.38, color=GRAY, label="true holdings", zorder=2)
    ax.bar(pos + 0.2, b[1:], width=0.38, color=BLUE, yerr=1.96 * se[1:], capsize=5,
           error_kw=dict(ecolor=INK, linewidth=1.2), label="regression ± 1.96 SE", zorder=2)
    ax.plot(pos + 0.2, w_style, "_", color=ORANGE, markersize=26, mew=3, label="style analysis", zorder=3)
    for p, v in zip(pos, b[1:]):
        ax.text(p + 0.2, v + 1.96 * se[p + 1] + 0.012, f"{v:.1%}", ha="center", fontsize=10)
    ax.set_xticks(pos, ["Swiss\nequities", "global\nequities", "Swiss\nbonds"])
    ax.yaxis.set_major_formatter(PCT0)
    ax.set_ylim(0, 0.6)
    ax.grid(axis="y", zorder=0)
    ax.set_title(f"Balanced fund: 10 years monthly, R² {r2:.3f}")
    legend(ax, loc="upper left", fontsize=9)

    ax = fig.add_subplot(gs[0, 1])
    for rho, color in [(0.98, ORANGE), (0.8, BLUE), (0.0, AQUA)]:
        s = slopes[rho][:800]
        ax.scatter(s[:, 0], s[:, 1], s=5, alpha=0.4, color=color, zorder=2)
        ax.scatter([], [], s=25, color=color, label=f"ρ = {rho}")
    ax.plot([-0.5, 1.5], [1.5, -0.5], color=MUTED, linestyle=":", linewidth=1, label="slope 1 + slope 2 = 1")
    ax.plot(0.5, 0.5, "*", color=INK, markersize=13, zorder=4, label="true (0.5, 0.5)")
    ax.set_xlim(-0.2, 1.2)
    ax.set_ylim(-0.2, 1.2)
    ax.text(1.17, 1.17, "SE of one slope / of the sum\n" + "\n".join(
        f"ρ = {k:<4}:  {se1[k]:.3f} / {se_sum[k]:.3f}" for k in (0.0, 0.8, 0.98)),
        ha="right", va="top", fontsize=9.5, family="monospace", color=INK2)
    ax.grid(True)
    ax.set_xlabel("slope on index 1")
    ax.set_ylabel("slope on index 2")
    ax.set_title("Two correlated indices: sum known, split not")
    legend(ax, loc="lower left", fontsize=8.8)

    panel(fig.add_subplot(gs[0, 2]), "What the fund really holds", [
        "Marketed as a flexible allocation; the",
        "regression on three indices finds a fixed",
        f"{b[1]:.0%} / {b[2]:.0%} / {b[3]:.0%} mix (true 30 / 30 / 40).",
        "",
        f"Intercept {b[0] * 12:.2%} a year (t = {t_alpha:.1f}): the 1% fee.",
        f"On CHF 1 million: about CHF {round(abs(b[0]) * 12 * 1e6, -2):,.0f} a year",
        "for an exposure two index funds deliver.",
        "",
        "Projection checks: H² = H, tr H = 4, Xᵀe = 0,",
        f"SS {ss_tot:.6f} = {ss_exp:.6f} + {ss_res:.6f}.",
        f"Style weights {w_style[0]:.1%} / {w_style[1]:.1%} / {w_style[2]:.1%}.",
    ], fontsize=12, spacing=0.078)

    ax = fig.add_subplot(gs[1, 0])
    rho_grid = np.linspace(0, 0.99, 200)
    ax.plot(rho_grid, 1 / np.sqrt(1 - rho_grid ** 2), color=ORANGE, linewidth=2.2,
            label=r"$\sqrt{\mathrm{VIF}} = 1/\sqrt{1-\rho^2}$")
    rhos = [0.0, 0.8, 0.98]
    ax.plot(rhos, [ratio[k] for k in rhos], "o", color=INK, markersize=8, zorder=3,
            label="simulated SE ratio, one slope")
    ax.plot(rhos, [se_sum[k] / se_sum[0.0] for k in rhos], "s", color=AQUA, markersize=8, zorder=3,
            label="simulated SE ratio, sum of slopes")
    for k in (0.8, 0.98):
        ax.annotate(f"{ratio[k]:.2f}", (k, ratio[k]), xytext=(-34, 2), textcoords="offset points", fontsize=10)
    ax.set_yscale("log")
    ax.set_yticks([0.5, 1, 2, 5, 7], ["0.5", "1", "2", "5", "7"])
    ax.grid(True, which="both")
    ax.set_xlabel("correlation between the two regressors")
    ax.set_ylabel("SE multiplier vs ρ = 0")
    ax.set_title("Variance inflation: one slope vs their sum")
    legend(ax, loc="upper left", fontsize=9)

    ax = fig.add_subplot(gs[1, 1])
    for name, mk, color in [("normal equations", "o-", ORANGE), ("QR", "s-", BLUE), ("lstsq", "^--", AQUA)]:
        ax.loglog(cond, np.clip([a[name] for a in acc], 1e-17, None), mk, color=color, label=name)
    ax.loglog(cond, 1e-16 * cond ** 2, ":", color=MUTED, label=r"$10^{-16}\,\kappa(X)^2$")
    ax.grid(True, which="major")
    ax.set_xlabel(r"condition number $\kappa(X)$ (regressor correlation → 1)")
    ax.set_ylabel("relative error of $\\hat b$")
    ax.set_title("Never invert XᵀX: it squares the condition")
    legend(ax, loc="upper left", fontsize=9)

    panel(fig.add_subplot(gs[1, 2]), "By hand, and the misreadings", [
        "x = (2, −1, 3, 0, 1), y = (3, −2, 4, 1, 1) (%):",
        "XᵀX = [[5, 5], [5, 15]],  Xᵀy = (7, 21)",
        r"→ $\hat b$ = (0, 1.4), the Cov/Var slope of 07/01.",
        "",
        "“Negative beta to global equities, so it is short.”",
        "  With correlated regressors check SE, VIF, sum.",
        "“R² rose, so the model is better.”",
        "  R² never falls when a regressor is added.",
        "“inv(X.T @ X) @ X.T @ y is the formula.”",
        "  Fine when well conditioned, silently wrong if not.",
    ], fontsize=12, spacing=0.078)
    save07(fig, name="02_least_squares_and_the_normal_equations.png")


# ================================================================ 07/03
def sheet_07_03_multi_factor():
    rng = np.random.default_rng(42)
    n, N = 120, 50
    F = F_MU / 12 + rng.standard_normal((n, 4)) @ np.linalg.cholesky(SIGMA_F / 12).T
    B_true = np.column_stack([1 + 0.25 * rng.standard_normal(N), 0.2 + 0.4 * rng.standard_normal(N),
                              0.1 + 0.4 * rng.standard_normal(N), 0.2 * rng.standard_normal(N)]).T
    idio = np.full(N, 0.20)
    Y = F @ B_true + idio / np.sqrt(12) * rng.standard_normal((n, N))
    X = np.column_stack([np.ones(n), F])
    B_hat_full = np.linalg.pinv(X) @ Y
    alpha_hat = B_hat_full[0]
    f_bar = F.mean(axis=0) * 12
    assert [f"{v:.4f}" for v in f_bar] == ["0.0494", "-0.0121", "0.0446", "0.0585"]
    assert f"{alpha_hat.std() * 12:.2%}" == "6.07%"

    # the value fund: loadings (1.0, 0.5, 0.8, 0.0), 3% idiosyncratic vol, fee 0.5%
    beta_fund = np.array([1.0, 0.5, 0.8, 0.0])
    y_fund = -0.005 / 12 + F @ beta_fund + 0.03 / np.sqrt(12) * rng.standard_normal(n)

    def regress(Xm, yv):
        bb = np.linalg.lstsq(Xm, yv, rcond=None)[0]
        ee = yv - Xm @ bb
        se = np.sqrt(ee @ ee / (len(yv) - Xm.shape[1]) * np.diag(np.linalg.inv(Xm.T @ Xm)))
        return bb, se, 1 - ee @ ee / ((yv - yv.mean()) @ (yv - yv.mean()))

    b_capm, se_capm, r2_capm = regress(X[:, :2], y_fund)
    b_ff4, se_ff4, r2_ff4 = regress(X, y_fund)
    t_capm, t_ff4 = b_capm[0] / se_capm[0], b_ff4[0] / se_ff4[0]
    assert f"{b_capm[0] * 12:.2%}" == "2.43%" and f"{t_capm:.2f}" == "0.85" and f"{r2_capm:.3f}" == "0.764"
    assert f"{b_ff4[0] * 12:.2%}" == "-0.32%" and f"{t_ff4:.2f}" == "-0.31" and f"{r2_ff4:.3f}" == "0.972"
    assert [f"{v:.2f}" for v in b_ff4[1:]] == ["1.03", "0.52", "0.80", "-0.04"]

    # return and risk attribution
    ret_attr = np.r_[b_ff4[1:] * f_bar, b_ff4[0] * 12]
    avg_excess = y_fund.mean() * 12
    assert f"{avg_excess:.2%}" == "7.51%" and abs(ret_attr.sum() - avg_excess) < 1e-12
    Sf_hat = np.cov(F, rowvar=False) * 12
    var_idio = (y_fund - X @ b_ff4).var(ddof=5) * 12
    contrib = b_ff4[1:] * (Sf_hat @ b_ff4[1:])
    total_var = b_ff4[1:] @ Sf_hat @ b_ff4[1:] + var_idio
    risk_share = np.r_[contrib, var_idio] / total_var
    assert f"{np.sqrt(total_var):.2%}" == "18.44%"
    # the notebook's text: 5.1 market, 3.6 value, -0.6 size, -0.3 alpha; 77% / 11% / 9% / 3% of variance
    assert [f"{v * 100:.1f}" for v in ret_attr[[0, 2, 1, 4]]] == ["5.1", "3.6", "-0.6", "-0.3"]
    assert [f"{v:.0%}" for v in risk_share[[0, 2, 1, 4]]] == ["77%", "11%", "9%", "3%"]

    # GMV from sample vs factor-model covariance, 60 months, 200 repetitions
    Sigma_true = B_true.T @ SIGMA_F @ B_true + np.diag(idio ** 2)
    true_vol = lambda w: np.sqrt(w @ Sigma_true @ w)
    vol_sample, vol_factor = [], []
    for _ in range(200):
        Fs = F_MU / 12 + rng.standard_normal((60, 4)) @ np.linalg.cholesky(SIGMA_F / 12).T
        Ys = Fs @ B_true + idio / np.sqrt(12) * rng.standard_normal((60, N))
        Xs = np.column_stack([np.ones(60), Fs])
        Bs = np.linalg.pinv(Xs) @ Ys
        Es = Ys - Xs @ Bs
        S_factor = Bs[1:].T @ (np.cov(Fs, rowvar=False) * 12) @ Bs[1:] + np.diag(Es.var(axis=0, ddof=5) * 12)
        vol_sample.append(true_vol(gmv(np.cov(Ys, rowvar=False) * 12)))
        vol_factor.append(true_vol(gmv(S_factor)))
    vol_sample, vol_factor = np.array(vol_sample), np.array(vol_factor)
    gmv_opt = true_vol(gmv(Sigma_true))
    assert f"{gmv_opt:.2%}" == "9.50%" and f"{vol_sample.mean():.2%}" == "23.37%"
    assert f"{vol_factor.mean():.2%}" == "10.78%"

    fig = new_figure("A CAPM alpha can be a factor premium: regress on all the factors",
                     r"$r_{i,t} - r_f = \alpha_i + \beta_i^\top f_t + \varepsilon_{i,t}$,  $\hat B = X^+Y$ for all assets at once.   "
                     r"Return: $\bar r_p = \hat\alpha_p + \Sigma_k\,\hat\beta_{p,k}\bar f_k$.   "
                     r"Risk: $\sigma_p^2 = \beta_p^\top\Sigma_f\beta_p + \sigma_{\varepsilon,p}^2$.   "
                     r"$\Sigma \approx B^\top\Sigma_f B + D$")
    gs = grid(fig, top=0.84, wspace=0.32)

    ax = fig.add_subplot(gs[0, 0])
    vals = np.array([b_capm[0], b_ff4[0]]) * 12 * 100
    errs = 1.96 * np.array([se_capm[0], se_ff4[0]]) * 12 * 100
    ax.bar([0, 1], vals, width=0.55, color=[ORANGE, BLUE], yerr=errs, capsize=6,
           error_kw=dict(ecolor=INK, linewidth=1.2), zorder=2)
    ax.axhline(-0.5, color=INK, linestyle="--", linewidth=1.3, label="true alpha −0.5% (the fee)")
    ax.axhline(0, color=MUTED, linewidth=0.8)
    for x0, v, t, r2v in [(0, vals[0], t_capm, r2_capm), (1, vals[1], t_ff4, r2_ff4)]:
        ax.text(x0 + 0.31, v + 0.25 if v > 0 else v - 0.25, f"{v:+.2f}%\nt = {t:.2f}\nR² {r2v:.2f}",
                fontsize=10, va="bottom" if v > 0 else "top", ha="left")
    ax.set_xticks([0, 1], ["CAPM\n(market only)", "four factors\n(MKT, SMB, HML, MOM)"])
    ax.set_xlim(-0.5, 1.9)
    ax.set_ylim(-4.5, 9)
    ax.set_ylabel("alpha (% a year) ± 1.96 SE")
    ax.grid(axis="y", zorder=0)
    ax.set_title("Value fund, loadings (1.0, 0.5, 0.8, 0)")
    legend(ax, loc="upper right", fontsize=9)

    ax = fig.add_subplot(gs[0, 1])
    labels = ["MKT", "SMB", "HML", "MOM", "alpha", "total"]
    bottoms, heights, cum = [], [], 0.0
    for v in ret_attr:
        bottoms.append(cum if v >= 0 else cum + v)
        heights.append(abs(v))
        cum += v
    bottoms.append(0.0)
    heights.append(avg_excess)
    colors = [BLUE if v >= 0 else ORANGE for v in ret_attr] + [INK2]
    ax.bar(range(6), np.array(heights) * 100, bottom=np.array(bottoms) * 100, color=colors, width=0.62, zorder=2)
    for k, v in enumerate(list(ret_attr) + [avg_excess]):
        top = (bottoms[k] + heights[k]) * 100
        ax.text(k, top + 0.15, f"{v * 100:+.1f}" if k < 5 else f"{v:.2%}", ha="center", va="bottom", fontsize=10)
    ax.set_xticks(range(6), labels)
    ax.set_ylim(0, 10)
    ax.set_ylabel("% a year (excess of CHF cash)")
    ax.grid(axis="y", zorder=0)
    ax.set_title(r"Return attribution: $\hat\beta_k \times \bar f_k$, 10 years")

    ax = fig.add_subplot(gs[0, 2])
    rlabels = ["MKT", "SMB", "HML", "MOM", "idiosyncratic"]
    ax.barh(range(5), risk_share * 100, color=[BLUE] * 4 + [GRAY], height=0.6, zorder=2)
    for k, v in enumerate(risk_share):
        ax.text(max(v * 100, 0) + 1.2, k, f"{v:.1%}", va="center", fontsize=10)
    ax.set_yticks(range(5), rlabels)
    ax.invert_yaxis()
    ax.set_xlim(-2, 92)
    ax.axvline(0, color=MUTED, linewidth=0.8)
    ax.set_xlabel("share of variance (%)")
    ax.grid(axis="x", zorder=0)
    ax.set_title(f"Risk attribution (Euler), vol {np.sqrt(total_var):.1%}")

    ax = fig.add_subplot(gs[1, 0])
    growth = np.cumprod(1 + F, axis=0)
    years = np.arange(1, n + 1) / 12
    for k, (name, color) in enumerate(zip(FACTORS, [BLUE, ORANGE, AQUA, INK2])):
        ax.plot(years, growth[:, k], color=color, linewidth=1.8, label=f"{name}: {f_bar[k]:+.1%} a year")
    ax.axhline(1, color=MUTED, linewidth=0.8)
    ax.grid(True)
    ax.set_xlabel("years")
    ax.set_ylabel("value of CHF 1")
    ax.set_title("The factors in this decade (premia 6, 2, 3, 5%)")
    legend(ax, loc="upper left", fontsize=9)

    ax = fig.add_subplot(gs[1, 1])
    bins = np.linspace(0.08, max(0.56, vol_sample.max() + 0.01), 60)
    ax.hist(vol_sample, bins=bins, color=ORANGE, alpha=0.8, label=f"sample covariance: mean {vol_sample.mean():.1%}", zorder=2)
    ax.hist(vol_factor, bins=bins, color=BLUE, alpha=0.8, label=f"factor model: mean {vol_factor.mean():.1%}", zorder=2)
    ax.axvline(gmv_opt, color=INK, linewidth=1.4, label=f"true optimum {gmv_opt:.1%}")
    ax.xaxis.set_major_formatter(PCT0)
    ax.grid(axis="y", zorder=0)
    ax.set_xlabel("true annual volatility of the min-variance portfolio")
    ax.set_ylabel("repetitions (of 200)")
    ax.set_title("50 stocks, 60 months: estimate Σ two ways")
    legend(ax, loc="upper right", fontsize=9)

    chf = lambda v: ("+" if v >= 0 else "−") + f"CHF {abs(round(v * 1e6, -2)):,.0f}"
    panel(fig.add_subplot(gs[1, 2]), "What it means for the client", [
        f"Excess return {avg_excess:.2%} a year. On CHF 1 million:",
        f"  market {chf(ret_attr[0])},  value {chf(ret_attr[2])},",
        f"  size {chf(ret_attr[1])},  momentum {chf(ret_attr[3])},",
        f"  alpha {chf(ret_attr[4])} (true: the 0.5% fee).",
        "The CAPM alpha of 2.4% was value and size",
        "exposure that an index product sells cheaply.",
        "",
        "N = 500 stocks, K = 4 factors: sample Σ has",
        r"125,250 parameters, $B^\top\Sigma_f B + D$ only 2,510.",
        "",
        "Misreading: “zero four-factor alpha means no",
        "value added”: it was replicable, if cheaply.",
    ], fontsize=12, spacing=0.074)
    save07(fig, name="03_multi_factor_models_and_return_attribution.png")


# ================================================================ 07/04
def sheet_07_04_pca():
    rng = np.random.default_rng(42)
    n, N = 120, 50
    F = F_MU / 12 + rng.standard_normal((n, 4)) @ np.linalg.cholesky(SIGMA_F / 12).T
    B_true = np.column_stack([1 + 0.25 * rng.standard_normal(N), 0.2 + 0.4 * rng.standard_normal(N),
                              0.1 + 0.4 * rng.standard_normal(N), 0.2 * rng.standard_normal(N)]).T
    idio = np.full(N, 0.20)
    Y = F @ B_true + idio / np.sqrt(12) * rng.standard_normal((n, N))
    Sigma_true = B_true.T @ SIGMA_F @ B_true + np.diag(idio ** 2)
    Yc = Y - Y.mean(axis=0)
    S_hat = Yc.T @ Yc / (n - 1) * 12
    lam, V = np.linalg.eigh(S_hat)
    lam, V = lam[::-1], V[:, ::-1]
    s_svd = np.linalg.svd(Yc, compute_uv=False)
    assert np.allclose(lam, s_svd ** 2 / (n - 1) * 12)
    share = lam / lam.sum()
    assert [f"{v:.1f}" for v in share[:6] * 100] == ["41.0", "3.6", "3.2", "2.8", "2.5", "2.3"]
    assert f"{share[:4].sum():.1%}" == "50.6%"
    V = V * np.sign(V.sum(axis=0))
    P = Yc @ V[:, :4]
    corr_pc1_mkt = np.corrcoef(P[:, 0], F[:, 0])[0, 1]
    corr_load = np.corrcoef(V[:, 0], B_true[0])[0, 1]
    assert f"{corr_pc1_mkt:.3f}" == "0.979" and f"{corr_load:.3f}" == "0.913"

    d = np.sqrt(np.diag(S_hat))
    lam_c = np.sort(np.linalg.eigvalsh(S_hat / np.outer(d, d)))[::-1]
    q = N / n
    lam_plus, lam_minus = (1 + np.sqrt(q)) ** 2, (1 - np.sqrt(q)) ** 2
    Z = rng.standard_normal((n, N))
    lam_noise = np.sort(np.linalg.eigvalsh(np.corrcoef(Z, rowvar=False)))[::-1]
    assert f"{lam_plus:.3f}" == "2.708" and [f"{v:.2f}" for v in lam_c[:3]] == ["19.28", "1.93", "1.63"]
    assert f"{lam_noise[0]:.2f}" == "2.51" and np.sum(lam_c > lam_plus) == 1

    # statistical factor model vs sample vs known factors, 60 months, 200 repetitions
    def pca_cov(S, K):
        l_s, v_s = np.linalg.eigh(S)
        l_s, v_s = l_s[::-1], v_s[:, ::-1]
        S_K = v_s[:, :K] @ np.diag(l_s[:K]) @ v_s[:, :K].T
        return S_K + np.diag(np.diag(S - S_K))

    true_vol = lambda w: np.sqrt(w @ Sigma_true @ w)
    Ks = [1, 2, 4, 8, 15]
    out = {f"PCA K={K}": [] for K in Ks}
    out["sample"], out["known factors"] = [], []
    for _ in range(200):
        Fs = F_MU / 12 + rng.standard_normal((60, 4)) @ np.linalg.cholesky(SIGMA_F / 12).T
        Ys = Fs @ B_true + idio / np.sqrt(12) * rng.standard_normal((60, N))
        S = np.cov(Ys, rowvar=False) * 12
        out["sample"].append(true_vol(gmv(S)))
        for K in Ks:
            out[f"PCA K={K}"].append(true_vol(gmv(pca_cov(S, K))))
        Xs = np.column_stack([np.ones(60), Fs])
        Bs = np.linalg.pinv(Xs) @ Ys
        Es = Ys - Xs @ Bs
        out["known factors"].append(true_vol(gmv(Bs[1:].T @ (np.cov(Fs, rowvar=False) * 12) @ Bs[1:]
                                                 + np.diag(Es.var(axis=0, ddof=5) * 12))))
    gmv_mean = {k: np.mean(v) for k, v in out.items()}
    gmv_opt = true_vol(gmv(Sigma_true))
    assert f"{gmv_opt:.2%}" == "9.50%"
    assert [f"{gmv_mean[k]:.2%}" for k in out] == ["10.85%", "10.81%", "10.85%", "11.05%", "11.63%",
                                                   "23.80%", "10.77%"]

    # the yield curve: level, slope, curvature
    mats = np.array([1, 2, 3, 5, 7, 10, 20, 30])
    tau = 3.0
    ns_slope = (1 - np.exp(-mats / tau)) / (mats / tau)
    ns_curv = ns_slope - np.exp(-mats / tau)
    shapes = np.column_stack([np.ones(mats.size), ns_slope - ns_slope.mean(), ns_curv - ns_curv.mean()])
    shocks = rng.standard_normal((240, 3)) * np.array([10.0, 20.0, 20.0])
    dY = shocks @ shapes.T + 2.0 * rng.standard_normal((240, mats.size))
    lam_y, V_y = np.linalg.eigh(np.cov(dY, rowvar=False))
    lam_y, V_y = lam_y[::-1], V_y[:, ::-1]
    V_y = V_y * np.sign(V_y[-1])
    share_y = lam_y / lam_y.sum()
    assert [f"{v:.1f}" for v in share_y[:3] * 100] == ["77.9", "18.8", "1.6"] and f"{share_y[:3].sum():.1%}" == "98.3%"
    dv01_bullet = np.where(mats == 10, 10_000.0, 0.0)
    dv01_barbell = np.where(mats == 2, 5_000.0, 0.0) + np.where(mats == 30, 5_000.0, 0.0)
    exp_bullet = np.array([dv01_bullet @ V_y[:, k] * np.sqrt(lam_y[k]) for k in range(3)])
    exp_barbell = np.array([dv01_barbell @ V_y[:, k] * np.sqrt(lam_y[k]) for k in range(3)])
    assert [round(v) for v in exp_bullet] == [104193, 32694, -9243]
    assert [round(v) for v in exp_barbell] == [104178, 8211, 10862]

    fig = new_figure("PCA: a few eigen-portfolios carry the common risk, the rest is noise",
                     r"$\Sigma = V\Lambda V^\top$,  component $p_k = v_k^\top(r-\mu)$ with Var $\lambda_k$, share $\lambda_k/\Sigma_j\lambda_j$.   "
                     r"Noise band for a sample correlation matrix: $\lambda_\pm = (1 \pm \sqrt{N/n})^2$")
    gs = grid(fig, top=0.84, wspace=0.32)

    ax = fig.add_subplot(gs[0, 0])
    k = np.arange(1, N + 1)
    ax.bar(k[:1], lam_c[:1], color=ORANGE, width=0.8, zorder=2, label=f"λ₁ = {lam_c[0]:.1f}: the market")
    ax.bar(k[1:], lam_c[1:], color=BLUE, width=0.8, zorder=2, label="other components (4-factor stocks)")
    ax.plot(k, lam_noise, ".", color=INK, markersize=5, zorder=3, label="pure noise, same n and N")
    ax.axhspan(lam_minus, lam_plus, color=GRID, alpha=0.6, zorder=0,
               label=f"Marchenko–Pastur band [{lam_minus:.2f}, {lam_plus:.2f}]")
    ax.set_yscale("log")
    ax.set_xlim(0, N + 1)
    ax.set_ylim(0.06, 120)
    ax.grid(True, axis="y", which="major")
    ax.set_xlabel("component")
    ax.set_ylabel("eigenvalue of the correlation matrix (log)")
    ax.set_title(f"120 months: only {np.sum(lam_c > lam_plus)} eigenvalue clears the noise")
    legend(ax, loc="upper right", fontsize=8.8)

    ax = fig.add_subplot(gs[0, 1])
    ax.scatter(B_true[0], V[:, 0], s=22, color=BLUE, alpha=0.8, zorder=2)
    fit = np.polyfit(B_true[0], V[:, 0], 1)
    bb = np.linspace(B_true[0].min(), B_true[0].max(), 10)
    ax.plot(bb, np.polyval(fit, bb), color=ORANGE, linewidth=2, zorder=3)
    ax.axhline(1 / np.sqrt(N), color=MUTED, linestyle=":", linewidth=1.2)
    ax.text(B_true[0].max(), 1 / np.sqrt(N) - 0.006, "equal weight 1/√50", ha="right", va="top", fontsize=9, color=INK2)
    ax.grid(True)
    ax.set_xlabel("true market beta of the stock")
    ax.set_ylabel("PC1 eigen-portfolio weight")
    ax.set_title(f"PC1 is the market: corr {corr_load:.2f} with betas")
    ax.text(0.03, 0.97, f"PC1 explains {share[0]:.0%} of the variance\ncorr(PC1, MKT returns) = {corr_pc1_mkt:.2f}\n"
            f"PCs 2–4: only {share[1:4].sum():.1%}; SMB,\nHML, MOM drown in noise",
            transform=ax.transAxes, va="top", fontsize=9.5, color=INK2)

    ax = fig.add_subplot(gs[0, 2])
    for kk, (name, color) in enumerate(zip(["level", "slope", "curvature"], [BLUE, ORANGE, AQUA])):
        ax.plot(mats, V_y[:, kk], "o-", color=color, linewidth=2, label=f"PC{kk + 1} {name}: {share_y[kk]:.1%}")
    ax.axhline(0, color=MUTED, linewidth=0.8)
    ax.set_xscale("log")
    ax.set_xticks(mats, [str(m) for m in mats])
    ax.minorticks_off()
    ax.set_ylim(-1.05, 0.75)
    ax.grid(True)
    ax.set_xlabel("maturity (years, log scale)")
    ax.set_ylabel("loading")
    ax.set_title(f"CHF swap curve changes: 3 PCs = {share_y[:3].sum():.1%}")
    legend(ax, loc="lower right", fontsize=9)

    ax = fig.add_subplot(gs[1, 0])
    names = list(out)
    vals = [gmv_mean[k] for k in names]
    colors = [BLUE] * len(Ks) + [ORANGE, AQUA]
    ax.bar(range(len(names)), np.array(vals) * 100, color=colors, width=0.65, zorder=2)
    for j, v in enumerate(vals):
        ax.text(j, v * 100 + 0.4, f"{v:.1%}", ha="center", fontsize=9.5)
    ax.axhline(gmv_opt * 100, color=INK, linewidth=1.3, label=f"true optimum {gmv_opt:.1%}")
    ax.set_xticks(range(len(names)), ["K=1", "K=2", "K=4", "K=8", "K=15", "sample", "known\nfactors"])
    ax.set_ylim(0, 27)
    ax.set_ylabel("true volatility, % a year")
    ax.grid(axis="y", zorder=0)
    ax.set_title("Min-variance portfolio from 60 months")
    legend(ax, loc="upper left", fontsize=9)
    ax.text(2, 15.5, "PCA with K components\n+ diagonal residual", ha="center", fontsize=9.5, color=BLUE)

    ax = fig.add_subplot(gs[1, 1])
    pos = np.arange(3)
    ax.bar(pos - 0.2, exp_bullet / 1000, width=0.38, color=BLUE, label="bullet: 10y, DV01 CHF 10,000", zorder=2)
    ax.bar(pos + 0.2, exp_barbell / 1000, width=0.38, color=ORANGE, label="barbell: 2y + 30y, DV01 CHF 10,000", zorder=2)
    for p in pos:
        for off, v in ((-0.2, exp_bullet[p]), (0.2, exp_barbell[p])):
            ax.text(p + off, v / 1000 + (2 if v >= 0 else -2), f"{v / 1000:.0f}k", ha="center",
                    va="bottom" if v >= 0 else "top", fontsize=9.5)
    ax.axhline(0, color=MUTED, linewidth=0.8)
    ax.set_xticks(pos, ["level", "slope", "curvature"])
    ax.set_ylim(-25, 135)
    ax.set_ylabel("CHF thousand per 1-sd component move")
    ax.grid(axis="y", zorder=0)
    ax.set_title("Same duration, different curve bets")
    legend(ax, loc="upper right", fontsize=9)

    panel(fig.add_subplot(gs[1, 2]), "Reading the components", [
        "Equicorrelation ρ: PC1 share (1 + (N−1)ρ)/N → ρ.",
        "N = 50, n = 120: λ₊ = 2.71; the 2nd eigenvalue",
        f"{lam_c[1]:.2f} is below pure noise's largest ({lam_noise[0]:.2f}).",
        "",
        "Duration hedges only the level component: the",
        f"bullet carries CHF {(exp_bullet[1] - exp_barbell[1]) / 1000:.0f}k more slope risk, the",
        f"barbell CHF {(exp_barbell[2] - exp_bullet[2]) / 1000:.0f}k more curvature risk.",
        "",
        "Misreadings: “PC2 is the value factor” (a rotation,",
        "unstable across samples); “the other 60% is",
        "diversifiable” (not all of it); PCA on prices.",
    ], fontsize=12, spacing=0.074)
    save07(fig, name="04_pca_of_returns_statistical_factors.png")


# ================================================================ 08/01
def long_only_tangency(m_in, S_in):
    neg_sr = lambda w: -(w @ m_in) / np.sqrt(w @ S_in @ w)
    res = minimize(neg_sr, np.full(len(m_in), 1 / len(m_in)), method="SLSQP",
                   bounds=[(0, 1)] * len(m_in), constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1}])
    return res.x


def sheet_08_01_mv_breaks():
    rng = np.random.default_rng(42)
    assets, vols, mu, Sigma = eight_asset_universe()
    N = len(assets)
    rf = 0.005
    m = mu - rf

    def tangency(m_in, S_in):
        x = np.linalg.solve(S_in, m_in)
        return x / x.sum()

    sharpe = lambda w: (w @ m) / np.sqrt(w @ Sigma @ w)
    w_true = tangency(m, Sigma)
    sr_max = np.sqrt(m @ np.linalg.solve(Sigma, m))
    w_eq = np.full(N, 1 / N)
    sr_eq = sharpe(w_eq)
    lam = np.linalg.eigvalsh(Sigma)
    assert f"{sr_max:.3f}" == "0.545" and f"{sr_eq:.3f}" == "0.477"
    assert f"{lam[0]:.5f}" == "0.00036" and f"{lam[-1] / lam[0]:.0f}" == "316"
    assert [f"{v:.1%}" for v in w_true[4:7]] == ["-31.8%", "67.1%", "35.5%"]

    m_bump = m.copy()
    m_bump[5] += 0.01
    w_bump = tangency(m_bump, Sigma)
    # the notebook's text: global bonds 67% -> 137%, CHF bonds -32% -> -63%, CHF corporates 36% -> 7%
    assert [f"{v:.0%}" for v in w_bump[4:7]] == ["-63%", "137%", "7%"]

    n_hist, T = 1_000, 10
    L = np.linalg.cholesky(Sigma / 12)
    sr_in_mu, sr2_in_mu, sr_in, sr_true, W_plug = [], [], [], [], []
    for _ in range(n_hist):
        R = mu / 12 + rng.standard_normal((T * 12, N)) @ L.T
        m_hat = R.mean(axis=0) * 12 - rf
        S_hat = np.cov(R, rowvar=False) * 12
        w_mu = np.linalg.solve(Sigma, m_hat)
        w_both = np.linalg.solve(S_hat, m_hat)
        W_plug.append(w_both / w_both.sum())
        sr2_in_mu.append(m_hat @ w_mu)
        sr_in.append(np.sqrt(m_hat @ w_both))
        sr_true.append(sharpe(w_both))
    sr_in, sr_true, W_plug = np.array(sr_in), np.array(sr_true), np.array(W_plug)
    sr2_mean = np.mean(sr2_in_mu)
    assert f"{sr2_mean:.3f}" == "1.098" and f"{sr_max ** 2 + N / T:.3f}" == "1.098"
    assert f"{sr_in.mean():.3f}" == "1.057" and f"{sr_true.mean():.3f}" == "0.276"
    share_below = np.mean(sr_true < sr_eq)
    assert f"{share_below:.3f}" == "0.960"
    q05, q95 = np.quantile(W_plug[:, 4], [0.05, 0.95])
    assert f"{q05:.0%}" == "-712%" and f"{q95:.0%}" == "545%"

    rng_lo = np.random.default_rng(7)
    W_lo, sr_lo = [], []
    for _ in range(300):
        R = mu / 12 + rng_lo.standard_normal((T * 12, N)) @ L.T
        w = long_only_tangency(R.mean(axis=0) * 12 - rf, np.cov(R, rowvar=False) * 12)
        W_lo.append(w)
        sr_lo.append(sharpe(w))
    W_lo, sr_lo = np.array(W_lo), np.array(sr_lo)
    n_held, max_w = np.mean((W_lo > 0.01).sum(axis=1)), W_lo.max(axis=1).mean()
    assert f"{sr_lo.mean():.3f}" == "0.459" and f"{np.mean(sr_lo < sr_eq):.0%}" == "59%"
    assert f"{n_held:.1f}" == "3.1" and f"{max_w:.0%}" == "66%"

    R_long = mu / 12 + rng.standard_normal((40 * 12, N)) @ L.T
    years_roll = np.arange(10, 41)
    W_roll = []
    for yr in years_roll:
        win = R_long[(yr - 10) * 12: yr * 12]
        W_roll.append(long_only_tangency(win.mean(axis=0) * 12 - rf, np.cov(win, rowvar=False) * 12))
    W_roll = np.array(W_roll)
    turnover = 0.5 * np.abs(np.diff(W_roll, axis=0)).sum(axis=1)
    assert f"{turnover.mean():.0%}" == "27%" and f"{turnover.max():.0%}" == "87%"

    T_grid = [5, 10, 20, 40, 80, 160, 320]
    sr_by_T = []
    for Tg in T_grid:
        E = rng.standard_normal((2_000, N)) @ np.linalg.cholesky(Sigma / Tg).T
        W = np.linalg.solve(Sigma, (m + E).T).T
        sr_by_T.append(np.mean((W @ m) / np.sqrt(np.einsum("ij,jk,ik->i", W, Sigma, W))))
    assert [f"{v:.3f}" for v in sr_by_T] == ["0.210", "0.286", "0.358", "0.428", "0.477", "0.508", "0.527"]

    fig = new_figure("Mean-variance optimization maximizes estimation error",
                     r"$w \propto \Sigma^{-1}\hat m = \Sigma_k\,(v_k^\top\hat m/\lambda_k)\,v_k$: noise along small-$\lambda$ spreads is blown up.   "
                     r"In sample $E[\widehat{SR}^2] = SR^{*2} + N/T$;  out of sample $SR(\hat w) \leq SR^*$")
    gs = grid(fig, top=0.84, wspace=0.3)

    ax = fig.add_subplot(gs[0, 0])
    bins = np.linspace(-0.6, 1.8, 61)
    ax.hist(sr_in, bins=bins, color=ORANGE, alpha=0.75, zorder=2, label=f"in sample (what the optimizer reports): {sr_in.mean():.2f}")
    ax.hist(sr_true, bins=bins, color=BLUE, alpha=0.75, zorder=2, label=f"true SR of the same portfolios: {sr_true.mean():.2f}")
    ax.axvline(sr_max, color=INK, linewidth=1.5, label=f"true maximum {sr_max:.3f}")
    ax.axvline(sr_eq, color=AQUA, linewidth=1.8, linestyle="--", label=f"1/N {sr_eq:.3f}")
    ax.grid(axis="y", zorder=0)
    ax.set_xlabel("annual Sharpe ratio")
    ax.set_ylabel("histories (of 1,000)")
    ax.set_ylim(0, 200)
    ax.set_title("Plug-in tangency, 8 asset classes, 10 years")
    legend(ax, loc="upper left", fontsize=8.6)

    ax = fig.add_subplot(gs[0, 1])
    pos = np.arange(N)
    ax.bar(pos - 0.2, w_true * 100, width=0.38, color=BLUE, label="true tangency", zorder=2)
    ax.bar(pos + 0.2, w_bump * 100, width=0.38, color=ORANGE, label="global bonds +1 point", zorder=2)
    for j in (4, 5, 6):
        ax.text(j + 0.2, w_bump[j] * 100 + (4 if w_bump[j] >= 0 else -4), f"{w_bump[j]:.0%}",
                ha="center", va="bottom" if w_bump[j] >= 0 else "top", fontsize=9.5, color=ORANGE)
    ax.axhline(0, color=MUTED, linewidth=0.8)
    ax.set_xticks(pos, SHORT8, fontsize=9)
    ax.set_ylim(-85, 170)
    ax.set_ylabel("weight (%)")
    ax.grid(axis="y", zorder=0)
    ax.set_title("+1 point on one input: global bonds +70 points")
    legend(ax, loc="upper left", fontsize=9)

    panel(fig.add_subplot(gs[0, 2]), "Why the inverse amplifies", [
        "Two assets, vol 10%, true excess return 5% each,",
        "estimated 6% and 4% (well inside one SE):",
        "  ρ = 0  →  60 / 40",
        "  ρ = 0.9 → 240% / −140%: a leveraged spread.",
        "Eigenvalues 0.019 (sum) and 0.001 (spread): the",
        "1.41% spread return is divided by 0.001.",
        "",
        f"Here: smallest λ {lam[0]:.5f} is long CHF corporates,",
        f"short CHF bonds; condition number {lam[-1] / lam[0]:.0f}.",
        f"CHF bond weight (5–95%): {q05:.0%} to {q95:+.0%};",
        f"on CHF 10 million up to a CHF {abs(q05) * 10:.0f} million short.",
    ], fontsize=12, spacing=0.078)

    ax = fig.add_subplot(gs[1, 0])
    ax.semilogx(T_grid, sr_by_T, "o-", color=BLUE, linewidth=2, label="plug-in (estimated μ, true Σ)")
    ax.axhline(sr_max, color=INK, linewidth=1.4, label=f"true maximum {sr_max:.3f}")
    ax.axhline(sr_eq, color=AQUA, linewidth=1.8, linestyle="--", label=f"1/N {sr_eq:.3f}")
    for Tg, v in zip(T_grid, sr_by_T):
        ax.text(Tg, v - 0.022, f"{v:.3f}", ha="center", va="top", fontsize=9)
    ax.set_xticks(T_grid, [str(t) for t in T_grid])
    ax.minorticks_off()
    ax.set_ylim(0.15, 0.6)
    ax.grid(True)
    ax.set_xlabel("years of data (log scale)")
    ax.set_ylabel("average true Sharpe ratio")
    ax.set_title("About 80 years of data just to match 1/N")
    legend(ax, loc="lower right", fontsize=9)

    sub = gs[1, 1].subgridspec(1, 2, width_ratios=[3.3, 1], wspace=0.04)
    ax = fig.add_subplot(sub[0, 0])
    palette = [BLUE, "#86b6ef", "#1c5cab", BLUE_LIGHT, ORANGE, "#f2a07c", "#c4481a", AQUA]
    ax.stackplot(years_roll, W_roll.T * 100, colors=palette, labels=[a.replace(" (hedged)", "") for a in assets])
    ax.set_xlim(years_roll[0], years_roll[-1])
    ax.set_ylim(0, 100)
    ax.set_xlabel("year (end of the trailing 10-year window)")
    ax.set_ylabel("long-only weight (%)")
    ax.set_title(f"Long-only, re-estimated yearly: turnover {turnover.mean():.0%} a year", loc="left")
    handles, labels = ax.get_legend_handles_labels()
    lax = fig.add_subplot(sub[0, 1])
    lax.axis("off")
    lax.legend(handles[::-1], [lb.replace("Swiss ", "Swiss\n") if "small" in lb or "real" in lb else lb
                               for lb in labels[::-1]], loc="center left", fontsize=8.6, frameon=False,
               handlelength=1.2, labelspacing=0.9)

    panel(fig.add_subplot(gs[1, 2]), "Constraints are no cure", [
        f"Long-only plug-in (300 histories): true SR {sr_lo.mean():.3f},",
        f"still below 1/N in {np.mean(sr_lo < sr_eq):.0%}; holds {n_held:.1f} of 8 assets,",
        f"largest weight {max_w:.0%}: unstable corner portfolios.",
        f"Yearly re-estimation: turnover {turnover.mean():.0%} a year, up to",
        f"{turnover.max():.0%}, although nothing true ever changes.",
        "",
        f"In sample: SR² {sr_max ** 2:.3f} + 8/10 = {sr2_mean:.3f}, so an",
        f"optimizer reports ~{sr_in.mean():.2f} for a true {sr_true.mean():.2f};",
        f"{share_below:.0%} of plug-ins do worse than 1/N.",
        "“It found an inefficiency”: no, an estimation error.",
    ], fontsize=12, spacing=0.074)
    save08(fig, name="01_why_mean_variance_optimization_breaks.png")


# ================================================================ 08/02
def lw_identity(X, ppy=12):
    n, p = X.shape
    Xc = X - X.mean(axis=0)
    S = Xc.T @ Xc / n
    F = np.trace(S) / p * np.eye(p)
    d2 = np.sum((S - F) ** 2)
    b2_bar = np.sum([np.sum((np.outer(x, x) - S) ** 2) for x in Xc]) / n ** 2
    delta = min(b2_bar, d2) / d2
    return (delta * F + (1 - delta) * S) * ppy, delta


def lw_constant_corr(X, ppy=12):
    n, p = X.shape
    Xc = X - X.mean(axis=0)
    S = Xc.T @ Xc / n
    sd = np.sqrt(np.diag(S))
    r_bar = ((S / np.outer(sd, sd)).sum() - p) / (p * (p - 1))
    F = r_bar * np.outer(sd, sd)
    np.fill_diagonal(F, np.diag(S))
    Y = Xc[:, :, None] * Xc[:, None, :]
    pi_mat = ((Y - S) ** 2).mean(axis=0)
    Z = Xc ** 2 - np.diag(S)
    theta_ii = np.einsum("ti,tij->ij", Z, Y - S) / n
    rho_off = (r_bar / 2) * (np.outer(1 / sd, sd) * theta_ii + np.outer(sd, 1 / sd) * theta_ii.T)
    np.fill_diagonal(rho_off, 0.0)
    kappa = (pi_mat.sum() - (np.trace(pi_mat) + rho_off.sum())) / np.sum((F - S) ** 2)
    delta = max(0.0, min(1.0, kappa / n))
    return (delta * F + (1 - delta) * S) * ppy, delta


def sheet_08_02_shrinkage():
    rng = np.random.default_rng(42)
    N = 50
    B_true = np.column_stack([1 + 0.25 * rng.standard_normal(N), 0.2 + 0.4 * rng.standard_normal(N),
                              0.1 + 0.4 * rng.standard_normal(N), 0.2 * rng.standard_normal(N)]).T
    idio = rng.uniform(0.15, 0.35, N)
    Sigma_true = B_true.T @ SIGMA_F @ B_true + np.diag(idio ** 2)
    L_true = np.linalg.cholesky(Sigma_true / 12)
    mu_m = (B_true.T @ F_MU) / 12
    simulate = lambda n_obs: mu_m + rng.standard_normal((n_obs, N)) @ L_true.T
    true_vol = lambda w: np.sqrt(w @ Sigma_true @ w)
    eig_desc = lambda A: np.sort(np.linalg.eigvalsh(A))[::-1]

    X60 = simulate(60)
    S60 = np.cov(X60, rowvar=False) * 12
    Sig_id, d_id = lw_identity(X60)
    Sig_cc, d_cc = lw_constant_corr(X60)
    assert f"{d_id:.3f}" == "0.145" and f"{d_cc:.3f}" == "0.676"
    ev = {"true": eig_desc(Sigma_true), "sample": eig_desc(S60), "LW identity": eig_desc(Sig_id),
          "LW const corr": eig_desc(Sig_cc)}
    conds = {k: v[0] / v[-1] for k, v in ev.items()}
    assert [f"{conds[k]:.0f}" for k in ev] == ["62", "1594", "98", "67"]
    assert f"{ev['sample'][-1]:.4f}" == "0.0011" and f"{ev['true'][-1]:.4f}" == "0.0238"

    gmv_opt = true_vol(gmv(Sigma_true))
    assert f"{gmv_opt:.2%}" == "12.49%"
    names = ["sample", "LW identity", "LW const corr"]
    n_list = [24, 60, 120, 240]
    vol_tab = {k: {nm: [] for nm in names} for k in n_list}
    frob_tab = {k: {nm: [] for nm in names} for k in n_list}
    for n_obs in n_list:
        for _ in range(200):
            X = simulate(n_obs)
            S = np.cov(X, rowvar=False) * 12
            ests = {"sample": S if n_obs > N else S + 1e-10 * np.eye(N),
                    "LW identity": lw_identity(X)[0], "LW const corr": lw_constant_corr(X)[0]}
            for nm, E in ests.items():
                vol_tab[n_obs][nm].append(true_vol(gmv(E)))
                frob_tab[n_obs][nm].append(np.linalg.norm(E - Sigma_true))
    vol_mean = {k: {nm: np.mean(v) for nm, v in d.items()} for k, d in vol_tab.items()}
    frob_mean = {k: {nm: np.mean(v) for nm, v in d.items()} for k, d in frob_tab.items()}
    assert [f"{frob_mean[k]['LW const corr']:.3f}" for k in n_list] == ["0.625", "0.451", "0.367", "0.282"]
    assert [f"{frob_mean[k]['sample']:.3f}" for k in n_list] == ["1.059", "0.648", "0.462", "0.327"]
    # the notebook's text: at 60 months sample 30.4%, both shrinkage estimators about 15.5%;
    # at 240 months sample 14.0% against 13.7%
    assert f"{vol_mean[60]['sample']:.1%}" == "30.4%"
    assert all(abs(vol_mean[60][nm] - 0.155) < 0.003 for nm in names[1:])
    assert f"{vol_mean[240]['sample']:.1%}" == "14.0%"
    assert all(f"{vol_mean[240][nm]:.1%}" == "13.7%" for nm in names[1:])

    deltas = np.linspace(0, 1, 41)
    err_grid, vol_grid, lw_deltas = np.zeros(deltas.size), np.zeros(deltas.size), []
    for _ in range(200):
        X = simulate(60)
        Xc = X - X.mean(axis=0)
        S = Xc.T @ Xc / 60 * 12
        F = np.trace(S) / N * np.eye(N)
        for j, dd in enumerate(deltas):
            E = dd * F + (1 - dd) * S
            err_grid[j] += np.linalg.norm(E - Sigma_true) ** 2 / 200
            vol_grid[j] += true_vol(gmv(E + 1e-12 * np.eye(N))) / 200
        lw_deltas.append(lw_identity(X)[1])
    d_err, d_vol, d_lw = deltas[np.argmin(err_grid)], deltas[np.argmin(vol_grid)], np.mean(lw_deltas)
    assert f"{d_err:.3f}" == "0.150" and f"{d_vol:.3f}" == "0.425" and f"{d_lw:.3f}" == "0.193"

    X24 = simulate(24)          # exercise 5 draws these before exercise 7
    lw_identity(X24)

    def clipped_cov(S, n_obs):
        dd = np.sqrt(np.diag(S))
        l, v = np.linalg.eigh(S / np.outer(dd, dd))
        lp = (1 + np.sqrt(S.shape[0] / n_obs)) ** 2
        l_new = l.copy()
        l_new[l < lp] = l[l < lp].mean()
        C_new = v @ np.diag(l_new) @ v.T
        dn = np.sqrt(np.diag(C_new))
        return C_new / np.outer(dn, dn) * np.outer(dd, dd)

    def pca_cov(X):
        S = np.cov(X, rowvar=False) * 12
        l, v = np.linalg.eigh(S)
        l, v = l[::-1], v[:, ::-1]
        SK = v[:, :4] @ np.diag(l[:4]) @ v[:, :4].T
        return SK + np.diag(np.diag(S - SK))

    r7 = {"sample": [], "LW identity": [], "LW const corr": [], "clipping": [], "PCA K=4": []}
    for _ in range(200):
        X = simulate(60)
        S = np.cov(X, rowvar=False) * 12
        r7["sample"].append(true_vol(gmv(S)))
        r7["LW identity"].append(true_vol(gmv(lw_identity(X)[0])))
        r7["LW const corr"].append(true_vol(gmv(lw_constant_corr(X)[0])))
        r7["clipping"].append(true_vol(gmv(clipped_cov(S, 60))))
        r7["PCA K=4"].append(true_vol(gmv(pca_cov(X))))
    r7m = {k: np.mean(v) for k, v in r7.items()}
    assert [f"{v:.2%}" for v in r7m.values()] == ["30.62%", "15.76%", "15.42%", "14.65%", "14.73%"]

    fig = new_figure("Shrink the sample covariance toward a target: a little bias, much less noise",
                     r"$\hat\Sigma_\delta = \delta F + (1-\delta)S$,   "
                     r"$\delta^* = E\Vert S-\Sigma\Vert^2 \,/\, (E\Vert S-\Sigma\Vert^2 + \Vert F-\Sigma\Vert^2)$.   "
                     r"Identity target: same eigenvectors, eigenvalues pulled toward their mean")
    gs = grid(fig, top=0.84, wspace=0.3)

    ax = fig.add_subplot(gs[0, 0])
    k = np.arange(1, N + 1)
    for nm, st, color in [("true", "-", INK), ("sample", "o-", ORANGE), ("LW identity", "s-", BLUE),
                          ("LW const corr", "^-", AQUA)]:
        ax.semilogy(k, ev[nm], st, color=color, markersize=3.5, linewidth=1.6,
                    label=f"{nm}: condition {conds[nm]:,.0f}")
    ax.grid(True, which="major")
    ax.set_xlabel("eigenvalue rank")
    ax.set_ylabel("annual variance (log)")
    ax.set_title("50 stocks, 60 months: the spectrum")
    legend(ax, loc="lower left", fontsize=9)

    ax = fig.add_subplot(gs[0, 1])
    ax.plot(n_list[1:], [vol_mean[k]["sample"] for k in n_list[1:]], "o-", color=ORANGE, linewidth=2,
            label="sample (singular at 24 months)")
    for nm, mk, color in [("LW identity", "s-", BLUE), ("LW const corr", "^-", AQUA)]:
        ax.plot(n_list, [vol_mean[k][nm] for k in n_list], mk, color=color, linewidth=2, label=nm)
    ax.axhline(gmv_opt, color=INK, linewidth=1.3, label=f"true optimum {gmv_opt:.1%}")
    for kk in n_list[1:]:
        last = kk == n_list[-1]
        ax.text(kk / 1.07 if last else kk * 1.07, vol_mean[kk]["sample"] + (0.012 if last else 0.004),
                f"{vol_mean[kk]['sample']:.1%}", ha="right" if last else "left", fontsize=9.5, color=ORANGE)
    ax.set_xscale("log")
    ax.set_xticks(n_list, [str(v) for v in n_list])
    ax.minorticks_off()
    ax.yaxis.set_major_formatter(PCT0)
    ax.set_ylim(0.1, 0.42)
    ax.grid(True)
    ax.set_xlabel("months of data (log scale)")
    ax.set_ylabel("true volatility of the min-variance portfolio")
    ax.set_title("Shrinkage matters most when data are short")
    legend(ax, loc="upper right", fontsize=9)

    panel(fig.add_subplot(gs[0, 2]), "What shrinkage does", [
        "2 × 2 example: S = [[0.04, 0.03], [0.03, 0.04]],",
        "δ = 0.3 toward 0.04·I: eigenvalues 0.07, 0.01 →",
        "0.061, 0.019; condition 7 → 3.2; ρ 0.75 → 0.525.",
        "",
        "Ledoit–Wolf intensity from the same 60 months:",
        f"  identity target δ̂ = {d_id:.3f} (matches scikit-learn),",
        f"  constant correlation δ̂ = {d_cc:.3f}: a target closer",
        "  to a stock universe earns more trust.",
        "",
        "Identity target: δF + (1−δ)S ∝ S + λI, the ridge",
        "of 07/02: a prior centred on the target.",
    ], fontsize=12, spacing=0.076)

    ax = fig.add_subplot(gs[1, 0])
    ax.plot(deltas, err_grid / err_grid[0], color=BLUE, linewidth=2, label="Frobenius error² / sample's")
    ax.plot(deltas, vol_grid / gmv_opt, color=ORANGE, linewidth=2, label="GMV true vol / optimum")
    ax.axvline(d_lw, color=INK, linestyle="--", linewidth=1.3, label=f"average Ledoit–Wolf δ̂ {d_lw:.2f}")
    ax.plot(d_err, (err_grid / err_grid[0]).min(), "o", color=BLUE, markersize=8)
    ax.plot(d_vol, (vol_grid / gmv_opt).min(), "o", color=ORANGE, markersize=8)
    ax.annotate(f"min at δ = {d_err:.2f}", (d_err, (err_grid / err_grid[0]).min()), xytext=(0.2, 0.55),
                fontsize=9.5, color=BLUE, arrowprops=dict(arrowstyle="-", color=BLUE, linewidth=0.8))
    ax.annotate(f"min at δ = {d_vol:.3f}", (d_vol, (vol_grid / gmv_opt).min()), xytext=(0.5, 1.75),
                fontsize=9.5, color=ORANGE, arrowprops=dict(arrowstyle="-", color=ORANGE, linewidth=0.8))
    ax.set_ylim(0.4, 2.6)
    ax.grid(True)
    ax.set_xlabel("shrinkage intensity δ (identity target)")
    ax.set_ylabel("relative to sample / optimum")
    ax.set_title("Bias-variance trade-off over δ (60 months)")
    legend(ax, loc="upper right", fontsize=9)

    ax = fig.add_subplot(gs[1, 1])
    labels7 = list(r7m)
    vals7 = [r7m[kk] for kk in labels7]
    ax.bar(range(5), np.array(vals7) * 100, color=[ORANGE, BLUE, BLUE, AQUA, AQUA], width=0.62, zorder=2)
    for j, v in enumerate(vals7):
        ax.text(j, v * 100 + 0.5, f"{v:.1%}", ha="center", fontsize=10)
    ax.axhline(gmv_opt * 100, color=INK, linewidth=1.3, label=f"true optimum {gmv_opt:.1%}")
    ax.set_xticks(range(5), ["sample", "LW\nidentity", "LW const\ncorr", "eigenvalue\nclipping", "PCA\nK = 4"])
    ax.set_ylim(0, 35)
    ax.set_ylabel("true volatility, % a year")
    ax.grid(axis="y", zorder=0)
    ax.set_title("Min-variance portfolio, 60 months, 200 runs")
    legend(ax, loc="upper right", fontsize=9)

    panel(fig.add_subplot(gs[1, 2]), "Reading it for a CHF portfolio", [
        "CHF 10 million in the min-variance portfolio",
        f"from 60 months: sample matrix {r7m['sample']:.1%} true vol,",
        f"a one-sd year of CHF {r7m['sample'] * 10:.1f} million; LW const corr",
        f"{r7m['LW const corr']:.1%} (CHF {r7m['LW const corr'] * 10:.1f} million); optimum {gmv_opt:.1%}.",
        "",
        "LW picks δ near the Frobenius optimum; the GMV",
        f"prefers more ({d_vol:.2f}): small eigenvalues matter.",
        "",
        "“Shrinkage discards information”: it reweights it.",
        "“δ = 0.7: correlations are 70% wrong”: no, the",
        "noise is large relative to the gap to the target.",
    ], fontsize=12, spacing=0.076)
    save08(fig, name="02_covariance_shrinkage_ledoit_wolf.png")


# ================================================================ 08/03
def risk_contributions(w, Sigma):
    sigma = np.sqrt(w @ Sigma @ w)
    return sigma, w * (Sigma @ w) / sigma


def risk_budget_weights(Sigma, budgets=None):
    n = Sigma.shape[0]
    b = np.full(n, 1 / n) if budgets is None else np.asarray(budgets, dtype=float)
    f = lambda y: 0.5 * y @ Sigma @ y - b @ np.log(y)
    grad = lambda y: Sigma @ y - b / y
    y0 = 1 / np.sqrt(np.diag(Sigma))
    y0 = y0 / np.sqrt(y0 @ Sigma @ y0)
    res = minimize(f, y0, jac=grad, method="L-BFGS-B", bounds=[(1e-10, None)] * n,
                   options={"ftol": 1e-15, "gtol": 1e-12})
    return res.x / res.x.sum()


def sheet_08_03_risk_parity():
    rng = np.random.default_rng(42)
    assets3 = ["Swiss equities", "global equities", "Swiss bonds"]
    mu3 = np.array([0.065, 0.07, 0.02])
    vols3 = np.array([0.16, 0.17, 0.05])
    corr3 = np.array([[1.0, 0.8, 0.1], [0.8, 1.0, 0.0], [0.1, 0.0, 1.0]])
    Sigma3 = np.outer(vols3, vols3) * corr3
    rf = 0.005

    def tangency(m, S):
        x = np.linalg.solve(S, m)
        return x / x.sum()

    w_erc3 = risk_budget_weights(Sigma3)
    sig_erc, rc = risk_contributions(w_erc3, Sigma3)
    assert [f"{v:.4f}" for v in w_erc3] == ["0.1573", "0.1578", "0.6850"]
    assert np.allclose(rc / sig_erc, 1 / 3, atol=1e-6) and f"{sig_erc:.2%}" == "6.15%"
    w_2 = risk_budget_weights(Sigma3[np.ix_([0, 2], [0, 2])])
    assert f"{w_2[0]:.4f}" == "0.2381" == f"{0.05 / 0.21:.4f}"

    inv_vol = (1 / vols3) / (1 / vols3).sum()
    port3 = {"1/N": np.full(3, 1 / 3), "60/40": np.array([0.3, 0.3, 0.4]), "inverse vol": inv_vol,
             "ERC": w_erc3, "min variance": gmv(Sigma3), "tangency": tangency(mu3 - rf, Sigma3)}
    shares = {k: risk_contributions(w, Sigma3)[1] / risk_contributions(w, Sigma3)[0] for k, w in port3.items()}
    sharpe3 = {k: (w @ mu3 - rf) / np.sqrt(w @ Sigma3 @ w) for k, w in port3.items()}
    # the notebook's text: inverse vol puts 77% of the risk in equities; ERC Sharpe 0.488 vs tangency 0.490
    assert f"{shares['inverse vol'][:2].sum():.0%}" == "77%"
    assert f"{sharpe3['ERC']:.3f}" == "0.488" and f"{sharpe3['tangency']:.3f}" == "0.490"

    assets8, vols8, mu8, Sigma8 = eight_asset_universe()
    N8 = 8
    m8 = mu8 - rf
    sharpe8 = lambda w: (w @ m8) / np.sqrt(w @ Sigma8 @ w)
    w_erc8_true = risk_budget_weights(Sigma8)
    L8 = np.linalg.cholesky(Sigma8 / 12)
    rows, W_erc_hist = [], []
    for _ in range(300):
        R = mu8 / 12 + rng.standard_normal((120, N8)) @ L8.T
        m_hat, S_hat = R.mean(axis=0) * 12 - rf, np.cov(R, rowvar=False) * 12
        w_e = risk_budget_weights(S_hat)
        W_erc_hist.append(w_e)
        rows.append([sharpe8(np.full(N8, 1 / N8)), sharpe8(w_e), sharpe8(gmv(S_hat)),
                     sharpe8(long_only_tangency(m_hat, S_hat)), sharpe8(np.linalg.solve(S_hat, m_hat))])
    oos = np.array(rows)
    W_erc_hist = np.array(W_erc_hist)
    oos_names = ["1/N", "ERC", "min variance", "long-only\ntangency", "plug-in\ntangency"]
    sr_max8 = np.sqrt(m8 @ np.linalg.solve(Sigma8, m8))
    assert f"{sr_max8:.3f}" == "0.545" and f"{sharpe8(w_erc8_true):.3f}" == "0.526"
    assert [f"{v:.3f}" for v in oos.mean(axis=0)] == ["0.477", "0.525", "0.387", "0.467", "0.281"]
    assert [f"{v:.3f}" for v in np.quantile(oos, 0.05, axis=0)] == ["0.477", "0.523", "0.330", "0.380", "0.037"]
    w_std = W_erc_hist.std(axis=0)
    # the notebook's text: ERC weights move by only 0.5-2 points across histories
    assert 0.004 < w_std.min() and w_std.max() < 0.02

    vol8 = lambda w: np.sqrt(w @ Sigma8 @ w)
    vols_order = [vol8(gmv(Sigma8)), vol8(w_erc8_true), vol8(np.full(N8, 1 / N8))]
    assert [f"{v:.2%}" for v in vols_order] == ["4.25%", "5.96%", "9.70%"]

    w_6040 = np.array([0.3, 0.3, 0.4])
    sig_6040 = np.sqrt(w_6040 @ Sigma3 @ w_6040)
    k = sig_6040 / sig_erc
    mu_erc = w_erc3 @ mu3
    lev0 = rf + k * (mu_erc - rf)
    lev1 = lev0 - (k - 1) * 0.01
    assert f"{sig_6040:.2%}" == "9.70%" and f"{w_6040 @ mu3:.2%}" == "4.85%" and f"{k:.2f}" == "1.58"
    assert f"{lev0:.2%}" == "5.23%" and f"{lev1:.2%}" == "4.65%" and f"{(lev1 - rf) / sig_6040:.3f}" == "0.428"

    # exercise 7: stock-bond correlation shock to 0.6
    corr_new = corr3.copy()
    corr_new[0, 2] = corr_new[2, 0] = corr_new[1, 2] = corr_new[2, 1] = 0.6
    Sigma_new = np.outer(vols3, vols3) * corr_new
    vol_old_new = np.sqrt(w_erc3 @ Sigma_new @ w_erc3)
    k10 = 0.10 / sig_erc
    assert f"{vol_old_new:.2%}" == "7.58%" and f"{k10 * vol_old_new:.2%}" == "12.33%"

    fig = new_figure("Risk parity: every asset carries the same share of risk, no expected returns needed",
                     r"$RC_i = w_i(\Sigma w)_i/\sigma(w) = \sigma(w)/N$;  solve $\min_{y>0}\ \frac{1}{2}y^\top\Sigma y - \Sigma_i\, b_i\ln y_i$, rescale.   "
                     r"Two assets: $w_1 = \sigma_2/(\sigma_1+\sigma_2)$.   $\sigma_{GMV} \leq \sigma_{ERC} \leq \sigma_{1/N}$")
    gs = grid(fig, top=0.84, wspace=0.3)

    ax = fig.add_subplot(gs[0, 0])
    names = ["1/N", "60/40", "inverse vol", "ERC", "min variance"]
    colors = [BLUE, AQUA, ORANGE]
    lights = [BLUE_LIGHT, AQUA_LIGHT, ORANGE_LIGHT]
    for j, name in enumerate(names):
        for off, vals, cols in [(-0.19, port3[name], lights), (0.19, shares[name], colors)]:
            up, down = 0.0, 0.0
            for a in range(3):
                v = vals[a] * 100
                ax.bar(j + off, v, bottom=up if v >= 0 else down, width=0.34, color=cols[a], zorder=2,
                       label=assets3[a] if (j == 0 and off > 0) else None)
                if v >= 0:
                    up += v
                else:
                    down += v
        ax.text(j - 0.19, 101.5, "cap", ha="center", fontsize=8.5, color=INK2)
        ax.text(j + 0.19, 101.5, "risk", ha="center", fontsize=8.5, color=INK2)
    ax.set_xticks(range(5), ["1/N", "30/30/40", "inverse\nvol", "ERC", "min var.\n(CH eq −1.9%)"])
    ax.axhline(0, color=MUTED, linewidth=0.8)
    ax.set_ylim(-6, 128)
    ax.set_yticks(range(0, 101, 20))
    ax.set_ylabel("% of capital (light) / of risk (dark)")
    ax.set_title("Capital weights vs risk shares, 3 assets")
    legend(ax, loc="upper center", ncol=3, fontsize=8.6, columnspacing=1.0, handlelength=1.2)

    ax = fig.add_subplot(gs[0, 1])
    bp = ax.boxplot([oos[:, j] for j in range(5)], showfliers=False, widths=0.5, patch_artist=True,
                    medianprops=dict(color=INK))
    for patch, color in zip(bp["boxes"], [GRAY, ORANGE, BLUE_LIGHT, BLUE_LIGHT, BLUE_LIGHT]):
        patch.set_facecolor(color)
        patch.set_edgecolor(INK2)
    ax.axhline(sr_max8, color=INK, linewidth=1.3, label=f"true maximum {sr_max8:.3f}")
    for j, v in enumerate(oos.mean(axis=0)):
        ax.text(j + 1, 0.62, f"{v:.3f}", ha="center", fontsize=9.5, color=INK2)
    ax.text(0.55, 0.665, "mean:", fontsize=9.5, color=INK2)
    ax.set_xticks(range(1, 6), oos_names, fontsize=9.5)
    ax.set_ylim(-0.05, 0.72)
    ax.set_ylabel("true Sharpe ratio")
    ax.grid(axis="y")
    ax.set_title("8 asset classes, inputs from 10 years (300 runs)")
    legend(ax, loc="lower left", fontsize=9)

    panel(fig.add_subplot(gs[0, 2]), "Why ERC is robust", [
        f"3 assets: ERC holds {w_erc3[0]:.1%} / {w_erc3[1]:.1%} / {w_erc3[2]:.1%},",
        f"each a third of the risk; vol {sig_erc:.2%}, Sharpe {sharpe3['ERC']:.3f}",
        f"(tangency {sharpe3['tangency']:.3f}) without any expected return.",
        "Inverse vol ignores the 0.8 equity correlation:",
        f"its equities carry {shares['inverse vol'][:2].sum():.0%} of the risk.",
        "",
        f"8 assets, estimated Σ: ERC true SR {oos[:, 1].mean():.3f} vs {sharpe8(w_erc8_true):.3f}",
        f"with the true Σ; weights move {w_std.min() * 100:.1f}–{w_std.max() * 100:.1f} points.",
        f"Vol: min variance {vols_order[0]:.2%} ≤ ERC {vols_order[1]:.2%} ≤ 1/N {vols_order[2]:.2%}.",
    ], fontsize=12, spacing=0.08)

    ax = fig.add_subplot(gs[1, 0])
    rhos = np.linspace(-0.5, 0.9, 50)
    w_eq_erc, w_eq_gmv = [], []
    for rr in rhos:
        S2 = np.array([[0.16 ** 2, rr * 0.16 * 0.05], [rr * 0.16 * 0.05, 0.05 ** 2]])
        w_eq_erc.append(risk_budget_weights(S2)[0])
        w_eq_gmv.append(gmv(S2)[0])
    ax.plot(rhos, np.array(w_eq_erc) * 100, color=ORANGE, linewidth=2.4, label="ERC: 5/21 = 23.8% for any ρ")
    ax.plot(rhos, np.array(w_eq_gmv) * 100, color=BLUE, linewidth=2.2, label="minimum variance")
    ax.axhline(50, color=MUTED, linestyle=":", linewidth=1.3, label="1/N")
    ax.axhline(0, color=MUTED, linewidth=0.8)
    ax.set_ylim(-45, 60)
    ax.grid(True)
    ax.set_xlabel("equity–bond correlation")
    ax.set_ylabel("equity weight (%)")
    ax.set_title("Equities 16% vol, bonds 5% vol")
    legend(ax, loc="lower left", fontsize=9)

    ax = fig.add_subplot(gs[1, 1])
    w_g, w_t = gmv(Sigma3), tangency(mu3 - rf, Sigma3)
    front = np.array([(np.sqrt(w @ Sigma3 @ w), w @ mu3) for w in
                      [(1 - t) * w_g + t * w_t for t in np.linspace(-0.5, 4.0, 300)]])
    ax.plot(front[:, 0] * 100, front[:, 1] * 100, color=GRAY, linewidth=1.8, label="efficient frontier")
    s_t = np.sqrt(w_t @ Sigma3 @ w_t)
    xs = np.linspace(0, 0.2, 50)
    ax.plot(xs * 100, (rf + (w_t @ mu3 - rf) / s_t * xs) * 100, ":", color=MUTED, label="capital market line")
    for name, mk, color in [("1/N", "o", INK2), ("60/40", "s", AQUA), ("inverse vol", "D", BLUE_LIGHT),
                            ("ERC", "*", ORANGE), ("min variance", "^", BLUE)]:
        w = port3[name]
        ax.plot(np.sqrt(w @ Sigma3 @ w) * 100, w @ mu3 * 100, mk, color=color, markersize=11 if mk == "*" else 8,
                markeredgecolor=INK, markeredgewidth=0.6, label="30/30/40" if name == "60/40" else name, zorder=3)
    ax.plot(sig_6040 * 100, lev0 * 100, "*", color=ORANGE, markersize=16, markeredgecolor=INK, zorder=4)
    ax.annotate("", xy=(sig_6040 * 100, lev0 * 100), xytext=(sig_erc * 100, mu_erc * 100),
                arrowprops=dict(arrowstyle="-|>", color=ORANGE, linewidth=1.5))
    ax.plot(sig_6040 * 100, lev1 * 100, "x", color=ORANGE, markersize=9, mew=2, zorder=4)
    ax.annotate(f"ERC levered {k:.2f}×, financed at rf: {lev0:.2%}", (sig_6040 * 100, lev0 * 100),
                xytext=(6.6, 2.55), fontsize=9.5, arrowprops=dict(arrowstyle="-", color=MUTED, linewidth=0.8))
    ax.annotate(f"financed at rf + 1%: {lev1:.2%}", (sig_6040 * 100, lev1 * 100),
                xytext=(6.6, 1.95), fontsize=9.5, arrowprops=dict(arrowstyle="-", color=MUTED, linewidth=0.8))
    ax.set_xlim(3, 16)
    ax.set_ylim(1.5, 7)
    ax.grid(True)
    ax.set_xlabel("volatility (% a year)")
    ax.set_ylabel("expected return (% a year, CHF)")
    ax.set_title("Lever ERC to the 30/30/40 volatility")
    legend(ax, loc="upper left", fontsize=8.5)

    panel(fig.add_subplot(gs[1, 2]), "Leverage and stable correlations", [
        f"30/30/40: vol {sig_6040:.2%}, return {w_6040 @ mu3:.2%}, Sharpe {(w_6040 @ mu3 - rf) / sig_6040:.3f}.",
        f"ERC levered {k:.2f}× to the same vol: CHF 1 million",
        f"borrows CHF {round((k - 1) * 1e6, -4):,.0f}; {lev0:.2%} if funded at rf,",
        f"{lev1:.2%} at rf + 1% (Sharpe {(lev1 - rf) / sig_6040:.3f}): below 30/30/40.",
        "",
        "2022-type shock, stock–bond ρ → 0.6: ERC vol",
        f"{sig_erc:.2%} → {vol_old_new:.2%}; a fund levered {k10:.2f}× to 10%",
        f"runs at {k10 * vol_old_new:.1%} until it deleverages.",
        "",
        "Misreadings: “risk parity is low risk”, “equal",
        "risk shares = equal crisis losses”, “ERC is optimal”.",
    ], fontsize=12, spacing=0.076)
    save08(fig, name="03_risk_parity.png")


# ================================================================ 08/04
def black_litterman(Pi, Sigma, P, q, Omega, tau):
    tS = tau * Sigma
    A = P @ tS @ P.T + Omega
    return Pi + tS @ P.T @ np.linalg.solve(A, q - P @ Pi)


def sheet_08_04_black_litterman():
    rng = np.random.default_rng(42)
    assets, vols, mu, Sigma = eight_asset_universe()
    N = len(assets)
    rf = 0.005
    m_true = mu - rf
    w_mkt = np.array([0.15, 0.30, 0.07, 0.03, 0.15, 0.20, 0.05, 0.05])

    delta = 0.04 / (w_mkt @ Sigma @ w_mkt)
    Pi = delta * Sigma @ w_mkt
    assert f"{np.sqrt(w_mkt @ Sigma @ w_mkt):.2%}" == "9.63%" and f"{delta:.2f}" == "4.31"
    R_hist = mu / 12 + rng.standard_normal((120, N)) @ np.linalg.cholesky(Sigma / 12).T
    m_hist = R_hist.mean(axis=0) * 12 - rf
    gap = Pi - m_true
    # the notebook's text: equity classes within 0.8 points, bonds and real estate 0.9-1.4 points too low,
    # three of the four equity classes with negative 10-year excess returns
    assert np.abs(gap[:4]).max() < 0.0085 and np.all(gap[4:] < 0)
    assert f"{-gap[4:].max() * 100:.1f}" == "0.9" and f"{-gap[4:].min() * 100:.1f}" == "1.4"
    assert np.sum(m_hist[:4] < 0) == 3

    tau = 0.05
    P = np.zeros((2, N))
    P[0, 2] = 1.0
    P[1, 3], P[1, 0] = 1.0, -1.0
    q = np.array([0.09, 0.015])
    Omega = np.diag(np.diag(P @ (tau * Sigma) @ P.T))
    mu_bl = black_litterman(Pi, Sigma, P, q, Omega, tau)
    w_bl = np.linalg.solve(delta * Sigma, mu_bl)
    prior_views, post_views = P @ Pi, P @ mu_bl
    assert [f"{v:.4f}" for v in post_views] == ["0.0826", "0.0096"]
    assert np.allclose(prior_views, [0.07406273, 0.00394475])
    Lam = tau / delta * np.linalg.solve(P @ (tau * Sigma) @ P.T + Omega, q - P @ Pi)
    assert np.allclose(w_bl - w_mkt, P.T @ Lam) and [f"{v:.4f}" for v in Lam] == ["0.0354", "0.1240"]
    moved = (post_views - prior_views) / (q - prior_views)

    scales = np.logspace(-3, 3, 61)
    path = []
    for c in scales:
        w_c = np.linalg.solve(delta * Sigma, black_litterman(Pi, Sigma, P, q, Omega * c, tau))
        path.append(w_c[[2, 3, 0]])
    path = np.array(path)
    assert [f"{v:.4f}" for v in path[0]] == ["0.1353", "0.2713", "-0.0913"]
    assert [f"{v:.4f}" for v in path[30]] == ["0.1054", "0.1540", "0.0260"]

    true_sharpe = lambda w: (w @ m_true) / np.sqrt(w @ Sigma @ w)
    L = np.linalg.cholesky(Sigma / 12)
    T = 10
    taus = [0.02, 0.1, 0.5, 2.0]
    sr = {"plug-in": []}
    sr.update({t_: [] for t_ in taus})
    for _ in range(1_000):
        R = mu / 12 + rng.standard_normal((T * 12, N)) @ L.T
        mh = R.mean(axis=0) * 12 - rf
        Sh = np.cov(R, rowvar=False) * 12
        Pi_h = delta * Sh @ w_mkt
        sr["plug-in"].append(true_sharpe(np.linalg.solve(Sh, mh)))
        for t_ in taus:
            sr[t_].append(true_sharpe(np.linalg.solve(Sh, black_litterman(Pi_h, Sh, np.eye(N), mh, Sh / T, t_))))
    sr = {k: np.array(v) for k, v in sr.items()}
    sr_mkt, sr_eq = true_sharpe(w_mkt), true_sharpe(np.full(N, 1 / N))
    sr_max = np.sqrt(m_true @ np.linalg.solve(Sigma, m_true))
    assert [f"{sr[k].mean():.3f}" for k in sr] == ["0.276", "0.465", "0.373", "0.300", "0.282"]
    assert [f"{np.quantile(sr[k], 0.05):.3f}" for k in sr] == ["0.008", "0.400", "0.188", "0.046", "0.021"]
    assert [f"{v:.3f}" for v in (sr_mkt, sr_eq, sr_max)] == ["0.466", "0.477", "0.545"]

    fig = new_figure("Black–Litterman: equilibrium prior + views = precision-weighted expected returns",
                     r"Prior $\mu \sim N(\Pi, \tau\Sigma)$ with $\Pi = \delta\Sigma w_M$;  views $P\mu = q + \varepsilon$, $\varepsilon \sim N(0,\Omega)$.   "
                     r"$\mu_{BL} = \Pi + \tau\Sigma P^\top(P\tau\Sigma P^\top + \Omega)^{-1}(q - P\Pi)$,   $w_{BL} = w_M + P^\top\Lambda$")
    gs = grid(fig, top=0.84, wspace=0.3)

    pos = np.arange(N)
    ax = fig.add_subplot(gs[0, 0])
    ax.bar(pos - 0.27, Pi * 100, width=0.27, color=BLUE, label=f"equilibrium Π (δ = {delta:.2f})", zorder=2)
    ax.bar(pos, m_true * 100, width=0.27, color=GRAY, label="true (unknown)", zorder=2)
    ax.bar(pos + 0.27, m_hist * 100, width=0.27, color=ORANGE, label="one 10-year history", zorder=2)
    ax.axhline(0, color=MUTED, linewidth=0.8)
    ax.set_xticks(pos, SHORT8, fontsize=9)
    ax.set_ylabel("expected excess return (% a year)")
    ax.grid(axis="y", zorder=0)
    ax.set_title("The prior: returns that make the market optimal")
    legend(ax, loc="upper right", fontsize=8.8)

    ax = fig.add_subplot(gs[0, 1])
    ax.bar(pos - 0.2, w_mkt * 100, width=0.38, color=GRAY, label="market weights", zorder=2)
    ax.bar(pos + 0.2, w_bl * 100, width=0.38, color=BLUE, label="Black–Litterman, two views", zorder=2)
    for j in (0, 2, 3):
        d = (w_bl[j] - w_mkt[j]) * 100
        ax.text(j + 0.3, max(w_bl[j], 0) * 100 + 1, f"{d:+.1f}", ha="center", va="bottom", fontsize=9.5, color=BLUE)
    ax.axhline(0, color=MUTED, linewidth=0.8)
    ax.set_xticks(pos, SHORT8, fontsize=9)
    ax.set_ylim(-3, 38)
    ax.set_ylabel("weight (%)")
    ax.grid(axis="y", zorder=0)
    ax.set_title("Only the assets in the views move")
    legend(ax, loc="upper right", fontsize=9)

    panel(fig.add_subplot(gs[0, 2]), "Bayes with two views (τ = 0.05)", [
        "Scalar case: prior 6% (sd 2%), view 9% (sd 3%):",
        "(6/4 + 9/9)/(1/4 + 1/9) = 6.92%, sd 1.66%.",
        "",
        "View 1: EM equities earn 9% excess of CHF cash;",
        f"  equilibrium says {prior_views[0]:.1%}, posterior {post_views[0]:.1%}.",
        "View 2: Swiss small beat large caps by 1.5%;",
        f"  equilibrium {prior_views[1]:.1%}, posterior {post_views[1]:.1%}.",
        f"He–Litterman Ω: {moved[0]:.0%} and {moved[1]:.0%} of the way.",
        "",
        f"Weights: EM +{Lam[0] * 100:.1f} points, small caps +{Lam[1] * 100:.1f}",
        "funded by Swiss large caps; the rest unchanged.",
    ], fontsize=12, spacing=0.076)

    ax = fig.add_subplot(gs[1, 0])
    for col, (name, color) in enumerate([("EM eq", ORANGE), ("Swiss small caps", BLUE), ("Swiss eq", INK2)]):
        ax.semilogx(scales, path[:, col] * 100, color=color, linewidth=2.2, label=name)
    ax.axvline(1, color=MUTED, linestyle=":", linewidth=1.2)
    ax.text(1.4, -8, "He–Litterman Ω", ha="right", fontsize=9.5, color=INK2)
    ax.axhline(0, color=MUTED, linewidth=0.8)
    ax.invert_xaxis()
    ax.grid(True, which="major")
    ax.set_xlabel("Ω scale (log; right = more confident)")
    ax.set_ylabel("weight (%)")
    ax.set_title("Confidence sets the size of the bet")
    legend(ax, loc="upper left", fontsize=9)

    ax = fig.add_subplot(gs[1, 1])
    keys = list(sr)
    bp = ax.boxplot([sr[k] for k in keys], showfliers=False, widths=0.5, patch_artist=True,
                    medianprops=dict(color=INK))
    for patch, color in zip(bp["boxes"], [ORANGE] + [BLUE_LIGHT] * 4):
        patch.set_facecolor(color)
        patch.set_edgecolor(INK2)
    ax.axhline(sr_max, color=INK, linewidth=1.3, label=f"true maximum {sr_max:.3f}")
    ax.axhline(sr_mkt, color=AQUA, linewidth=1.8, linestyle="--", label=f"market portfolio {sr_mkt:.3f}")
    for j, k in enumerate(keys):
        ax.text(j + 1, 0.635, f"{sr[k].mean():.3f}", ha="center", fontsize=9.5, color=INK2)
    ax.text(0.5, 0.68, "mean:", fontsize=9.5, color=INK2)
    ax.set_xticks(range(1, 6), ["plug-in\n(history)", "BL\nτ = 0.02", "BL\nτ = 0.1", "BL\nτ = 0.5", "BL\nτ = 2"])
    ax.set_ylim(-0.25, 0.72)
    ax.set_ylabel("true Sharpe ratio")
    ax.grid(axis="y")
    ax.set_title("10-year means as a view, 1,000 histories")
    legend(ax, loc="lower right", fontsize=8.8)

    panel(fig.add_subplot(gs[1, 2]), "What it buys, and what it does not", [
        "History as a view (P = I, Ω = Σ/T) shrinks",
        f"the plug-in toward Π. With τ = 0.02 true SR",
        f"{sr['plug-in'].mean():.3f} → {sr[0.02].mean():.3f}, 5% quantile {np.quantile(sr['plug-in'], 0.05):.3f} → {np.quantile(sr[0.02], 0.05):.3f}.",
        f"It only matches the market ({sr_mkt:.3f}): ten years",
        "of returns add no usable signal.",
        "",
        "For a CHF 100 million mandate the BL portfolio",
        "is the benchmark plus a few deliberate bets the",
        "committee can see, sized by its stated confidence.",
        "",
        "Misreadings: “BL predicts returns” (views must",
        "be good); “no views gives historical means” (Π).",
    ], fontsize=12, spacing=0.076)
    save08(fig, name="04_black_litterman_as_bayesian_updating.png")

if __name__ == "__main__":
    import sys
    only = sys.argv[1:]
    for fn in [sheet_07_01_beta, sheet_07_02_normal_equations, sheet_07_03_multi_factor, sheet_07_04_pca, sheet_08_01_mv_breaks, sheet_08_02_shrinkage, sheet_08_03_risk_parity, sheet_08_04_black_litterman]:
        if not only or any(o in fn.__name__ for o in only):
            fn()
