"""Analysis + modelling. Writes outputs/results.json (consumed by the portfolio page) and CSVs.

Three questions:
  Q1  How much of a market-fuel shock reaches consumer prices?           (distributed-lag OLS, HAC errors)
  Q2  Can headline inflation be forecast 1-6 months ahead, and is a model
      with fuel information actually better than naive baselines?          (walk-forward backtest)
  Q3  Who is winning/losing the race between income and prices by state?   (real income CAGR)
"""
import json, pathlib, warnings
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
ROOT = pathlib.Path(__file__).resolve().parent.parent
CLEAN, OUT = ROOT / "data" / "clean", ROOT / "outputs"
OUT.mkdir(parents=True, exist_ok=True)
R = {}

m = pd.read_csv(CLEAN / "master_monthly.csv", parse_dates=["date"]).set_index("date")
n = pd.read_csv(CLEAN / "cpi_national_monthly.csv", dtype={"division": str}, parse_dates=["date"])
st = pd.read_csv(CLEAN / "cpi_state_monthly.csv", dtype={"division": str}, parse_dates=["date"])
inc = pd.read_csv(CLEAN / "income_state.csv")

# =====================================================================================
# EDA headline numbers
# =====================================================================================
R["eda"] = {
    "span": [str(m.index.min().date()), str(m.index.max().date())],
    "latest": {"date": str(m.index[-1].date()), "cpi_yoy": round(m.cpi_yoy.iloc[-1], 2),
               "core_yoy": round(m.core_yoy.iloc[-1], 2), "transport_yoy": round(m.transport_yoy.iloc[-1], 2),
               "ron97_yoy": round(m.ron97_yoy.iloc[-1], 1)},
    "shock_2026": {
        "ron97_feb": round(m.loc["2026-02", "ron97"].iloc[0], 2), "ron97_apr": round(m.loc["2026-04", "ron97"].iloc[0], 2),
        "ron97_peak_yoy_2026": round(m.loc["2026", "ron97_yoy"].max(), 1),
        "cpi_yoy_feb": round(m.loc["2026-02", "cpi_yoy"].iloc[0], 2),
        "cpi_yoy_peak_2026": round(m.loc["2026", "cpi_yoy"].max(), 2),
        "transport_yoy_peak_2026": round(m.loc["2026", "transport_yoy"].max(), 2),
        "ron95_consumer": 1.99,
    },
    "episode_2022": {"ron97_peak_yoy": round(m.loc["2022", "ron97_yoy"].max(), 1),
                     "cpi_yoy_peak": round(m.loc["2022", "cpi_yoy"].max(), 2),
                     "food_yoy_peak": round(m.loc["2022", "food_yoy"].max(), 2)},
    "covid_trough": {"date": str(m.cpi_yoy.idxmin().date()), "cpi_yoy": round(m.cpi_yoy.min(), 2)},
}
# 2026 shock vs 2022 shock: similar market-fuel move, very different headline outcome
R["eda"]["ratio_2026"] = round(R["eda"]["shock_2026"]["cpi_yoy_peak_2026"] - R["eda"]["shock_2026"]["cpi_yoy_feb"], 2)

_c95 = pd.read_csv(CLEAN / "fuel_weekly.csv", parse_dates=["date"]).set_index("date")["ron95_consumer"]
_chg = _c95.diff().abs()
R["eda"]["ron95_regime"] = {"last_floating_change": str(_chg[(_chg > 1e-9) & (_chg.index < "2025-09-01")].index.max().date()),
                            "fixed_price": float(_c95["2022-01-01":"2025-08-31"].iloc[0]), "budi95_from": "2025-09-30",
                            "budi95_price": float(_c95.iloc[-1]), "ron95_market_yoy_jan2026": round(float(m.loc["2026-01", "ron95_market_yoy"].iloc[0]), 1)}
# division table (latest)
last = n.date.max()
R["divisions_latest"] = (n[(n.date == last) & (n.division != "overall")]
                         .sort_values("yoy_pct", ascending=False)[["division_name", "yoy_pct"]]
                         .round(2).values.tolist())

# =====================================================================================
# Q1  Pass-through: monthly % change of CPI on lags of RON97 monthly % change
# =====================================================================================
d = m.copy()
LAGS = 4  # contemporaneous + 3 lags
for k in range(LAGS):
    d[f"ron97_l{k}"] = d["ron97_mom"].shift(k)
d["ron95c_chg"] = d["ron95_consumer_mom"].fillna(0)
d["covid"] = ((d.index >= "2020-03-01") & (d.index <= "2020-12-01")).astype(float)
reg = d.dropna(subset=[f"ron97_l{LAGS-1}", "transport_mom", "cpi_mom"])
xcols = [f"ron97_l{k}" for k in range(LAGS)]


def fit(y, cols, data):
    X = sm.add_constant(data[cols]); mod = sm.OLS(data[y], X).fit(cov_type="HAC", cov_kwds={"maxlags": 3})
    return mod


def cumulative(mod, cols):
    """Sum of lag coefficients with HAC CI (linear combination t-test)."""
    L = np.zeros(len(mod.params)); L[[list(mod.params.index).index(c) for c in cols]] = 1
    t = mod.t_test(L); lo, hi = t.conf_int()[0]
    return {"estimate": float(t.effect[0]), "ci_low": float(lo), "ci_high": float(hi), "p": float(t.pvalue)}


R["passthrough"] = {"n_months": int(len(reg)), "sample": [str(reg.index.min().date()), str(reg.index.max().date())]}
no2020 = reg[~((reg.index >= "2020-03-01") & (reg.index <= "2020-12-01"))]
# (a) whole-sample estimates, two COVID treatments. Primary = exclude 2020: during 2020 fuel and transport prices fell
# together because demand collapsed, which an intercept dummy cannot absorb (cumulative estimate moves 0.21 -> 0.11).
for y in ["transport_mom", "cpi_mom", "food_mom"]:
    for label, data in [("with_covid_dummy", reg), ("excl_2020", no2020)]:
        cols = xcols + (["covid"] if label == "with_covid_dummy" else [])
        mod = fit(y, cols, data)
        R["passthrough"].setdefault(y, {})[label] = {
            "cumulative_3m": cumulative(mod, xcols), "r2": float(mod.rsquared), "n": int(len(data)),
            "lag_coefs": {c: round(float(mod.params[c]), 4) for c in xcols},
            "lag_se": {c: round(float(mod.bse[c]), 4) for c in xcols}}

# (b) regime split: RON95 pump price floated until Mar-2021 (consumer price changed in 32 months), administered after.
no2020 = no2020.copy()
no2020["fixed"] = (no2020.index >= "2021-04-01").astype(float)
for k in range(LAGS):
    no2020[f"ron97_l{k}_x"] = no2020[f"ron97_l{k}"] * no2020["fixed"]
xint = [f"ron97_l{k}_x" for k in range(LAGS)]
R["passthrough"]["regime"] = {"split": "2021-04-01", "floating_n": int((no2020.fixed == 0).sum()), "fixed_n": int((no2020.fixed == 1).sum())}
for y in ["transport_mom", "cpi_mom"]:
    mod = fit(y, xcols + xint + ["fixed"], no2020)
    L_float = np.zeros(len(mod.params)); L_fixed = np.zeros(len(mod.params))
    for c in xcols: L_float[list(mod.params.index).index(c)] = 1; L_fixed[list(mod.params.index).index(c)] = 1
    for c in xint: L_fixed[list(mod.params.index).index(c)] = 1
    out = {}
    for nm, L in [("floating", L_float), ("administered", L_fixed)]:
        tt = mod.t_test(L); lo, hi = tt.conf_int()[0]
        out[nm] = {"estimate": float(tt.effect[0]), "ci_low": float(lo), "ci_high": float(hi), "p": float(tt.pvalue)}
    R["passthrough"]["regime"][y] = out

# (c) genuine out-of-sample test: fit on administered-price months up to 2026-02, predict the Mar-Oct 2026 shock
train_oos = no2020[(no2020.index >= "2021-04-01") & (no2020.index <= "2026-02-01")]
R["passthrough"]["oos_2026"] = {"train_n": int(len(train_oos))}
shock_idx = d.loc["2026-03-01":"2026-10-01"]
for y, col in [("transport_mom", "07"), ("cpi_mom", "overall")]:
    mod = sm.OLS(train_oos[y], sm.add_constant(train_oos[xcols])).fit()
    pred = mod.predict(sm.add_constant(shock_idx[xcols], has_constant="add"))
    sd = float(np.sqrt(mod.scale))
    series_ = n[n.division == col].set_index("date")["index"]
    actual = (series_["2026-10-01"] / series_["2026-02-01"] - 1) * 100
    pc = ((1 + pred / 100).prod() - 1) * 100
    band = 1.96 * sd * np.sqrt(len(pred))
    const_only = ((1 + float(mod.params["const"]) / 100) ** len(pred) - 1) * 100  # prediction with fuel terms set to zero
    R["passthrough"]["oos_2026"][y] = {"const_only_pct": round(float(const_only), 2), "predicted_pct": round(float(pc), 2), "approx_lo": round(float(pc - band), 2),
                                        "approx_hi": round(float(pc + band), 2), "actual_pct": round(float(actual), 2),
                                        "resid_sd": round(sd, 3)}
# Interpretation helper: what a +60% market-fuel move implies under each regime (percent of the CPI index)
for y in ["transport_mom", "cpi_mom"]:
    R["passthrough"][y]["effect_of_60pct_fuel"] = {nm: {k: round(v[k] * 60, 2) for k in ["estimate", "ci_low", "ci_high"]}
                                                 for nm, v in R["passthrough"]["regime"][y].items()}
# Realised 2026 episode (descriptive, no model): index move Feb -> Apr and Feb -> Oct
tp = n[n.division == "07"].set_index("date")["index"]; ov = n[n.division == "overall"].set_index("date")["index"]
R["realised_2026"] = {
    "transport_idx_pct_feb_to_oct": round((tp["2026-10-01"] / tp["2026-02-01"] - 1) * 100, 2),
    "overall_idx_pct_feb_to_oct": round((ov["2026-10-01"] / ov["2026-02-01"] - 1) * 100, 2),
    "ron97_pct_feb_to_oct": round((m.loc["2026-10", "ron97"].iloc[0] / m.loc["2026-02", "ron97"].iloc[0] - 1) * 100, 1),
    "same_window_prior_year_overall_pct": round((ov["2025-10-01"] / ov["2025-02-01"] - 1) * 100, 2),
}

# =====================================================================================
# Q2  Forecast headline YoY inflation, direct multi-horizon, walk-forward (expanding window)
# =====================================================================================
f = m.copy()
feat = pd.DataFrame(index=f.index)
feat["yoy"] = f.cpi_yoy; feat["yoy_l1"] = f.cpi_yoy.shift(1); feat["yoy_l3"] = f.cpi_yoy.shift(3)
feat["mom"] = f.cpi_mom; feat["mom_l1"] = f.cpi_mom.shift(1)
feat["transport_mom"] = f.transport_mom
CPI_ONLY = list(feat.columns)
feat["ron97_3m"] = f.ron97_mom.rolling(3).sum()
feat["ron97_mom"] = f.ron97_mom; feat["ron97_mom_l1"] = f.ron97_mom.shift(1); feat["ron97_mom_l2"] = f.ron97_mom.shift(2)
FUEL = ["ron97_mom", "ron97_mom_l1", "ron97_mom_l2"]
HORIZONS = [1, 2, 3, 4, 5, 6]
MIN_TRAIN = 48


def make_models():
    return {
        "Persistence (last YoY)": None,
        "AR direct (CPI only, OLS)": ("ols", CPI_ONLY),
        "Ridge (CPI only)": ("ridge", CPI_ONLY),
        "AR + one fuel term (OLS)": ("ols", CPI_ONLY + ["ron97_3m"]),  # identical to the AR model plus one fuel feature
        "Ridge (CPI + fuel)": ("ridge", CPI_ONLY + FUEL),
        "Boosted trees (CPI + fuel)": ("gbr", CPI_ONLY + FUEL),
    }


def fit_predict(kind, cols, Xtr, ytr, Xte):
    if kind == "ols":
        mod = sm.OLS(ytr, sm.add_constant(Xtr[cols])).fit()
        return mod.predict(sm.add_constant(Xte[cols], has_constant="add"))
    if kind == "ridge":
        mod = make_pipeline(StandardScaler(), Ridge(alpha=10.0)).fit(Xtr[cols], ytr)
        return mod.predict(Xte[cols])
    mod = GradientBoostingRegressor(n_estimators=150, max_depth=2, learning_rate=0.05, subsample=0.8, random_state=0)
    mod.fit(Xtr[cols], ytr); return mod.predict(Xte[cols])


rows = []
for h in HORIZONS:
    y = f.cpi_yoy.shift(-h)  # target: YoY h months after origin t
    data = feat.join(y.rename("y")).dropna()
    # strictly causal: a training row (t, y_{t+h}) is usable at origin T only if t+h <= T
    idx = data.index
    for T in range(MIN_TRAIN, len(idx)):
        origin = idx[T]
        train = data[(data.index + pd.DateOffset(months=h)) <= origin]
        if len(train) < MIN_TRAIN - h:
            continue
        test = data.loc[[origin]]
        for name, spec in make_models().items():
            if spec is None:
                p = float(test["yoy"].iloc[0])
            else:
                kind, cols = spec; p = float(np.ravel(fit_predict(kind, cols, train, train["y"], test))[0])
            rows.append({"h": h, "origin": origin, "model": name, "pred": p, "actual": float(test["y"].iloc[0])})
bt = pd.DataFrame(rows); bt["err"] = bt.pred - bt.actual
bt.to_csv(OUT / "backtest_predictions.csv", index=False)
R["forecast"] = {"min_train_months": MIN_TRAIN, "first_origin": str(bt.origin.min().date()),
                 "last_origin": str(bt.origin.max().date()), "table": {}}
for h, g in bt.groupby("h"):
    tab = {}
    base = g[g.model == "Persistence (last YoY)"].set_index("origin")["err"].abs()
    for name, gg in g.groupby("model"):
        e = gg.set_index("origin")["err"]
        tab[name] = {"mae": round(float(e.abs().mean()), 3), "rmse": round(float(np.sqrt((e ** 2).mean())), 3),
                     "n": int(len(e)), "beats_persistence_share": round(float((e.abs() < base.reindex(e.index)).mean()), 2)}
    R["forecast"]["table"][str(h)] = tab
# Same, but restricted to the 2026 shock window, where fuel information should matter most
shock = bt[(bt.origin >= "2026-02-01")]
R["forecast"]["shock_window_mae"] = {str(h): {nm: round(float(gg.err.abs().mean()), 3) for nm, gg in g.groupby("model")}
                                      for h, g in shock.groupby("h")}
# Direction of the fuel model's miss during the 2026 shock (positive = over-forecast)
R["forecast"]["shock_window_bias"] = {str(h): {nm: round(float(gg.err.mean()), 3) for nm, gg in g.groupby("model")} for h, g in shock.groupby("h")}
# Diebold-Mariano style paired test (squared error, h=1 and 3) of Ridge(CPI+fuel) vs persistence & vs CPI-only ridge
dm = {}
for h, g in bt.groupby("h"):
    p = g.pivot(index="origin", columns="model", values="err")
    for fm_name, other in [("Ridge (CPI + fuel)", "Persistence (last YoY)"), ("Ridge (CPI + fuel)", "Ridge (CPI only)"), ("AR + one fuel term (OLS)", "AR direct (CPI only, OLS)")]:
        diff = p[fm_name] ** 2 - p[other] ** 2
        t = diff.mean() / (diff.std(ddof=1) / np.sqrt(len(diff)))
        dm[f"h{h}|{fm_name}|vs|{other}"] = {"mean_sqerr_diff": round(float(diff.mean()), 4),
                                                                   "t": round(float(t), 2), "p_naive": round(float(2 * (1 - stats.norm.cdf(abs(t)))), 3)}
R["forecast"]["paired_tests"] = dm

# Out-of-sample forecast from the latest origin, with empirical-error intervals from the backtest
# Pre-declared rule (set before looking at results): use persistence unless another model beats its MAE by >=10%.
best = {}
for h in HORIZONS:
    tab = R["forecast"]["table"][str(h)]
    cand = min(tab, key=lambda k: tab[k]["mae"])
    best[h] = cand if tab[cand]["mae"] <= 0.9 * tab["Persistence (last YoY)"]["mae"] else "Persistence (last YoY)"
R["forecast"]["selection_rule"] = "persistence unless another model has MAE at least 10% lower"
R["forecast"]["best_model_by_mae"] = {str(h): min(R["forecast"]["table"][str(h)], key=lambda k: R["forecast"]["table"][str(h)][k]["mae"]) for h in HORIZONS}
R["forecast"]["selected_model"] = {str(h): best[h] for h in HORIZONS}
fc = []
last_row = feat.iloc[[-1]]
for h in range(1, 7):
    hh = h
    y = f.cpi_yoy.shift(-hh); data = feat.join(y.rename("y")).dropna()
    spec = make_models()[best[hh]]
    pt = float(last_row["yoy"].iloc[0]) if spec is None else float(np.ravel(fit_predict(spec[0], spec[1], data, data["y"], last_row))[0])
    errs = bt[(bt.h == hh) & (bt.model == best[hh])]["err"]
    fc.append({"month": str((m.index[-1] + pd.DateOffset(months=h)).date()), "h": h, "fitted_h": hh, "model": best[hh],
               "point": round(pt, 2), "lo80": round(pt - float(errs.quantile(0.9)), 2), "hi80": round(pt - float(errs.quantile(0.1)), 2)})
R["forecast"]["forward"] = fc
pd.DataFrame(fc).to_csv(OUT / "forecast_forward.csv", index=False)

# =====================================================================================
# Q3  State: real income growth vs inflation (matched windows)
# =====================================================================================
Y0, Y1 = 2012, 2024
so = st[st.division == "overall"].assign(year=lambda x: x.date.dt.year).groupby(["state", "year"])["index"].mean().unstack()
ymap = inc[inc.year.isin([Y0, Y1])].pivot(index="state", columns="year", values=["income_median", "income_mean"])
yrs = Y1 - Y0
tab = pd.DataFrame(index=so.index)
tab["region"] = inc.drop_duplicates("state").set_index("state")["region"]
tab["infl_cagr"] = ((so[Y1] / so[Y0]) ** (1 / yrs) - 1) * 100
tab["median_cagr"] = ((ymap["income_median"][Y1] / ymap["income_median"][Y0]) ** (1 / yrs) - 1) * 100
tab["real_median_cagr"] = ((1 + tab.median_cagr / 100) / (1 + tab.infl_cagr / 100) - 1) * 100
tab["median_2012"] = ymap["income_median"][Y0]; tab["median_2024"] = ymap["income_median"][Y1]
tab["real_median_total_pct"] = ((tab.median_2024 / tab.median_2012) / (so[Y1] / so[Y0]) - 1) * 100
tab = tab.sort_values("real_median_cagr", ascending=False).round(3)
tab.reset_index().to_csv(OUT / "state_real_income.csv", index=False)
rho1 = stats.spearmanr(tab.median_2012, tab.infl_cagr)
rho2 = stats.spearmanr(tab.median_cagr, tab.infl_cagr)
R["state"] = {
    "window": [Y0, Y1],
    "table": tab.reset_index().to_dict(orient="records"),
    "spearman_income2012_vs_inflation": {"rho": round(float(rho1.statistic), 2), "p": round(float(rho1.pvalue), 3), "n": int(len(tab))},
    "spearman_incomegrowth_vs_inflation": {"rho": round(float(rho2.statistic), 2), "p": round(float(rho2.pvalue), 3), "n": int(len(tab))},
    "national_real_median_range": [round(float(tab.real_median_cagr.min()), 2), round(float(tab.real_median_cagr.max()), 2)],
}
# Robustness: do real-income rankings survive other window / statistic choices?
def real_rank(y0, col):
    ym = inc[inc.year.isin([y0, Y1])].pivot(index="state", columns="year", values=col)
    g = (ym[Y1] / ym[y0]) / (so[Y1] / so[y0])
    return g ** (1 / (Y1 - y0)) - 1
alt = pd.DataFrame({"median_2012": real_rank(2012, "income_median"), "mean_2012": real_rank(2012, "income_mean"),
                    "median_2014": real_rank(2014, "income_median"), "median_2016": real_rank(2016, "income_median")})
R["state"]["rank_robustness_spearman_vs_primary"] = {c: round(float(stats.spearmanr(alt["median_2012"], alt[c]).statistic), 2) for c in alt.columns if c != "median_2012"}
# Transport shock heterogeneity (descriptive): transport index Feb -> Apr 2026 by state
tr = st[st.division == "07"].pivot(index="date", columns="state", values="index")
shock_state = ((tr.loc["2026-04-01"] / tr.loc["2026-02-01"] - 1) * 100).sort_values(ascending=False).round(2)
R["state"]["transport_feb_to_apr_2026"] = shock_state.to_dict()
R["state"]["transport_national_feb_to_apr_2026"] = round(float((n[n.division == "07"].set_index("date")["index"]["2026-04-01"] / n[n.division == "07"].set_index("date")["index"]["2026-02-01"] - 1) * 100), 2)
_i24 = inc[inc.year == 2024].set_index("state")["income_median"]
R["state"]["transport_shock_vs_income2024_spearman"] = {"rho": round(float(stats.spearmanr(_i24.reindex(shock_state.index), shock_state).statistic), 2),
                                                        "p": round(float(stats.spearmanr(_i24.reindex(shock_state.index), shock_state).pvalue), 3)}
# Dispersion of state inflation over time
yy = st[st.division == "overall"].pivot(index="date", columns="state", values="yoy_pct")
R["state"]["dispersion_yoy_std"] = {str(k): round(float(v), 3) for k, v in yy.std(axis=1).groupby(yy.index.year).mean().dropna().items()}

# ----- series for the page -----
series = {
    "dates": [d_.strftime("%Y-%m") for d_ in m.index],
    "cpi_yoy": m.cpi_yoy.round(2).tolist(), "core_yoy": m.core_yoy.round(2).where(m.core_yoy.notna(), None).tolist(),
    "transport_yoy": m.transport_yoy.round(2).tolist(), "food_yoy": m.food_yoy.round(2).tolist(),
    "ron97": m.ron97.round(3).tolist(), "ron95_market": m.ron95_market.round(3).tolist(),
    "ron95_consumer": m.ron95_consumer.round(3).tolist(), "diesel_market": m.diesel_market.round(3).tolist(),
}
R["series"] = series
bt_h1 = bt[(bt.h == 3) & bt.model.isin(["Persistence (last YoY)", "Ridge (CPI + fuel)", "AR direct (CPI only, OLS)"])]
R["backtest_h3"] = {nm: {"dates": [(o + pd.DateOffset(months=3)).strftime("%Y-%m") for o in g.origin],
                         "pred": g.pred.round(2).tolist(), "actual": g.actual.round(2).tolist()} for nm, g in bt_h1.groupby("model")}
(OUT / "results.json").write_text(json.dumps(R, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
print(json.dumps({k: v for k, v in R.items() if k not in ("series", "backtest_h3", "state")}, indent=1, ensure_ascii=False, default=str))
print(tab[["region", "infl_cagr", "median_cagr", "real_median_cagr"]])
print({k: R["state"][k] for k in ["spearman_income2012_vs_inflation", "spearman_incomegrowth_vs_inflation"]})
