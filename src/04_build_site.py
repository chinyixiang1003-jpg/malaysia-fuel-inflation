"""Build docs/index.html from the pipeline outputs.

Every number in the page text comes from outputs/results.json (via [[tokens]]); the charts read an embedded
DATA object built here. Fill site/profile.json to add your name, email and links to the page header.
"""
import datetime, html, json, pathlib, re, urllib.parse
import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parent.parent
R = json.loads((ROOT / "outputs" / "results.json").read_text(encoding="utf-8"))
LOG = json.loads((ROOT / "data" / "clean" / "cleaning_log.json").read_text(encoding="utf-8"))
MAN = json.loads((ROOT / "data" / "raw" / "manifest.json").read_text(encoding="utf-8"))
PROFILE = json.loads((ROOT / "site" / "profile.json").read_text(encoding="utf-8"))
m = pd.read_csv(ROOT / "data" / "clean" / "master_monthly.csv", parse_dates=["date"]).set_index("date")
nat = pd.read_csv(ROOT / "data" / "clean" / "cpi_national_monthly.csv", dtype={"division": str}, parse_dates=["date"])

MINUS = "−"


def f(v, d=1):
    return (MINUS if v < 0 else "") + f"{abs(v):.{d}f}"


def lst(s, d=4):
    return [None if pd.isna(v) else round(float(v), d) for v in s]


SHORT = {"Food & beverages": "Food & beverages", "Alcohol & tobacco": "Alcohol & tobacco", "Clothing & footwear": "Clothing & footwear",
         "Housing, water, electricity & fuels": "Housing & utilities", "Furnishings & household maintenance": "Furnishings & upkeep",
         "Health": "Health", "Transport": "Transport", "Information & communication": "Info & communication",
         "Recreation, sport & culture": "Recreation & culture", "Education": "Education",
         "Restaurants & accommodation": "Restaurants & lodging", "Insurance & financial services": "Insurance & finance",
         "Personal care & misc.": "Personal care & misc."}
MODELS = [("AR direct (CPI only, OLS)", "Autoregression"), ("Ridge (CPI only)", "Ridge, CPI only"),
          ("AR + one fuel term (OLS)", "Autoregression + one fuel term"), ("Ridge (CPI + fuel)", "Ridge, CPI + fuel"),
          ("Boosted trees (CPI + fuel)", "Boosted trees, CPI + fuel")]
FUEL_MODELS = ["AR + one fuel term (OLS)", "Ridge (CPI + fuel)", "Boosted trees (CPI + fuel)"]
HZ = [1, 2, 3, 4, 5, 6]
PERSIST = "Persistence (last YoY)"
FT = R["forecast"]["table"]

# ------------------------------------------------------------------ DATA for the charts
tr_idx = nat[nat.division == "07"].set_index("date")["index"].reindex(m.index)
D = {
    "months": [d.strftime("%Y-%m") for d in m.index],
    "ron97": lst(m.ron97, 3), "ron95c": lst(m.ron95_consumer, 3), "tr_idx": lst(tr_idx, 2), "cpi_yoy": lst(m.cpi_yoy, 3),
    "divisions": [{"name": n_, "short": SHORT[n_], "yoy": y} for n_, y in R["divisions_latest"]],
    "state_shock": [{"state": k, "pct": v} for k, v in R["state"]["transport_feb_to_apr_2026"].items()],
    "nat_shock": R["state"]["transport_national_feb_to_apr_2026"],
}
reg = R["passthrough"]["regime"]
D["pt"] = {
    "transport": {k: {**reg["transport_mom"][k], "n": reg["floating_n"] if k == "floating" else reg["fixed_n"]} for k in ("floating", "administered")},
    "headline": {k: {**reg["cpi_mom"][k], "n": reg["floating_n"] if k == "floating" else reg["fixed_n"]} for k in ("floating", "administered")},
    "oos": {"transport": R["passthrough"]["oos_2026"]["transport_mom"], "headline": R["passthrough"]["oos_2026"]["cpi_mom"]},
}
D["fc"] = {"horizons": HZ, "persist": [FT[str(h)][PERSIST]["mae"] for h in HZ],
           "models": [{"name": nm, "mae": [FT[str(h)][k]["mae"] for h in HZ], "beats": [FT[str(h)][k]["beats_persistence_share"] for h in HZ]} for k, nm in MODELS]}
bt = R["backtest_h3"]
D["bt3"] = {"dates": bt[PERSIST]["dates"], "actual": bt[PERSIST]["actual"], "persist": bt[PERSIST]["pred"], "fuel": bt["Ridge (CPI + fuel)"]["pred"]}
D["fwd"] = {"hist_months": D["months"][-24:], "hist": D["cpi_yoy"][-24:],
            "fc": [{"month": x["month"][:7], "point": x["point"], "lo80": x["lo80"], "hi80": x["hi80"]} for x in R["forecast"]["forward"]]}
D["states"] = [{"state": r["state"], "region": r["region"], "income": r["median_cagr"], "infl": r["infl_cagr"], "real": r["real_median_cagr"],
                "m2012": r["median_2012"], "m2024": r["median_2024"]} for r in R["state"]["table"]]
D["issues"] = [{"table": i["table"], "issue": i["issue"], "action": i["action"], "rows": i["rows_affected"]} for i in LOG["issues"]]


def asof(s):
    s = str(s)
    if re.fullmatch(r"\d{4}-\d{2}", s):
        return datetime.date(int(s[:4]), int(s[5:7]), 1).strftime("%b %Y")
    if re.match(r"\d{4}-\d{2}-\d{2}", s):
        d = datetime.date.fromisoformat(s[:10]); return f"{d.day} {d.strftime('%b %Y')}"
    return s


WHAT = {"cpi_headline": "CPI by division, national, monthly", "cpi_core": "Core CPI by division, monthly", "cpi_state": "CPI by state and division, monthly",
        "fuelprice": "Weekly petrol and diesel prices", "hh_income_state": "Household income by state, survey years"}
PUB = {"cpi_headline": "DOSM", "cpi_core": "DOSM", "cpi_state": "DOSM", "fuelprice": "MOF", "hh_income_state": "DOSM"}
D["sources"] = [{"id": k, "url": f"https://data.gov.my/data-catalogue/{k}", "publisher": PUB[k], "what": WHAT[k], "asof": asof(v["data_as_of"]), "rows": v["rows"]}
                for k, v in MAN.items()]

# ------------------------------------------------------------------ text tokens
E, P, O, S_, F = R["eda"], R["passthrough"], R["passthrough"]["oos_2026"], R["state"], R["forecast"]
sh = E["shock_2026"]
st_sorted = sorted(S_["transport_feb_to_apr_2026"].items(), key=lambda kv: kv[1])
real_sorted = sorted(S_["table"], key=lambda r: r["real_median_cagr"])
dmt = F["paired_tests"]
ratios = {k: [FT[str(h)][k]["mae"] / FT[str(h)][PERSIST]["mae"] for h in HZ] for k, _ in MODELS}
fuel_ratios = [r for k in FUEL_MODELS for r in ratios[k]]
other_ratios = [r for k, _ in MODELS for r in ratios[k]]
n_issues = len(LOG["issues"])
last = m.index[-1]
fwd = R["forecast"]["forward"]
reg_t, reg_c = P["regime"]["transport_mom"], P["regime"]["cpi_mom"]
whole = P["transport_mom"]
d_ = lambda s: datetime.date.fromisoformat(s)
fd = lambda s: f"{d_(s).day} {d_(s).strftime('%B %Y')}"
alc = next(y for n_, y in R["divisions_latest"] if n_ == "Alcohol & tobacco")
rob = S_["rank_robustness_spearman_vs_primary"]
NUMW = {5: "Five", 6: "Six", 7: "Seven", 8: "Eight", 9: "Nine", 10: "Ten", 11: "Eleven", 12: "Twelve"}
def profile_link(key):
    """A link from profile.json. It must be a full https address; anything else is a typo or a settings page."""
    u = (PROFILE.get(key) or "").strip()
    if not u:
        return None
    p = urllib.parse.urlparse(u)
    assert p.scheme == "https" and p.netloc, f"site/profile.json: '{key}' must be a full https:// link, got {u!r}"
    if key == "linkedin":
        assert (p.netloc == "linkedin.com" or p.netloc.endswith(".linkedin.com")) and p.path.startswith("/in/"), \
            "site/profile.json: 'linkedin' must be your public profile, like https://www.linkedin.com/in/your-name"
        u = urllib.parse.urlunparse(p._replace(query="", fragment=""))   # drop tracking tails such as ?utm_source=...
    return u

byline = ""
bits = [html.escape(PROFILE["name"])] if PROFILE.get("name") else []
if PROFILE.get("tagline"):
    bits.append(html.escape(PROFILE["tagline"]))
for key, label in (("github", "GitHub"), ("linkedin", "LinkedIn"), ("website", "Website")):
    u = profile_link(key)
    if u:
        bits.append(f'<a href="{html.escape(u, quote=True)}">{label}</a>')
email = (PROFILE.get("email") or "").strip()
if email:
    assert re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", email), f"site/profile.json: 'email' does not look like an address: {email!r}"
    bits.append(f'<a href="mailto:{html.escape(email, quote=True)}">Email</a>')
if bits:
    byline = '<p class="byline">' + " · ".join(bits) + "</p>"

T = {
    "byline": byline,
    "asof_cpi": last.strftime("%B %Y"), "last_month_short": last.strftime("%b %Y"), "downloaded": fd(MAN["cpi_headline"]["downloaded"]),
    "ron97_yoy": f(E["latest"]["ron97_yoy"], 0), "ron97_feb": f(sh["ron97_feb"], 2), "ron97_apr": f(sh["ron97_apr"], 2),
    "ron97_oct": f(m.loc[last, "ron97"], 2), "ron97_feb_oct_pct": f(R["realised_2026"]["ron97_pct_feb_to_oct"], 0),
    "cpi_idx_feb_oct": f(R["realised_2026"]["overall_idx_pct_feb_to_oct"], 2), "cpi_idx_prior": f(R["realised_2026"]["same_window_prior_year_overall_pct"], 2),
    "tr_idx_feb_oct": f(R["realised_2026"]["transport_idx_pct_feb_to_oct"], 1),
    "cpi_yoy": f(E["latest"]["cpi_yoy"], 1), "cpi_yoy_feb": f(sh["cpi_yoy_feb"], 1), "tr_yoy": f(E["latest"]["transport_yoy"], 1),
    "cpi_yoy_peak": f(sh["cpi_yoy_peak_2026"], 1), "cpi_peak_month": m.loc["2026", "cpi_yoy"].idxmax().strftime("%B %Y"), "ratio26": f(E["ratio_2026"], 1),
    "ron97_2022_peak": f(E["episode_2022"]["ron97_peak_yoy"], 0), "cpi_2022_peak": f(E["episode_2022"]["cpi_yoy_peak"], 2), "food_2022_peak": f(E["episode_2022"]["food_yoy_peak"], 1),
    "budi_price": f(E["ron95_regime"]["budi95_price"], 2), "budi_from": fd(E["ron95_regime"]["budi95_from"]),
    "ron95_last_float": fd(E["ron95_regime"]["last_floating_change"]), "ron95_fixed": f(E["ron95_regime"]["fixed_price"], 2),
    "ron95_market_yoy_jan": f(E["ron95_regime"]["ron95_market_yoy_jan2026"], 0),
    "raw_rows": f"{sum(v['rows'] for v in MAN.values()):,}", "n_issues": str(n_issues), "n_issues_word": NUMW[n_issues],
    "n_change_rows": str(next(i["rows_affected"] for i in LOG["issues"] if "stacked" in i["issue"])),
    "n_months": str(len(m)), "n_model_months": str(int(round(P["n_months"] / 10.0) * 10)),
    "alc_yoy": f(alc, 1),
    "state_min": f(st_sorted[0][1], 1), "state_min_name": st_sorted[0][0], "state_max": f(st_sorted[-1][1], 1), "state_max_name": st_sorted[-1][0],
    "nat_shock": f(S_["transport_national_feb_to_apr_2026"], 1),
    "rho_tr_inc": f(S_["transport_shock_vs_income2024_spearman"]["rho"], 2), "p_tr_inc": f(S_["transport_shock_vs_income2024_spearman"]["p"], 2),
    "pt_tr_float": f(reg_t["floating"]["estimate"], 2), "pt_tr_fixed": f(reg_t["administered"]["estimate"], 2),
    "pt_tr_float_lo": f(reg_t["floating"]["ci_low"], 2), "pt_tr_float_hi": f(reg_t["floating"]["ci_high"], 2),
    "pt_tr_fixed_lo": f(reg_t["administered"]["ci_low"], 2), "pt_tr_fixed_hi": f(reg_t["administered"]["ci_high"], 2),
    "pt_cpi_float": f(reg_c["floating"]["estimate"], 3), "pt_cpi_fixed": f(reg_c["administered"]["estimate"], 3),
    "pt_cpi_fixed_lo": f(reg_c["administered"]["ci_low"], 3), "pt_cpi_fixed_hi": f(reg_c["administered"]["ci_high"], 3),
    "pt_tr_covid": f(whole["with_covid_dummy"]["cumulative_3m"]["estimate"], 2), "pt_tr_whole": f(whole["excl_2020"]["cumulative_3m"]["estimate"], 2),
    "eff60_tr_fixed": f(P["transport_mom"]["effect_of_60pct_fuel"]["administered"]["estimate"], 1),
    "eff60_tr_float": f(P["transport_mom"]["effect_of_60pct_fuel"]["floating"]["estimate"], 1),
    "oos_n": str(O["train_n"]),
    "oos_tr_pred": f(O["transport_mom"]["predicted_pct"], 1), "oos_tr_lo": f(O["transport_mom"]["approx_lo"], 1), "oos_tr_hi": f(O["transport_mom"]["approx_hi"], 1),
    "oos_tr_act": f(O["transport_mom"]["actual_pct"], 1),
    "oos_cpi_pred": f(O["cpi_mom"]["predicted_pct"], 1), "oos_cpi_lo": f(O["cpi_mom"]["approx_lo"], 1), "oos_cpi_hi": f(O["cpi_mom"]["approx_hi"], 1),
    "oos_cpi_act": f(O["cpi_mom"]["actual_pct"], 2), "oos_cpi_const": f(O["cpi_mom"]["const_only_pct"], 2),
    "bt_first": datetime.date.fromisoformat(F["first_origin"]).strftime("%B %Y"),
    "bt_n1": str(FT["1"][PERSIST]["n"]), "bt_n6": str(FT["6"][PERSIST]["n"]),
    "best_gain": f((1 - min(r for k, _ in MODELS for r in ratios[k])) * 100, 0),
    "fuel_worse_min": f((min(fuel_ratios) - 1) * 100, 0), "fuel_worse_max": f((max(fuel_ratios) - 1) * 100, 0),
    "p_h1": f(dmt["h1|Ridge (CPI + fuel)|vs|Persistence (last YoY)"]["p_naive"], 3), "p_h3": f(dmt["h3|Ridge (CPI + fuel)|vs|Persistence (last YoY)"]["p_naive"], 3),
    "p_h6": f(dmt["h6|Ridge (CPI + fuel)|vs|Persistence (last YoY)"]["p_naive"], 3),
    "bias_fuel3": f(F["shock_window_bias"]["3"]["Ridge (CPI + fuel)"], 2), "bias_p3": f(abs(F["shock_window_bias"]["3"][PERSIST]), 2),
    "fwd_pt": f(fwd[0]["point"], 1), "fwd1_lo": f(fwd[0]["lo80"], 1), "fwd1_hi": f(fwd[0]["hi80"], 1), "fwd6_lo": f(fwd[5]["lo80"], 1), "fwd6_hi": f(fwd[5]["hi80"], 1),
    "fwd_first": datetime.date.fromisoformat(fwd[0]["month"]).strftime("%B %Y"), "fwd_last": datetime.date.fromisoformat(fwd[-1]["month"]).strftime("%B %Y"),
    "real_min": f(real_sorted[0]["real_median_cagr"], 1), "real_min_name": real_sorted[0]["state"],
    "real_max": f(real_sorted[-1]["real_median_cagr"], 1), "real_max_name": real_sorted[-1]["state"],
    "rho_inc_infl": f(S_["spearman_income2012_vs_inflation"]["rho"], 2), "p_inc_infl": f(S_["spearman_income2012_vs_inflation"]["p"], 3),
    "rho_g_infl": f(S_["spearman_incomegrowth_vs_inflation"]["rho"], 2), "p_g_infl": f(S_["spearman_incomegrowth_vs_inflation"]["p"], 2),
    "rob_mean": f(rob["mean_2012"], 2), "rob_2014": f(rob["median_2014"], 2), "rob_2016": f(rob["median_2016"], 2),
}

# ---- qualitative claims made in the page text: the build fails if the data no longer supports them
NUMWORD = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six"}
n_best = sum(1 for h in HZ if F["best_model_by_mae"][str(h)] == PERSIST)
T["n_persist_best"] = NUMWORD[n_best]
assert set(F["selected_model"].values()) == {PERSIST}, "text assumes persistence is the selected model at every horizon"
assert all(a > b for a, b in zip(ratios["AR + one fuel term (OLS)"], ratios["AR direct (CPI only, OLS)"])), "claim: fuel raises AR error at every horizon"
assert all(a > b for a, b in zip(ratios["Ridge (CPI + fuel)"], ratios["Ridge (CPI only)"])), "claim: fuel raises ridge error at every horizon"
assert all(r > 1 for r in fuel_ratios), "claim: fuel models have higher error than persistence"
assert D["divisions"][0]["short"] == "Transport" and D["divisions"][0]["yoy"] > D["divisions"][1]["yoy"] * 1.4, "claim: transport is far above other divisions"
assert min(r["real"] for r in D["states"]) > 0, "claim: income outgrew prices in every state"
assert S_["spearman_income2012_vs_inflation"]["rho"] > 0 and S_["spearman_income2012_vs_inflation"]["p"] < 0.05, "claim: richer states had higher inflation"
assert O["cpi_mom"]["actual_pct"] < O["cpi_mom"]["predicted_pct"] and O["cpi_mom"]["const_only_pct"] < O["cpi_mom"]["predicted_pct"], "claim: headline over-predicted by the fuel term"
assert abs(O["transport_mom"]["actual_pct"] - O["transport_mom"]["predicted_pct"]) < 0.5 * (O["transport_mom"]["approx_hi"] - O["transport_mom"]["approx_lo"]) / 2, "claim: transport prediction close to actual"
assert reg_t["administered"]["estimate"] < 0.25 * reg_t["floating"]["estimate"] and reg_c["administered"]["ci_low"] < 0 < reg_c["administered"]["ci_high"], "claim: pass-through about a fifth; headline CI includes zero"
assert F["shock_window_bias"]["3"]["Ridge (CPI + fuel)"] > 0 > F["shock_window_bias"]["3"][PERSIST], "claim: fuel model over-forecasts, persistence under-forecasts"

tpl = (ROOT / "site" / "template.html").read_text(encoding="utf-8")
used = set(re.findall(r"\[\[(\w+)\]\]", tpl))
missing = used - T.keys()
assert not missing, f"tokens missing a value: {sorted(missing)}"
unused = T.keys() - used
out = re.sub(r"\[\[(\w+)\]\]", lambda mo: T[mo.group(1)] if mo.group(1) == "byline" else html.escape(T[mo.group(1)], quote=False), tpl)
payload = json.dumps(D, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
assert out.count("/*__DATA__*/{}") == 1
out = out.replace("/*__DATA__*/{}", payload)
PAGE = ROOT / "docs" / "index.html"   # GitHub Pages serves the docs/ folder
PAGE.parent.mkdir(parents=True, exist_ok=True)
PAGE.write_text(out, encoding="utf-8")
print(f"built docs/index.html  {len(out)/1024:.0f} KB  tokens used {len(used)}  unused {sorted(unused)}")
