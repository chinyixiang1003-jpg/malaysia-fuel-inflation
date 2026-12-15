"""Clean raw data.gov.my extracts into analysis-ready tables + an auditable cleaning log.

Every judgement call is written to data/clean/cleaning_log.json so the README can cite it.
"""
import json, pathlib
import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parent.parent
RAW, CLEAN = ROOT / "data" / "raw", ROOT / "data" / "clean"
CLEAN.mkdir(parents=True, exist_ok=True)
log = {"issues": []}


def note(table, issue, action, rows=None):
    log["issues"].append({"table": table, "issue": issue, "action": action, "rows_affected": rows})


DIVISIONS = {
    "overall": "Overall", "01": "Food & beverages", "02": "Alcohol & tobacco",
    "03": "Clothing & footwear", "04": "Housing, water, electricity & fuels",
    "05": "Furnishings & household maintenance", "06": "Health", "07": "Transport",
    "08": "Information & communication", "09": "Recreation, sport & culture",
    "10": "Education", "11": "Restaurants & accommodation",
    "12": "Insurance & financial services", "13": "Personal care & misc.",
}
STATE_SHORT = {"W.P. Kuala Lumpur": "Kuala Lumpur", "W.P. Labuan": "Labuan",
               "W.P. Putrajaya": "Putrajaya", "Pulau Pinang": "Penang"}
REGION = {
    "Perlis": "North", "Kedah": "North", "Penang": "North", "Perak": "North",
    "Selangor": "Central", "Kuala Lumpur": "Central", "Putrajaya": "Central",
    "Negeri Sembilan": "South", "Melaka": "South", "Johor": "South",
    "Kelantan": "East Coast", "Terengganu": "East Coast", "Pahang": "East Coast",
    "Sabah": "East Malaysia", "Sarawak": "East Malaysia", "Labuan": "East Malaysia",
}


def add_growth(df, keys):
    """MoM / YoY % change computed on a complete monthly grid per group (no silent gaps)."""
    out = []
    for k, g in df.groupby(keys, sort=False):
        g = g.sort_values("date").set_index("date")
        full = pd.date_range(g.index.min(), g.index.max(), freq="MS")
        if len(full) != len(g):
            raise ValueError(f"gap in monthly series {k}")
        g["mom_pct"] = g["index"].pct_change(1) * 100
        g["yoy_pct"] = g["index"].pct_change(12) * 100
        out.append(g.reset_index())
    return pd.concat(out, ignore_index=True)


# ---------------------------------------------------------------- CPI national
h = pd.read_csv(RAW / "cpi_headline.csv", dtype={"division": str}, parse_dates=["date"])
n_null = int(h["index"].isna().sum())
h = h.dropna(subset=["index"])
note("cpi_headline", "Null index values are structural: divisions 08, 10, 11 and 13 only start in 2003 and "
     "division 12 in 2010, so the gaps are not random missingness.", "dropped null rows, no imputation", n_null)
h["division_name"] = h["division"].map(DIVISIONS)
assert h["division_name"].notna().all()
h = add_growth(h, "division")
# Division codes carry no names in the extract. 07 = Transport is the only mapping checked against the data:
# its 2026 inflation jumps with the fuel shock while divisions 01 and 04 stay flat.
_y = h[h.division.isin(["01", "04", "07"])].pivot(index="date", columns="division", values="yoy_pct")
_d = _y.loc["2026-04-01"] - _y.loc["2026-02-01"]
assert _d["07"] > 3 and abs(_d["01"]) < 1 and abs(_d["04"]) < 1, "division 07 no longer behaves like transport"
note("cpi_headline", "Divisions are coded 01 to 13 (plus 'overall') with no names in the extract.",
     "mapped codes to the standard 13-division names; only 07 = Transport was checked against the data "
     "(its inflation jumps with the 2026 fuel shock while divisions 01 and 04 stay flat)")
h.to_csv(CLEAN / "cpi_national_monthly.csv", index=False)

c = pd.read_csv(RAW / "cpi_core.csv", dtype={"division": str}, parse_dates=["date"])
n_null = int(c["index"].isna().sum())
c = c.dropna(subset=["index"])
note("cpi_core", "Division 02 (alcohol & tobacco) is 100% null in the source (consistent with it being outside the core basket).",
     "dropped; core CPI covers 2018-01 onward only", n_null)
c["division_name"] = c["division"].map(DIVISIONS)
c = add_growth(c, "division")
c.to_csv(CLEAN / "cpi_core_monthly.csv", index=False)

# ---------------------------------------------------------------- CPI state
s = pd.read_csv(RAW / "cpi_state.csv", dtype={"division": str}, parse_dates=["date"])
s["state"] = s["state"].replace(STATE_SHORT)
s["region"] = s["state"].map(REGION)
assert s["region"].notna().all() and s["state"].nunique() == 16
s["division_name"] = s["division"].map(DIVISIONS)
note("cpi_state", "State names mixed 'W.P.' prefixes and the Malay spelling 'Pulau Pinang'.",
     "standardised to short English names; added 5-region grouping", int(s["state"].isin(STATE_SHORT.values()).sum()))
s = add_growth(s, ["state", "division"])
base = s[(s.division == "overall") & (s.date.dt.year == 2010)].groupby("state")["index"].mean()
note("cpi_state", f"State CPI base is 2010=100 (2010 mean across states: {base.mean():.1f}); "
     "levels are comparable over time within a state, NOT a cross-state price-level ranking.",
     "all cross-state comparison uses growth rates, never raw index levels")
s.to_csv(CLEAN / "cpi_state_monthly.csv", index=False)

# ---------------------------------------------------------------- Fuel
f = pd.read_csv(RAW / "fuelprice.csv", parse_dates=["date"])
levels = f[f.series_type == "level"].drop(columns="series_type").set_index("date").sort_index()
chg = f[f.series_type == "change_weekly"].set_index("date").sort_index()
note("fuelprice", "Price levels and weekly changes are stacked in the same columns, distinguished only by "
     "series_type (491 level rows + 490 change rows).",
     "kept level rows only; recomputed changes and verified against the published change rows", int(len(chg)))
d = levels["ron95"].diff().reindex(chg.index).fillna(0)
agree = float(np.isclose(d, chg["ron95"], atol=0.011).mean())
log["fuel_change_crosscheck_agreement"] = agree
assert agree == 1.0

levels = levels.rename(columns={"ron95": "ron95_market", "diesel": "diesel_market",
                                "diesel_eastmsia": "diesel_east_msia"})
# From 2025-09-30 the 'ron95' column becomes the unsubsidised market price; Malaysian citizens pay the
# targeted BUDI95 price instead. Using ron95_market as "the pump price" after that date would be wrong.
levels["ron95_consumer"] = levels["ron95_budi95"].fillna(levels["ron95_market"])
shift = levels.index[levels["ron95_budi95"].notna()].min()
_i = levels.index.get_loc(shift)
note("fuelprice", f"RON95 regime change on {shift.date()}: 'ron95' jumps from {levels['ron95_market'].iloc[_i-1]:.2f} to "
     f"{levels['ron95_market'].iloc[_i]:.2f} and a separate ron95_budi95 price of {levels['ron95_budi95'].iloc[_i]:.2f} appears. "
     "I read these as a market price and a price for citizens (inferred from the column names). "
     "Using 'ron95' alone as the pump price would overstate what citizens pay.",
     "built ron95_consumer (BUDI95 where available, else ron95) and kept ron95_market separately",
     int(levels["ron95_budi95"].notna().sum()))
gaps = levels.index.to_series().diff().dt.days
note("fuelprice", f"Irregular sampling: {int((gaps > 8).sum())} gaps longer than 8 days (mostly 2018-19, when prices appear to have been set monthly).",
     "aggregated to monthly means before joining with monthly CPI", int((gaps > 8).sum()))
levels = levels.reset_index()
levels["ron95_wow"] = levels["ron95_market"].diff()
levels["diesel_wow"] = levels["diesel_market"].diff()
levels.to_csv(CLEAN / "fuel_weekly.csv", index=False)

fm = (levels.set_index("date")[["ron95_market", "ron95_consumer", "ron97", "diesel_market"]]
      .resample("MS").mean())
fm["n_obs"] = levels.set_index("date")["ron95_market"].resample("MS").count()
missing = fm.index[fm.n_obs == 0]
fm = fm.drop(columns="n_obs").assign(n_obs=fm.n_obs)  # keep column order stable
fm.loc[fm.n_obs == 0, ["ron95_market", "ron95_consumer", "ron97", "diesel_market"]] = np.nan
fm[["ron95_market", "ron95_consumer", "ron97", "diesel_market"]] = fm[["ron95_market", "ron95_consumer", "ron97", "diesel_market"]].ffill(limit=1)
for m_ in missing:
    before, after = fm.loc[m_ - pd.offsets.MonthBegin(1), "ron95_market"], fm.loc[m_ + pd.offsets.MonthBegin(1), "ron95_market"]
    assert before == after, "forward-fill only justified when price is flat on both sides"
note("fuelprice", f"No observations in {', '.join(m_.strftime('%Y-%m') for m_ in missing)}; the RON95 price was identical in the months either side.",
     "forward-filled one month (limit=1) after asserting the price was identical before and after", len(missing))
fm.reset_index().to_csv(CLEAN / "fuel_monthly.csv", index=False)

# ---------------------------------------------------------------- Household income
hi = pd.read_csv(RAW / "hh_income_state.csv", parse_dates=["date"])
hi["year"] = hi["date"].dt.year
hi["state"] = hi["state"].replace(STATE_SHORT)
hi["region"] = hi["state"].map(REGION)
note("hh_income_state", "Survey years are irregular (22 waves over 1970-2024, gaps of 1-3 years); "
     "11 median values are missing in the source, all for 1970.",
     "kept as-is; growth reported as annualised CAGR over explicit year spans, never as YoY",
     int(hi["income_median"].isna().sum()))
hi = hi.drop(columns="date").sort_values(["state", "year"])
hi.to_csv(CLEAN / "income_state.csv", index=False)

# ---------------------------------------------------------------- Master monthly (national)
ov = h[h.division == "overall"].set_index("date")
mst = pd.DataFrame({"cpi": ov["index"], "cpi_mom": ov["mom_pct"], "cpi_yoy": ov["yoy_pct"]})
mst["core_yoy"] = c[c.division == "overall"].set_index("date")["yoy_pct"]
for code, nm in [("07", "transport"), ("01", "food"), ("04", "housing")]:
    mst[f"{nm}_yoy"] = h[h.division == code].set_index("date")["yoy_pct"]
    mst[f"{nm}_mom"] = h[h.division == code].set_index("date")["mom_pct"]
mst = mst.join(fm.drop(columns="n_obs"), how="left")
for col in ["ron95_market", "ron95_consumer", "ron97", "diesel_market"]:
    mst[f"{col}_mom"] = mst[col].pct_change(1) * 100
    mst[f"{col}_yoy"] = mst[col].pct_change(12) * 100
mst = mst.loc["2017-03-01":].reset_index().rename(columns={"index": "date"})
mst.to_csv(CLEAN / "master_monthly.csv", index=False)

log["outputs"] = {p.name: int(len(pd.read_csv(p))) for p in sorted(CLEAN.glob("*.csv"))}
log["master_span"] = [str(mst.date.min().date()), str(mst.date.max().date())]
(CLEAN / "cleaning_log.json").write_text(json.dumps(log, indent=2, ensure_ascii=False), encoding="utf-8")
print(json.dumps(log, indent=2, ensure_ascii=False))
