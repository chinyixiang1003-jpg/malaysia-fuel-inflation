# Fuel prices and inflation in Malaysia

An end-to-end data project on open data from [data.gov.my](https://data.gov.my): download, clean, analyse, model and publish.

**Question.** In 2026 the market price of RON97 petrol rose 57% in a year, but headline inflation stayed near 2%. Why, and does fuel help forecast inflation?

**Short answer.** The RON95 price for citizens stayed fixed (RM1.99), and my reading is that this kept most of the shock out of consumer prices. Transport prices still rose, and the model predicted that rise well. It over-predicted the headline index, and fuel prices did not improve any inflation forecast.

The finished page is live at [chinyixiang1003-jpg.github.io/malaysia-fuel-inflation](https://chinyixiang1003-jpg.github.io/malaysia-fuel-inflation/). It is one self-contained file, [`docs/index.html`](docs/index.html), with no server and no dependencies, so you can also download it and open it in a browser.

## Results

All numbers come from `outputs/results.json` and are written into the page by the build step. Data as of October 2026 (CPI) and 10 December 2026 (fuel).

| Question | Result |
|---|---|
| How much did fuel feed into prices? | A 1% rise in RON97 raised transport prices by 0.35% over three months while the pump price floated (95% interval 0.21 to 0.49), and by 0.07% once it was fixed (0.05 to 0.09). For the headline index: 0.059 and 0.013, and the second interval (−0.004 to 0.029) includes zero. |
| Was the 2026 move predicted? | Fitted on fixed-price months to February 2026, the model predicted +4.29% for transport (approximate range 2.87 to 5.71) against an actual +4.11%. For the headline index it predicted +2.22% (1.21 to 3.23) against +1.25%. With the fuel terms set to zero it predicts +1.28%, so the miss comes from the fuel coefficient. |
| Does fuel help forecast inflation? | No. In a walk-forward test, "next year's inflation equals this year's" was selected at all six horizons under a rule fixed in advance (another model had to cut the error by at least 10%). The three models given fuel prices had 17% to 114% higher error. |
| Who gained in real terms? | Median household income outgrew state price inflation in every state between 2012 and 2024, by 1.8% (Putrajaya) to 5.0% (Terengganu) a year. States with higher incomes in 2012 had higher inflation (Spearman 0.63, p = 0.009, n = 16). |
| Was the 2026 shock even? | No. Transport prices rose between 2.8% (Melaka) and 6.8% (Kuala Lumpur) from February to April 2026, against 4.6% nationally. The spread does not line up with state income (Spearman 0.25, p = 0.35) and I have no other explanation for it. |

## Run it

```powershell
pip install -r requirements.txt
python src/01_download.py        # raw data from the data.gov.my API into data/raw
python src/02_clean.py           # clean tables and cleaning_log.json into data/clean
python src/03_analysis_model.py  # results.json, backtest and forecast files into outputs
python src/04_build_site.py      # builds docs/index.html from the results
```

Each step reads the previous step's output. The modelling step takes about a minute and a half and the others take seconds. The results are seeded, so rerunning steps 2 to 4 on the same raw data gives identical files.

Step 1 pulls live data, so a later run will include newer months and the numbers will change. The page text is generated from `results.json`, and the build step also checks the qualitative claims (for example "no model beat persistence by more than 2%"). If new data stops supporting a sentence, the build fails instead of publishing a wrong claim. Edit the wording in `site/template.html` when that happens.

## Data

| Dataset | Publisher | Rows | Used for |
|---|---|---|---|
| [`cpi_headline`](https://data.gov.my/data-catalogue/cpi_headline) | DOSM | 7,868 | national CPI by division, monthly |
| [`cpi_core`](https://data.gov.my/data-catalogue/cpi_core) | DOSM | 1,484 | core CPI |
| [`cpi_state`](https://data.gov.my/data-catalogue/cpi_state) | DOSM | 45,248 | CPI by state and division, base 2010 = 100 |
| [`fuelprice`](https://data.gov.my/data-catalogue/fuelprice) | MOF | 981 | weekly RON95, RON97 and diesel prices |
| [`hh_income_state`](https://data.gov.my/data-catalogue/hh_income_state) | DOSM | 319 | household income by state, 22 survey years |

Downloaded 15 December 2026; `data/raw/manifest.json` lists the row counts and as-of dates of that run. Check the terms on each dataset page before reusing the data. The downloaded tables are not stored in this repository: step 1 recreates them, and `data/raw` then holds the files exactly as downloaded.

## Method

**Cleaning.** Ten issues, each logged with the action taken in `data/clean/cleaning_log.json` (the page shows the table). The ones that mattered most:

- RON95 was a floating price until February 2021, then fixed at RM2.05. At the end of September 2025 the `ron95` column jumps to 2.60 and a separate `ron95_budi95` price of 1.99 appears. I read these as a market price and a price for citizens, which is inferred from the column names. I model RON97 as the market proxy and plot the citizens' price separately.
- Null CPI values for divisions 08, 10, 11, 12 and 13 are structural (the series start in 2003 or 2010), so they are dropped, not imputed.
- State CPI is on a 2010 base in every state, so index levels cannot be compared across states. All cross-state comparisons use growth rates.
- One missing fuel month (September 2018) is filled forward, with a check that the price is identical on both sides.

**Pass-through.** Distributed-lag OLS of the monthly change in CPI on the current and three lagged monthly changes in RON97, with Newey-West errors. March to December 2020 is excluded (the COVID collapse); including it with a dummy gives a larger transport estimate (0.21 against 0.11 over the whole sample), and both are reported in `results.json`. The sample is split at April 2021, when the RON95 price stopped floating.

**Forecasting.** Expanding-window, direct forecasts of annual headline inflation at horizons one to six months. Six models: persistence, an autoregression, ridge (CPI only), the autoregression plus one fuel term, ridge with fuel and gradient-boosted trees with fuel. First forecast origin June 2021, at least 48 months of training. The selection rule was written before the results: keep persistence unless another model cuts the mean absolute error by at least 10%.

**States.** Compound annual growth in median household income against compound growth in the annual mean of state CPI, 2012 to 2024. The ranking was rechecked with mean income in place of the median and with start years of 2014 and 2016 (rank correlation with the main ranking 0.66, 0.58 and 0.42).

## Limits

- **Small samples.** About 110 monthly observations and one inflation cycle. Intervals are wide.
- **Association, not cause.** The floating and fixed periods differ in more than the pump price.
- **No CPI weights** in the data, so I cannot say how many points of headline inflation transport contributed.
- **Division names are mapped.** The extract has codes only. I used the standard 13-division names and checked one against the data: 07 is Transport, because its inflation jumps with the fuel shock while divisions 01 and 04 stay flat. `02_clean.py` asserts this.
- **Column meanings are inferred** for the BUDI95 and SKPS fuel columns. The data dictionary should be checked.
- Diesel and the RON95 market price have policy breaks (June 2024, September 2025) that are left out of the models.

## Layout

```
src/                 the four pipeline steps
data/raw/            manifest.json (rows, data-as-of dates); step 1 downloads the CSVs here
data/clean/          cleaning_log.json; step 2 writes the clean tables here
outputs/             results.json, backtest and forecast tables
site/template.html   the page's source: text, styles and charts (plain SVG and JavaScript)
site/profile.json    your name, email and links, optional
docs/index.html      the built page (GitHub Pages serves this folder)
```

## Make the page yours

Fill in `site/profile.json` (name, tagline, email and links; leave a field empty to omit it), then run `python src/04_build_site.py`. A line with your details appears under the introduction.

Links must be full `https://` addresses, and the LinkedIn link must be your public profile (`https://www.linkedin.com/in/your-name`); the build stops with a message otherwise. The email is a link in the page's HTML, so anyone, spam crawlers included, can read it.

To publish, serve the `docs` folder: on GitHub Pages that is Settings, Pages, deploy from branch `main`, folder `/docs`. Any other static host works too; copy `docs/index.html` to it.
