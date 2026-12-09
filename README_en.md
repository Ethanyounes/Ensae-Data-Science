**English** | [Français](README.md)

# Does trader positioning predict short squeezes?

Python for Data Science project, ENSAE (2nd year), 2026: Emmanuelle Chocron, Maxime Duvivier, Ethan Younes.

The full report, with the code, the charts and their discussion, is the notebook [`report_en.ipynb`](report_en.ipynb) (French version: [`rapport.ipynb`](rapport.ipynb)). The code itself (function and variable names) is in French.

## Question

On crypto exchanges, most trading is in **perpetual contracts**: futures with no expiry date that let traders bet on a rise or a fall with leverage. A **short squeeze** is a sharp price rise that forces short sellers to buy back their positions, which accelerates the rise further.

**Question**: on Binance USDT perpetuals, does trader positioning (funding, open interest, long/short ratios, taker ratio) predict a short squeeze within the next 24 hours?

- **H1, informed shorts**: a build-up of shorts predicts a fall, and positioning does not predict squeezes.
- **H2, fragile shorts**: shorts built up with leverage make the market vulnerable to forced buybacks.

## Answer in brief

- **H2 is supported, not H1.** The median return over the next 24 hours does not fall when shorts are numerous. On the other hand, before a squeeze, shorts build up during a price fall while paying funding, then are bought back during the rise.
- **Three signals**: negative funding (clearly lower than usual one to three days before the peak), a sharp rise in open interest, and top traders positioned short. Depending on the signal, the group of cryptos and the period, squeezes are 1.6 to 6.7 times more frequent when the signal is present. Negative funding and rising open interest together multiply the squeeze rate by almost four (95% confidence interval: [1.6, 8.7]).
- **Robustness**: the signals point the same way for large and small cryptos, in 2023-2024 as in 2025-2026, and the mechanism is found on Bybit too. The top trader ratio must, however, be measured relative to its recent level.
- **Limitations**: 86 episodes, but only 34 distinct market events, since a squeeze often affects several cryptos at once. The confidence intervals are therefore wide.

## Data

| Source | Content | Frequency | Access |
|---|---|---|---|
| **Binance**, public archives ([data.binance.vision](https://data.binance.vision)) | perpetual: candles, open interest, long/short ratios, taker ratio, funding, basis; spot: candles | 5 min, 1 h, 8 h | one zip file per day or per month, with its checksum |
| **Bybit**, public API v5 | candles, open interest, funding | 1 h, 8 h | paginated requests, no key |
| **alternative.me**, Fear & Greed API | market sentiment index, from 0 (extreme fear) to 100 (extreme greed) | daily | one request |

Binance provides the main data. Bybit serves as a check: are the findings specific to Binance's clients? Fear & Greed enriches the analysis: do squeezes depend on market sentiment?

**Universe: 10 cryptos** (`scripts/choisir_cryptos.py`). Among the 154 USDT perpetuals listed before December 2022, we keep the 10 with the largest average open interest in December 2022 that still exist under the same name in September 2026, with a spot pair of the same name: BTC, ETH, BNB, DOGE, LTC, XRP, SOL, DOT, LINK, ADA. Ranking before the study period avoids picking cryptos that went up afterwards. MATIC, 9th, is excluded: it was renamed POL in 2024.

**Period: 2023-01-01 to 2026-09-30**, hourly data. Before mid-December 2022, Binance's top trader ratios are missing. The panel starts 30 days earlier: these warm-up days feed the rolling windows (30-day volatility of the target) but are not part of the analysis.

**Storage.** The data are not in Git (`data/` is in `.gitignore`). The raw files and the panels are uploaded to SSPCloud's S3 storage, in a folder with public read access: `https://minio.lab.sspcloud.fr/ethany1/diffusion/ensae-squeeze/`, with the same folder structure as `data/`. The notebook reads each file locally if it exists, otherwise from S3 (`src.stockage.lire_donnees`), without credentials.

## Method

### Hourly panel and time convention

The sources are cleaned (names, types, UTC dates, impossible values, duplicates) then combined into a panel with one row per crypto and per hour t: 33,576 hours per crypto, warm-up included, and every hour of the period, even without data. Missing values are not filled in.

**Row t only contains what is known at t**, so that no variable sees the future:

| Source | Content of row t = 15:00 |
|---|---|
| candles (perpetual, spot, premium index) | the 14:00-15:00 candle (t = `open_time` + 1 h) |
| 5-min snapshots: open interest | the last snapshot from 14:05 to 15:00 |
| 5-min snapshots: long/short and taker ratios | the average of the snapshots from 14:05 to 15:00 |
| funding | the last payment made at 15:00 at the latest |
| Fear & Greed | the previous day's value (day D's value is only used from D+1 00:00) |

### Target (`src/cible.py`)

An hour t is **positive** if a short squeeze occurs within the next 24 hours, that is, if three conditions hold between t and the **peak** (the hour of the highest price over the next 24 hours):

- **C1, sharp rise**: `max High(t, t+24h] / Close_t − 1 ≥ max(3·σ_30d·√24, 5%)`, σ_30d being the standard deviation of hourly returns over the last 30 days;
- **C2, short buyback**: open interest falls by at least δ between t and the peak;
- **C3, aggressive buying**: between t and the peak, the volume of aggressive buys exceeds that of aggressive sells.

`Close_t` and the starting open interest are those of row t, the last ones known before the window. Step 3 starts from δ = 10%. From step 4 on, δ is 1.5 standard deviations of 24 h open interest changes over the last 30 days, which makes C2 equally strict for every crypto. δ = 1.2 σ serves as a robustness check. The variants tested are k = 2.5 or 4, a floor of 3 or 8%, δ = 5 or 15%, and a horizon of 12 or 48 h.

Two positive hours of the same crypto less than 24 h apart belong to the same **episode**, since their windows overlap.

### Descriptive analysis (`src/descriptif.py`)

1. **Data**: collection, cleaning, panel checks and comparison of the 10 cryptos.
2. **Positioning variables**: distributions, evolution, correlations and persistence (BTC, ETH, SOL).
3. **The target**: frequency, C1 → C2 → C3 funnel, simultaneity, profile of the episodes and sensitivity to the thresholds (BTC, ETH, SOL).
4. **Positioning and squeezes** (10 cryptos): event study around the peaks, squeeze rate by decile of each variable, 24 h return by decile (test of H1), crossing funding and open interest.
5. **Heterogeneity and robustness**: by crypto, by period, by Fear & Greed, and Binance vs Bybit.

The 24 h windows overlap and squeezes on several cryptos are often simultaneous: hours are not independent. Confidence intervals are therefore computed by bootstrap, drawing whole weeks.

## Reproduction

With [uv](https://docs.astral.sh/uv/) (Python 3.12):

```bash
uv sync
uv run python -m nbconvert --to notebook --execute --inplace report_en.ipynb
```

Without uv: `pip install -r requirements.txt`, then open `report_en.ipynb` in Jupyter (already installed on SSPCloud; elsewhere, `pip install jupyter`). The notebook reads the data from S3 and runs in about three minutes.

To redo everything from the sources (long, since there are nearly 16,000 Binance archives), set `RECONSTRUIRE = True` at the start of the notebook, or run the scripts:

```bash
uv run python -m scripts.choisir_cryptos       # optional, to recover the SYMBOLS list in src/config.py (20 min)
uv run python -m scripts.telecharger_binance   # Binance archives (can be resumed)
uv run python -m scripts.telecharger_bybit     # Bybit series
uv run python -m scripts.telecharger_fng       # Fear & Greed index
uv run python -m scripts.construire_panel      # hourly panels -> data/interim/
```

The data folder can be changed with the `DATA_DIR` environment variable. Uploading the data to S3 requires SSPCloud credentials in a `.env` file, never committed: `uv run --env-file .env python -m scripts.envoyer_s3`.

## Repository layout

```
report_en.ipynb          the report in English: narrative, results and charts
rapport.ipynb            the same report in French
src/
  config.py              paths, cryptos, period, addresses
  collecte_binance.py    Binance archives: download, checksum, parquet
  collecte_bybit.py      Bybit API: funding, open interest, candles
  collecte_fng.py        Fear & Greed index
  panel_binance.py       cleaning and hourly Binance panel
  panel_bybit.py         hourly Bybit panel, checks and merge with Binance
  panel_fng.py           Fear & Greed cleaning and attachment to the panel
  stockage.py            upload to S3 and public reading
  cible.py               conditions C1, C2, C3 and squeeze
  descriptif.py          statistics and charts of the report
  traduction.py          English labels for the tables and charts of report_en.ipynb
scripts/                 choice of cryptos, downloads, panel construction, upload to S3
data/                    not versioned
  raw/                   downloaded files, never modified
  interim/               hourly panels (Binance, Bybit, merged)
```
