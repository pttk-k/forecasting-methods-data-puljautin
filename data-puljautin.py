"""
data-puljautin.py
=================
Data collection, cleaning, descriptive statistics and visualizations for the
project
"Forecasting Electricity Consumption in Finland".

Source : Fingrid Open Data, dataset 124 "Electricity consumption in Finland"
         https://data.fingrid.fi/en/datasets/124
Output : a clean hourly series (UTC index + Finnish local-time features),
         descriptive-statistics tables (CSV), and figures (PNG).

Requirements:
    pip install -r requirements.txt

Options:
    --start 2024-01-01 --end 2026-01-01   period in Finnish local time
                                          (end is exclusive)
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")  # write files, no GUI needed
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
DATASET_ID = 124
API_URL = f"https://data.fingrid.fi/api/datasets/{DATASET_ID}/data"
LOCAL_TZ = "Europe/Helsinki"

BASE_DIR = Path(__file__).resolve().parent
RAW_DIR = BASE_DIR / "data" / "raw"
CLEAN_DIR = BASE_DIR / "data" / "clean"
FIG_DIR = BASE_DIR / "figures"
TAB_DIR = BASE_DIR / "tables"

# Gaps up to this many hours are linearly interpolated; longer gaps are filled
# with the value from the same hour one week earlier (seasonal fill).
MAX_INTERP_GAP_H = 3
# Gaps longer than this are not filled at all: the script stops instead,
# because copying a week forward over a long gap produces fake data.
MAX_FILL_GAP_H = 72

REQUEST_INTERVAL_S = 2.2  # API allows one request every 2 seconds

WEEKDAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
          "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

# Plot styling: muted ink, recessive grid, a small fixed categorical palette.
INK = "#0b0b0b"
INK_2 = "#52514e"
GRID = "#e4e3df"
C1, C2, C3 = "#2a78d6", "#eb6834", "#1baf7a"  # blue, orange, aqua

plt.rcParams.update({
    "figure.dpi": 110,
    "savefig.dpi": 200,
    "savefig.bbox": "tight",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.edgecolor": INK_2,
    "axes.labelcolor": INK,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "axes.grid": True,
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.color": INK_2,
    "ytick.color": INK_2,
    "legend.frameon": False,
    "lines.linewidth": 1.2,
    "font.size": 10,
})
THOUSANDS = FuncFormatter(lambda x, _: f"{x:,.0f}".replace(",", " "))


# ---------------------------------------------------------------------------
# 1. Data collection
# ---------------------------------------------------------------------------
def fetch_from_api(start_utc: pd.Timestamp, end_utc: pd.Timestamp,
                   api_key: str) -> pd.DataFrame:
    """Download the dataset from the Fingrid open-data API one month at a time.

    A single long query was cut short by the API (only part of the period was
    returned), so the period is split into monthly chunks, each paginated.
    API limits: 1 request / 2 s and 10 000 requests / 24 h per key.
    """
    import requests

    headers = {"x-api-key": api_key}
    # Monthly chunk boundaries in Finnish local time, converted to UTC.
    month_starts = pd.date_range(start_utc.tz_convert(LOCAL_TZ).normalize(),
                                 end_utc.tz_convert(LOCAL_TZ), freq="MS")
    inner = [t.tz_convert("UTC") for t in month_starts
             if start_utc < t.tz_convert("UTC") < end_utc]
    bounds = [start_utc, *inner, end_utc]
    rows: list[dict] = []
    last_request = 0.0

    for chunk_start, chunk_end in zip(bounds[:-1], bounds[1:]):
        params = {
            "startTime": chunk_start.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "endTime": chunk_end.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "format": "json",
            "pageSize": 20000,
            "sortBy": "startTime",
            "sortOrder": "asc",
            "page": 1,
        }
        chunk_rows = 0
        while True:
            for attempt in range(6):
                # Respect the 1 request / 2 s limit (with a small margin).
                wait = REQUEST_INTERVAL_S - (time.monotonic() - last_request)
                if wait > 0:
                    time.sleep(wait)
                last_request = time.monotonic()
                r = requests.get(API_URL, headers=headers, params=params,
                                 timeout=60)
                if r.status_code == 429:  # rate limited -> back off and retry
                    backoff = 10 * (attempt + 1)
                    print(f"  rate limited, waiting {backoff}s ...")
                    time.sleep(backoff)
                    continue
                r.raise_for_status()
                break
            else:
                raise RuntimeError("Fingrid API kept rate-limiting; try again later.")

            payload = r.json()
            data = payload.get("data", [])
            rows.extend(data)
            chunk_rows += len(data)
            pag = payload.get("pagination") or {}
            if not pag.get("nextPage"):
                break
            params["page"] = pag["nextPage"]

        print(f"  {chunk_start.tz_convert(LOCAL_TZ):%Y-%m}: {chunk_rows} rows")

    if not rows:
        raise RuntimeError("API returned no data for the requested period.")
    df = pd.DataFrame(rows)[["startTime", "endTime", "value"]]
    return df.drop_duplicates(subset="startTime")


def check_coverage(raw: pd.DataFrame, start_utc: pd.Timestamp,
                   end_utc: pd.Timestamp, source: str):
    """Stop if the data does not cover the requested period."""
    first, last = raw["startTime"].min(), raw["startTime"].max()
    tol = pd.Timedelta(days=1)
    if first > start_utc + tol or last < end_utc - tol:
        sys.exit(f"Data from {source} covers only {first} -> {last} (UTC), but "
                 f"{start_utc} -> {end_utc} was requested. "
                 "Re-download with --refresh, or adjust --start/--end.")


def read_manual_csv(path: Path) -> pd.DataFrame:
    """Read a CSV downloaded from the Fingrid website.

    The export has a start-time column, usually an end-time column, and a value
    column whose name is the dataset title. The separator may be ',' or ';'.
    """
    df = pd.read_csv(path, sep=None, engine="python")
    cols = {c.lower().replace(" ", ""): c for c in df.columns}
    start_col = next((cols[k] for k in cols if "start" in k), df.columns[0])
    end_col = next((cols[k] for k in cols if "end" in k), None)
    value_col = df.columns[-1]
    out = pd.DataFrame({
        "startTime": df[start_col],
        "endTime": df[end_col] if end_col else pd.NA,
        "value": pd.to_numeric(
            df[value_col].astype(str).str.replace(",", ".").str.strip(),
            errors="coerce"),
    })
    return out


def collect(args) -> pd.DataFrame:
    start_utc = pd.Timestamp(args.start, tz=LOCAL_TZ).tz_convert("UTC")
    end_utc = pd.Timestamp(args.end, tz=LOCAL_TZ).tz_convert("UTC")
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    cache = RAW_DIR / f"fingrid_{DATASET_ID}_{args.start}_{args.end}.csv"

    if args.csv:
        print(f"[1] Reading manually downloaded CSV: {args.csv}")
        raw = read_manual_csv(Path(args.csv))
        raw.to_csv(cache, index=False)
    elif cache.exists() and not args.refresh:
        print(f"[1] Using cached raw data: {cache.relative_to(BASE_DIR)}")
        raw = pd.read_csv(cache)
    else:
        key = args.api_key or os.environ.get("FINGRID_API_KEY")
        if not key:
            sys.exit("No data source. Set FINGRID_API_KEY (or --api-key), "
                     "or pass --csv <file>. See the header of this script.")
        print(f"[1] Downloading dataset {DATASET_ID} from the Fingrid API ...")
        raw = fetch_from_api(start_utc, end_utc, key)
        raw.to_csv(cache, index=False)
        print(f"    saved raw data -> {cache.relative_to(BASE_DIR)}")

    raw["startTime"] = pd.to_datetime(raw["startTime"], utc=True)
    raw = raw[(raw["startTime"] >= start_utc) & (raw["startTime"] < end_utc)]
    check_coverage(raw, start_utc, end_utc,
                   args.csv or str(cache.relative_to(BASE_DIR)))
    print(f"    {len(raw)} raw rows, {raw['startTime'].min()} -> "
          f"{raw['startTime'].max()} (UTC)")
    return raw


# ---------------------------------------------------------------------------
# 2. Cleaning
# ---------------------------------------------------------------------------
def clean(raw: pd.DataFrame, start: str, end: str) -> tuple[pd.DataFrame, dict]:
    """Return an hourly, gap-free series plus a log of what was done."""
    log: dict = {"raw_rows": len(raw)}
    df = raw[["startTime", "value"]].copy()
    df["value"] = pd.to_numeric(df["value"], errors="coerce")

    # Non-numeric / missing values
    log["raw_missing_values"] = int(df["value"].isna().sum())
    df = df.dropna(subset=["value"])

    # Physically impossible values (consumption in Finland is always > 0)
    bad = df["value"] <= 0
    log["non_positive_values_removed"] = int(bad.sum())
    df = df[~bad]

    # Duplicate timestamps: keep the mean of duplicates
    log["duplicate_timestamps"] = int(df["startTime"].duplicated().sum())
    df = df.groupby("startTime", as_index=True)["value"].mean().sort_index()

    # Native resolution of the source (Fingrid moved many series from 1 h
    # to 15 min resolution; the analysis uses hourly data either way).
    step = df.index.to_series().diff().mode().iloc[0]
    log["native_resolution"] = str(step)
    per_hour = int(pd.Timedelta("1h") / step) if step < pd.Timedelta("1h") else 1

    # Aggregate to hourly: mean of MW values = average power = MWh/h.
    hourly = df.resample("1h").agg(["mean", "count"])
    # Require at least half of the sub-hourly intervals to trust an hour.
    partial = (hourly["count"] > 0) & (hourly["count"] < max(1, per_hour / 2))
    hourly.loc[partial, "mean"] = np.nan
    log["hours_dropped_incomplete"] = int(partial.sum())

    # Full regular hourly UTC grid for the requested period.
    full_idx = pd.date_range(
        pd.Timestamp(start, tz=LOCAL_TZ).tz_convert("UTC"),
        pd.Timestamp(end, tz=LOCAL_TZ).tz_convert("UTC"),
        freq="1h", inclusive="left")
    s = hourly["mean"].reindex(full_idx)
    s.index.name = "time_utc"
    log["expected_hours"] = len(full_idx)
    log["missing_hours_before_fill"] = int(s.isna().sum())

    # Fill gaps: short gaps -> linear interpolation, long gaps -> value from
    # the same hour one week earlier (falls back to one week later).
    is_na = s.isna()
    gap_id = (is_na != is_na.shift()).cumsum()
    gap_len = is_na.groupby(gap_id).transform("sum").where(is_na, 0)
    if gap_len.max() > MAX_FILL_GAP_H:
        worst = gap_len.idxmax()
        sys.exit(f"Gap of {int(gap_len.max())} hours in the data (around "
                 f"{worst} UTC) is longer than MAX_FILL_GAP_H = "
                 f"{MAX_FILL_GAP_H}; refusing to fill it with copied values.")
    short = is_na & (gap_len <= MAX_INTERP_GAP_H)
    long_ = is_na & (gap_len > MAX_INTERP_GAP_H)

    interp = s.interpolate(method="time", limit_area="inside")
    s_filled = s.copy()
    s_filled[short] = interp[short]
    seasonal = s_filled.shift(168).fillna(s_filled.shift(-168))
    s_filled[long_] = seasonal[long_]
    s_filled = s_filled.interpolate(limit_direction="both")  # edge leftovers
    log["hours_interpolated"] = int(short.sum())
    log["hours_seasonal_filled"] = int(long_.sum())

    # Outlier *flagging* (not removal): robust z-score of the deviation from
    # the same-hour value one week earlier. Real extreme demand (cold spells)
    # is genuine and should stay in the data; flags are for inspection only.
    dev = s_filled - s_filled.shift(168)
    med = dev.median()
    mad = (dev - med).abs().median() * 1.4826
    robust_z = (dev - med) / mad
    outlier = robust_z.abs() > 5

    out = pd.DataFrame({
        "consumption_mwh": s_filled.round(2),
        "imputed": is_na,
        "outlier_flag": outlier.fillna(False),
    })
    local = out.index.tz_convert(LOCAL_TZ)
    out["time_local"] = local
    out["date_local"] = local.date
    out["year"] = local.year
    out["month"] = local.month
    out["hour"] = local.hour
    out["weekday"] = local.dayofweek  # 0 = Monday
    out["is_weekend"] = out["weekday"] >= 5
    out["holiday"] = finnish_holidays(local)
    log["outliers_flagged"] = int(out["outlier_flag"].sum())
    return out, log


def finnish_holidays(local_idx: pd.DatetimeIndex) -> np.ndarray:
    """Mark Finnish public holidays (uses the `holidays` package if present)."""
    try:
        import holidays  # pip install holidays (optional)
    except ImportError:
        return np.zeros(len(local_idx), dtype=bool)
    fi = holidays.Finland(years=sorted(set(local_idx.year)))
    return np.array([d in fi for d in local_idx.date])


# ---------------------------------------------------------------------------
# 3. Descriptive statistics
# ---------------------------------------------------------------------------
def describe(df: pd.DataFrame, log: dict) -> dict:
    y = df["consumption_mwh"]
    TAB_DIR.mkdir(parents=True, exist_ok=True)

    def summary(g):
        return pd.Series({
            "n_hours": g.count(),
            "mean": g.mean(), "std": g.std(), "min": g.min(),
            "p05": g.quantile(.05), "p25": g.quantile(.25),
            "median": g.median(), "p75": g.quantile(.75),
            "p95": g.quantile(.95), "max": g.max(),
            "cv_%": 100 * g.std() / g.mean(),
            "skew": g.skew(), "kurtosis": g.kurt(),
        })

    overall = summary(y).to_frame("all").T
    by_year = df.groupby("year")["consumption_mwh"].apply(summary).unstack()
    by_year["total_TWh"] = df.groupby("year")["consumption_mwh"].sum() / 1e6
    by_month = df.groupby("month")["consumption_mwh"].apply(summary).unstack()
    by_month.index = [MONTHS[m - 1] for m in by_month.index]
    by_hour = df.groupby("hour")["consumption_mwh"].agg(["mean", "std", "min", "max"])
    by_weekday = df.groupby("weekday")["consumption_mwh"].agg(["mean", "std", "min", "max"])
    by_weekday.index = WEEKDAYS
    daily = y.groupby(df["date_local"]).sum() / 1e3  # GWh per day
    daily_stats = summary(daily).to_frame("daily_GWh").T

    tables = {
        "summary_overall": overall,
        "summary_by_year": by_year,
        "summary_by_month": by_month,
        "summary_by_hour": by_hour,
        "summary_by_weekday": by_weekday,
        "summary_daily_totals": daily_stats,
    }

    # Peak and minimum hours
    extremes = pd.concat([
        df.nlargest(10, "consumption_mwh").assign(kind="highest"),
        df.nsmallest(10, "consumption_mwh").assign(kind="lowest"),
    ])[["kind", "time_local", "consumption_mwh", "holiday"]]
    tables["extreme_hours"] = extremes

    # Cleaning log
    tables["cleaning_log"] = pd.Series(log, name="value").to_frame()

    for name, t in tables.items():
        t.round(3).to_csv(TAB_DIR / f"{name}.csv")
    return tables


# ---------------------------------------------------------------------------
# 4. Visualizations
# ---------------------------------------------------------------------------
def save(fig, name):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{name}.png")
    plt.close(fig)
    print(f"    figures/{name}.png")


def plot_all(df: pd.DataFrame):
    y = df["consumption_mwh"]
    y_local = y.copy()
    y_local.index = df["time_local"]

    # 4.1 Full series with weekly rolling mean
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(y.index, y, color=C1, lw=0.4, alpha=0.45, label="Hourly")
    ax.plot(y.index, y.rolling(168, center=True).mean(), color=C1, lw=2,
            label="7-day rolling mean")
    imp = df["imputed"]
    if imp.any():
        ax.scatter(y.index[imp], y[imp], s=8, color=C2, zorder=3,
                   label="Imputed hours")
    ax.set_title("Hourly electricity consumption in Finland")
    ax.set_ylabel("MWh/h")
    ax.yaxis.set_major_formatter(THOUSANDS)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    ax.legend(loc="upper center", ncol=3)
    save(fig, "01_timeseries_full")

    # 4.2 Daily total consumption
    daily = y_local.resample("D").sum() / 1e3
    fig, ax = plt.subplots(figsize=(12, 3.5))
    ax.plot(daily.index, daily, color=C1, lw=1)
    ax.set_title("Daily total electricity consumption")
    ax.set_ylabel("GWh per day")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    save(fig, "02_daily_totals")

    # 4.3 Two example weeks: winter vs summer (shows daily + weekly cycles)
    fig, ax = plt.subplots(figsize=(12, 4))
    for month, color, label in [(1, C1, "Winter week"), (7, C2, "Summer week")]:
        sub = y_local[(y_local.index.month == month)]
        if sub.empty:
            continue
        first_monday = sub.index[(sub.index.dayofweek == 0) & (sub.index.hour == 0)]
        if len(first_monday) < 2:
            continue
        start = first_monday[1]  # second full week of the month
        wk = sub[start:start + pd.Timedelta(hours=167)]
        ax.plot(np.arange(len(wk)), wk.values, color=color, lw=2,
                label=f"{label} ({start:%d %b %Y})")
    ax.set_xticks(np.arange(0, 168, 24) + 12, WEEKDAYS)
    ax.set_xticks(np.arange(0, 169, 24), minor=True)
    ax.grid(axis="x", which="major", visible=False)
    ax.grid(axis="x", which="minor")
    ax.set_title("One week of hourly consumption: winter vs summer")
    ax.set_ylabel("MWh/h")
    ax.yaxis.set_major_formatter(THOUSANDS)
    ax.legend()
    save(fig, "03_example_weeks")

    # 4.4 Average daily profile: weekdays vs weekend, by season
    season = df["month"].map({12: "Winter", 1: "Winter", 2: "Winter",
                              3: "Spring", 4: "Spring", 5: "Spring",
                              6: "Summer", 7: "Summer", 8: "Summer",
                              9: "Autumn", 10: "Autumn", 11: "Autumn"})
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.6), sharey=True)
    for ax, s_name in zip(axes, ["Winter", "Spring", "Summer", "Autumn"]):
        sub = df[season == s_name]
        for wkend, color, label in [(False, C1, "Mon–Fri"), (True, C2, "Sat–Sun")]:
            prof = sub[sub["is_weekend"] == wkend].groupby("hour")["consumption_mwh"].mean()
            ax.plot(prof.index, prof.values, color=color, lw=2, label=label)
        ax.set_title(s_name)
        ax.set_xticks([0, 6, 12, 18, 23])
        ax.set_xlabel("Hour (local time)")
    axes[0].set_ylabel("Mean MWh/h")
    axes[0].yaxis.set_major_formatter(THOUSANDS)
    axes[0].legend()
    fig.suptitle("Average daily consumption profile", fontweight="bold", y=1.03)
    save(fig, "04_daily_profile_by_season")

    # 4.5 Heatmap hour x weekday
    pivot = df.pivot_table(index="hour", columns="weekday",
                           values="consumption_mwh", aggfunc="mean")
    fig, ax = plt.subplots(figsize=(6, 6))
    im = ax.imshow(pivot.values, aspect="auto", cmap="Blues", origin="upper")
    ax.set_xticks(range(7), WEEKDAYS)
    ax.set_yticks(range(0, 24, 2))
    ax.set_ylabel("Hour (local time)")
    ax.grid(False)
    cb = fig.colorbar(im, ax=ax, shrink=0.8)
    cb.set_label("Mean MWh/h")
    ax.set_title("Mean consumption by hour and weekday")
    save(fig, "05_heatmap_hour_weekday")

    # 4.6 Heatmap hour x month (season-hour interaction)
    pivot = df.pivot_table(index="hour", columns="month",
                           values="consumption_mwh", aggfunc="mean")
    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(pivot.values, aspect="auto", cmap="Blues", origin="upper")
    ax.set_xticks(range(len(pivot.columns)), [MONTHS[m - 1] for m in pivot.columns])
    ax.set_yticks(range(0, 24, 2))
    ax.set_ylabel("Hour (local time)")
    ax.grid(False)
    cb = fig.colorbar(im, ax=ax, shrink=0.8)
    cb.set_label("Mean MWh/h")
    ax.set_title("Mean consumption by hour and month")
    save(fig, "06_heatmap_hour_month")

    # 4.7 Monthly boxplots
    fig, ax = plt.subplots(figsize=(10, 4))
    data = [df.loc[df["month"] == m, "consumption_mwh"] for m in range(1, 13)]
    ax.boxplot(data, tick_labels=MONTHS, showfliers=False, patch_artist=True,
               boxprops=dict(facecolor="#d6e6f8", edgecolor=C1),
               medianprops=dict(color=INK, lw=1.5),
               whiskerprops=dict(color=C1), capprops=dict(color=C1))
    ax.set_title("Distribution of hourly consumption by month")
    ax.set_ylabel("MWh/h")
    ax.yaxis.set_major_formatter(THOUSANDS)
    save(fig, "07_boxplot_month")

    # 4.8 Boxplots by hour and by weekday
    fig, axes = plt.subplots(1, 2, figsize=(14, 4), gridspec_kw={"width_ratios": [3, 1]})
    bp = dict(showfliers=False, patch_artist=True,
              boxprops=dict(facecolor="#d6e6f8", edgecolor=C1),
              medianprops=dict(color=INK, lw=1.5),
              whiskerprops=dict(color=C1), capprops=dict(color=C1))
    axes[0].boxplot([df.loc[df["hour"] == h, "consumption_mwh"] for h in range(24)],
                    tick_labels=range(24), **bp)
    axes[0].set_xlabel("Hour (local time)")
    axes[0].set_ylabel("MWh/h")
    axes[0].set_title("By hour of day")
    axes[1].boxplot([df.loc[df["weekday"] == d, "consumption_mwh"] for d in range(7)],
                    tick_labels=WEEKDAYS, **bp)
    axes[1].set_title("By weekday")
    for ax in axes:
        ax.yaxis.set_major_formatter(THOUSANDS)
    save(fig, "08_boxplot_hour_weekday")

    # 4.9 Distribution histogram
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(y, bins=60, color=C1, edgecolor="white", linewidth=0.5)
    ax.axvline(y.mean(), color=INK, lw=1.5, label=f"Mean {y.mean():,.0f}".replace(",", " "))
    ax.axvline(y.median(), color=INK_2, lw=1.5, ls="--",
               label=f"Median {y.median():,.0f}".replace(",", " "))
    ax.set_title("Distribution of hourly consumption")
    ax.set_xlabel("MWh/h")
    ax.set_ylabel("Number of hours")
    ax.xaxis.set_major_formatter(THOUSANDS)
    ax.legend()
    save(fig, "09_histogram")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--start", default="2024-01-01", help="local date, inclusive")
    p.add_argument("--end", default="2026-01-01", help="local date, exclusive")
    p.add_argument("--csv", help="manually downloaded Fingrid CSV")
    p.add_argument("--api-key", help="Fingrid API key (or env FINGRID_API_KEY)")
    p.add_argument("--refresh", action="store_true", help="ignore cached raw data")
    args = p.parse_args()

    raw = collect(args)

    print("[2] Cleaning ...")
    df, log = clean(raw, args.start, args.end)
    CLEAN_DIR.mkdir(parents=True, exist_ok=True)
    clean_path = CLEAN_DIR / "consumption_hourly_clean.csv"
    # Write Finnish local time as the first column. The UTC offset (+02:00 /
    # +03:00) keeps the repeated hour at the end of summer time unambiguous;
    # UTC time is kept as the last column for reference.
    out = df.reset_index()
    out = out[["time_local"] + [c for c in out.columns
                                if c not in ("time_local", "time_utc")]
              + ["time_utc"]]
    out.to_csv(clean_path, index=False)
    for k, v in log.items():
        print(f"    {k:32s} {v}")
    print(f"    saved -> {clean_path.relative_to(BASE_DIR)}")

    print("[3] Descriptive statistics ...")
    tables = describe(df, log)
    pd.set_option("display.width", 160, "display.max_columns", 20)
    for name in ["summary_overall", "summary_by_year", "summary_daily_totals"]:
        print(f"\n--- {name} ---")
        print(tables[name].round(2))
    print(f"\n    all tables -> {TAB_DIR.relative_to(BASE_DIR)}/")

    print("\n[4] Figures ...")
    plot_all(df)
    print("\nDone.")


if __name__ == "__main__":
    main()
