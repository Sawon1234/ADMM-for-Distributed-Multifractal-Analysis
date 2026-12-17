"""Real data: intraday EUR/USD (OANDA bars) and S&P 500 (HistData 1-min bars)
from the public repository github.com/FutureSharks/financial-data.

Each monthly file is one *shard* held by one node, which is the natural
storage layout of such archives.
"""
from __future__ import annotations

import glob
import os
import subprocess

import numpy as np
import pandas as pd

__all__ = ["fetch_financial_data", "load_oanda_shards", "load_histdata_shards",
           "returns_from_shards", "deseasonalize"]

REPO = "https://github.com/FutureSharks/financial-data"
SUB = {"EUR_USD": "pyfinancialdata/data/currencies/oanda/EUR_USD",
       "SPXUSD": "pyfinancialdata/data/stocks/histdata/SPXUSD"}


def fetch_financial_data(dest="data/financial-data", which=("EUR_USD", "SPXUSD")):
    """Sparse, blob-filtered clone of only the needed folders (~420 MB)."""
    if not os.path.isdir(os.path.join(dest, ".git")):
        subprocess.run(["git", "clone", "--depth", "1", "--filter=blob:none", "--no-checkout",
                        REPO, dest], check=True)
    subprocess.run(["git", "-C", dest, "checkout", "HEAD", "--"] + [SUB[w] for w in which], check=True)
    return dest


def load_oanda_shards(root):
    """List of (start_timestamp, DataFrame[time, close]) per month, sorted."""
    files = glob.glob(os.path.join(root, SUB["EUR_USD"], "*", "*.csv"))
    shards = []
    for f in files:
        df = pd.read_csv(f, usecols=["time", "close"], parse_dates=["time"])
        if len(df) == 0:
            continue
        shards.append(df.sort_values("time"))
    shards.sort(key=lambda d: d["time"].iloc[0])
    return shards


def load_histdata_shards(root, freq="M"):
    files = sorted(glob.glob(os.path.join(root, SUB["SPXUSD"], "*.csv")))
    frames = []
    for f in files:
        df = pd.read_csv(f, sep=";", header=None, names=["t", "o", "h", "l", "close", "v"])
        df["time"] = pd.to_datetime(df["t"], format="%Y%m%d %H%M%S")
        frames.append(df[["time", "close"]])
    df = pd.concat(frames).sort_values("time")
    key = df["time"].dt.to_period(freq)
    return [g for _, g in df.groupby(key) if len(g) > 0]


def returns_from_shards(shards):
    """Log returns of consecutive bars.  The first return of shard i uses the
    last price of shard i-1 (a one-sample halo).  Returns (r, lengths, tod)
    with tod the time of day in minutes of every return."""
    prices = [np.log(s["close"].to_numpy(float)) for s in shards]
    times = [s["time"] for s in shards]
    rs, lens, tods = [], [], []
    prev = None
    for p, t in zip(prices, times):
        full = p if prev is None else np.concatenate([[prev], p])
        r = np.diff(full)
        tt = t.to_numpy()[1:] if prev is None else t.to_numpy()
        tod = (pd.DatetimeIndex(tt).hour * 60 + pd.DatetimeIndex(tt).minute).to_numpy()
        rs.append(r); lens.append(r.size); tods.append(tod)
        prev = p[-1]
    return np.concatenate(rs), np.array(lens), np.concatenate(tods)


def deseasonalize(r, tod, lengths, bin_minutes=15):
    """Divide returns by the intraday mean absolute return profile.  The
    profile is a ratio of sums over nodes, i.e. one average consensus on a
    (1440/bin_minutes)-dimensional vector; here computed exactly."""
    b = (tod // bin_minutes).astype(int)
    nb = 1440 // bin_minutes
    num = np.bincount(b, weights=np.abs(r), minlength=nb)
    den = np.bincount(b, minlength=nb)
    prof = num / np.maximum(den, 1)
    prof = prof / np.mean(np.abs(r))
    prof[prof <= 0] = 1.0
    return r / prof[b], prof
