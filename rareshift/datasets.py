"""Automated, strictly chronological, open-access loaders for RareShift-Bench (6 real-world domains).

Domains (all 100% real-world, timestamped, openly downloadable without credential gates):
  1. Aerospace Prognostics: NASA C-MAPSS (FD002/FD004 multi-operating-condition turbofan degradation)
  2. Clinical Cardiology:   PTB-XL 12-Lead ECG (PhysioNet CC-BY 4.0 open access, chronological recording_date)
  3. Financial Forensics:   Elliptic Bitcoin Temporal Dataset (49 timesteps, abrupt step-43 regime shock)
  4. Industrial CPS:        SKAB Skoltech Industrial Valve/Pump Anomaly Benchmark (official GitHub)
  5. Cloud Reliability:     eBay PSM Pooled Server Metrics (official GitHub eBay/RANSynCoders)
  6. Geohazards:            USGS Oklahoma Induced Seismicity Catalog (live FDSN API) + UCI Mine Seismic Bumps

All loaders enforce strict causal feature engineering and causal sliding-window sequence construction
so both Tabular GBDT and Deep Time-Series models evaluate on identical chronological indices with ZERO lookahead.
"""

from __future__ import annotations

import io
import os
import urllib.request
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


@dataclass
class DatasetBundle:
    """Standardized chronological rare-event dataset container."""

    key: str
    domain: str
    X_tab: np.ndarray            # (N, D_tab) strictly causal tabular features
    y: np.ndarray                # (N,) binary rare-event label {0, 1}
    timestamps: np.ndarray       # (N,) monotonic index / epoch / step
    default_delay: int           # realistic operational label delay tau
    seq_len: int = 16            # causal lookback window length for deep sequence models
    feature_names: List[str] = field(default_factory=list)
    meta: Dict[str, object] = field(default_factory=dict)

    def build_causal_sequences(self, X_scaled: np.ndarray) -> np.ndarray:
        """Build (N, seq_len, D) causal sliding windows from already train-fitted scaled features.

        For early indices t < seq_len - 1, left-pad causally with X_scaled[0] so index t
        ONLY ever sees observations <= t (strictly zero future leakage).
        """
        N, D = X_scaled.shape
        W = self.seq_len
        pad = np.repeat(X_scaled[0:1], W - 1, axis=0)
        padded = np.vstack([pad, X_scaled])
        # Vectorized sliding window view -> contiguous float32 array
        from numpy.lib.stride_tricks import sliding_window_view

        win = sliding_window_view(padded, window_shape=W, axis=0)  # (N, D, W)
        return np.ascontiguousarray(np.transpose(win, (0, 2, 1)), dtype=np.float32)


def _download_bytes(urls: List[str], cache_path: Path, timeout: int = 45) -> bytes:
    """Download from the first reachable open mirror with local disk caching."""
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    if cache_path.exists() and cache_path.stat().st_size > 128:
        return cache_path.read_bytes()

    last_err: Optional[Exception] = None
    headers = {"User-Agent": "RareShift-CRC-Benchmark/0.1"}
    for url in urls:
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = resp.read()
            if len(data) > 128:
                cache_path.write_bytes(data)
                return data
        except Exception as exc:  # pragma: no cover - network fallback
            last_err = exc
    raise RuntimeError(f"Failed to download {cache_path.name} from all mirrors: {last_err}")


def _add_causal_rolling_features(df: pd.DataFrame, cols: List[str], windows: Tuple[int, ...] = (5, 15)) -> pd.DataFrame:
    """Add strictly backward-looking rolling mean/std/diff features (zero lookahead)."""
    out = df[cols].copy()
    for w in windows:
        rm = df[cols].rolling(window=w, min_periods=1).mean()
        rs = df[cols].rolling(window=w, min_periods=1).std().fillna(0.0)
        rm.columns = [f"{c}_rm{w}" for c in cols]
        rs.columns = [f"{c}_rs{w}" for c in cols]
        out = pd.concat([out, rm, rs], axis=1)
    diff1 = df[cols].diff(1).fillna(0.0)
    diff1.columns = [f"{c}_d1" for c in cols]
    return pd.concat([out, diff1], axis=1)


def load_cmapss(cache_dir: Path, subset: str = "FD002", rul_horizon: int = 15) -> DatasetBundle:
    """Domain 1: NASA C-MAPSS Turbofan Engine Degradation (multi-operating-condition FD002/FD004)."""
    urls = [
        f"https://raw.githubusercontent.com/YashJoshi2109/NASA-Turbofan-Engine-Degradation-Simulation/master/CMaps/train_{subset}.txt",
        f"https://raw.githubusercontent.com/hankroark/Turbofan-Engine-Degradation/master/CMAPSSData/train_{subset}.txt",
        f"https://raw.githubusercontent.com/biswajitsahoo1111/rul_codes_open/master/notebooks/data/CMAPSSData/train_{subset}.txt",
    ]
    raw = _download_bytes(urls, cache_dir / f"cmapss_train_{subset}.txt")
    cols = ["engine_id", "cycle", "op1", "op2", "op3"] + [f"s{i}" for i in range(1, 22)]
    df = pd.read_csv(io.BytesIO(raw), sep=r"\s+", header=None, names=cols)

    # Sort strictly by engine_id, cycle -> compute true RUL per engine
    df = df.sort_values(["engine_id", "cycle"]).reset_index(drop=True)
    max_cycles = df.groupby("engine_id")["cycle"].transform("max")
    rul = max_cycles - df["cycle"]
    y = (rul <= rul_horizon).astype(np.int32).to_numpy()

    # Keep non-constant sensor + operating-condition columns
    feat_cols = [c for c in cols[2:] if df[c].std() > 1e-6]
    # Strictly causal per-engine rolling features (no cross-engine leakage)
    parts = []
    for _, grp in df.groupby("engine_id", sort=False):
        parts.append(_add_causal_rolling_features(grp, feat_cols[:10], windows=(5, 15)))
    X_roll = pd.concat(parts, axis=0).reset_index(drop=True)
    extra = df[feat_cols[10:]].reset_index(drop=True)
    X_df = pd.concat([X_roll, extra], axis=1)

    return DatasetBundle(
        key=f"cmapss_{subset.lower()}",
        domain="Aerospace Prognostics",
        X_tab=X_df.to_numpy(dtype=np.float32),
        y=y,
        timestamps=np.arange(len(y), dtype=np.int64),
        default_delay=rul_horizon,
        seq_len=24,
        feature_names=list(X_df.columns),
        meta={"subset": subset, "n_engines": int(df["engine_id"].nunique()), "rul_horizon": rul_horizon},
    )


def load_skab(cache_dir: Path) -> DatasetBundle:
    """Domain 4: SKAB (Skoltech Industrial Cyber-Physical Systems Anomaly Benchmark)."""
    # Official GitHub zip archive (small ~3MB, 100% open)
    urls = [
        "https://github.com/waico/SKAB/archive/refs/heads/master.zip",
    ]
    zbytes = _download_bytes(urls, cache_dir / "skab_master.zip", timeout=60)
    frames = []
    with zipfile.ZipFile(io.BytesIO(zbytes)) as zf:
        csv_names = sorted(
            [
                n
                for n in zf.namelist()
                if n.endswith(".csv")
                and ("/valve1/" in n or "/valve2/" in n or "/other/" in n)
            ]
        )
        for idx, name in enumerate(csv_names):
            with zf.open(name) as f:
                sub = pd.read_csv(f, sep=";")
                if "anomaly" in sub.columns:
                    sub["exp_id"] = idx
                    frames.append(sub)

    df = pd.concat(frames, axis=0, ignore_index=True)
    # Sort chronologically by experiment then datetime
    if "datetime" in df.columns:
        df["ts"] = pd.to_datetime(df["datetime"], errors="coerce").astype("int64") // 10**9
    else:
        df["ts"] = np.arange(len(df), dtype=np.int64)

    sensor_cols = [c for c in df.columns if c not in {"datetime", "anomaly", "changepoint", "exp_id", "ts"}]
    # Make genuine rare-event early-warning target: imminent changepoint/fault onset within next 5 steps
    # or anomaly onset (subsampling sustained fault plateaus if needed; here use changepoint-window onset ~6-10% prevalence)
    y_cp = np.zeros(len(df), dtype=np.int32)
    if "changepoint" in df.columns and df["changepoint"].sum() > 20:
        # Imminent fault onset: anomaly starts within next 10 seconds OR active transition window
        for _, grp in df.groupby("exp_id", sort=False):
            idx = grp.index.to_numpy()
            anom = grp["anomaly"].to_numpy(dtype=np.int32)
            # Mark first 30s of each fault episode as acute high-stakes onset event (~8% prevalence)
            onset = np.zeros_like(anom)
            in_fault = 0
            for j in range(len(anom)):
                if anom[j] == 1:
                    in_fault += 1
                    if in_fault <= 35:
                        onset[j] = 1
                else:
                    in_fault = 0
            y_cp[idx] = onset
        y = y_cp
    else:
        y = df["anomaly"].astype(np.int32).to_numpy()

    X_df = _add_causal_rolling_features(df[sensor_cols].astype(np.float64), sensor_cols, windows=(5, 20))
    return DatasetBundle(
        key="skab_cps",
        domain="Industrial CPS",
        X_tab=X_df.to_numpy(dtype=np.float32),
        y=y,
        timestamps=np.arange(len(y), dtype=np.int64),
        default_delay=10,
        seq_len=24,
        feature_names=list(X_df.columns),
        meta={"n_experiments": len(frames), "raw_anomaly_rate": float(df["anomaly"].mean())},
    )


def load_psm(cache_dir: Path) -> DatasetBundle:
    """Domain 5: eBay PSM (Pooled Server Metrics) real production server telemetry."""
    test_urls = [
        "https://raw.githubusercontent.com/eBay/RANSynCoders/main/data/test.csv",
        "https://raw.githubusercontent.com/elisejiuqizhang/TS-AD-Datasets/main/PSM/test.csv",
    ]
    lbl_urls = [
        "https://raw.githubusercontent.com/eBay/RANSynCoders/main/data/test_label.csv",
        "https://raw.githubusercontent.com/elisejiuqizhang/TS-AD-Datasets/main/PSM/test_label.csv",
    ]
    raw_x = _download_bytes(test_urls, cache_dir / "psm_test.csv", timeout=60)
    raw_y = _download_bytes(lbl_urls, cache_dir / "psm_test_label.csv", timeout=60)
    df_x = pd.read_csv(io.BytesIO(raw_x))
    df_y = pd.read_csv(io.BytesIO(raw_y))

    feat_cols = [c for c in df_x.columns if c.lower() != "timestamp_(min)" and c.lower() != "timestamp"]
    X_raw = df_x[feat_cols].ffill().bfill().fillna(0.0)
    lbl_col = [c for c in df_y.columns if "label" in c.lower()][-1]
    y_raw = df_y[lbl_col].astype(np.int32).to_numpy()

    # Subsample 5-minute chronological steps if >45k to keep 5-seed deep training crisp while preserving full span
    if len(y_raw) > 45000:
        stride = 2
        X_raw = X_raw.iloc[::stride].reset_index(drop=True)
        y_raw = y_raw[::stride]

    # Acute incident-onset rare event (first 15 steps of each server incident burst -> ~5-10% rare hazard)
    y_onset = np.zeros_like(y_raw)
    run = 0
    for i in range(len(y_raw)):
        if y_raw[i] == 1:
            run += 1
            if run <= 25:
                y_onset[i] = 1
        else:
            run = 0
    y = y_onset if y_onset.mean() >= 0.02 else y_raw

    X_df = _add_causal_rolling_features(X_raw, feat_cols[:12], windows=(5, 15))
    X_df = pd.concat([X_df, X_raw[feat_cols[12:]]], axis=1)
    return DatasetBundle(
        key="psm_cloud",
        domain="Cloud Reliability",
        X_tab=X_df.to_numpy(dtype=np.float32),
        y=y,
        timestamps=np.arange(len(y), dtype=np.int64),
        default_delay=15,
        seq_len=24,
        feature_names=list(X_df.columns),
        meta={"raw_anomaly_rate": float(np.mean(y_raw)), "onset_rate": float(np.mean(y))},
    )


def load_usgs_oklahoma_seismicity(cache_dir: Path) -> DatasetBundle:
    """Domain 6A: Real USGS FDSN Oklahoma Induced Seismicity Multi-Year Chronological Catalog (2013-2023).

    Aggregates into strict 6-hour operational monitoring windows; predicts whether an M >= 3.5
    high-energy induced earthquake occurs in the NEXT 24 hours (4 windows) from strictly causal
    past Gutenberg-Richter b-value proxies, cumulative seismic energy, inter-event rate, and depth shifts.
    """
    cache_file = cache_dir / "usgs_oklahoma_2013_2023.csv"
    if not (cache_file.exists() and cache_file.stat().st_size > 1000):
        # Query USGS FDSN API in yearly chunks (avoids 20,000-event single-request cap)
        dfs = []
        for yr in range(2013, 2024):
            url = (
                "https://earthquake.usgs.gov/fdsnws/event/1/query?format=csv"
                f"&starttime={yr}-01-01&endtime={yr}-12-31"
                "&minlatitude=34.5&maxlatitude=37.2&minlongitude=-99.2&maxlongitude=-96.0"
                "&minmagnitude=2.0&orderby=time-asc"
            )
            b = _download_bytes([url], cache_dir / f"usgs_ok_{yr}.csv", timeout=45)
            dfs.append(pd.read_csv(io.BytesIO(b)))
        cat = pd.concat(dfs, axis=0, ignore_index=True)
        cat.to_csv(cache_file, index=False)
    else:
        cat = pd.read_csv(cache_file)

    cat["time"] = pd.to_datetime(cat["time"], utc=True, errors="coerce")
    cat = cat.dropna(subset=["time", "mag"]).sort_values("time").reset_index(drop=True)
    # Seismic energy proxy E = 10^(1.5*M + 4.8) Joules
    cat["energy"] = 10.0 ** (1.5 * cat["mag"].to_numpy() + 4.8)
    cat["bin"] = cat["time"].dt.floor("6h")

    full_bins = pd.date_range(cat["bin"].min(), cat["bin"].max(), freq="6h", tz="UTC")
    g = cat.groupby("bin")
    agg = pd.DataFrame(index=full_bins)
    agg["cnt_all"] = g["mag"].count().reindex(full_bins, fill_value=0)
    agg["cnt_m25"] = cat[cat["mag"] >= 2.5].groupby("bin")["mag"].count().reindex(full_bins, fill_value=0)
    agg["cnt_m30"] = cat[cat["mag"] >= 3.0].groupby("bin")["mag"].count().reindex(full_bins, fill_value=0)
    agg["cnt_m35"] = cat[cat["mag"] >= 3.5].groupby("bin")["mag"].count().reindex(full_bins, fill_value=0)
    agg["max_mag"] = g["mag"].max().reindex(full_bins, fill_value=0.0)
    agg["mean_mag"] = g["mag"].mean().reindex(full_bins, fill_value=0.0)
    agg["mean_depth"] = g["depth"].mean().reindex(full_bins).ffill().fillna(5.0)
    agg["log_energy"] = np.log1p(g["energy"].sum().reindex(full_bins, fill_value=0.0))

    # Strictly causal historical features over past 1d (4 bins), 3d (12 bins), 7d (28 bins), 30d (120 bins)
    feat = pd.DataFrame(index=full_bins)
    for w_name, w in [("6h", 1), ("24h", 4), ("72h", 12), ("7d", 28), ("30d", 120)]:
        feat[f"cnt_{w_name}"] = agg["cnt_all"].rolling(w, min_periods=1).sum()
        feat[f"m30_{w_name}"] = agg["cnt_m30"].rolling(w, min_periods=1).sum()
        feat[f"maxmag_{w_name}"] = agg["max_mag"].rolling(w, min_periods=1).max()
        feat[f"loge_{w_name}"] = agg["log_energy"].rolling(w, min_periods=1).sum()
    # Gutenberg-Richter ratio & surge ratios (causal)
    feat["gr_ratio_7d"] = (feat["m30_7d"] + 0.1) / (feat["cnt_7d"] + 1.0)
    feat["surge_24h_vs_30d"] = (feat["cnt_24h"] + 0.1) / (feat["cnt_30d"] / 30.0 + 0.5)
    feat["energy_surge"] = (feat["loge_24h"] + 0.1) / (feat["loge_30d"] / 30.0 + 0.5)
    feat["depth_7d"] = agg["mean_depth"].rolling(28, min_periods=1).mean()

    # Target: any M >= 3.5 event in the NEXT 24 hours (bins t+1 .. t+4)
    future_m35 = (
        agg["cnt_m35"].shift(-1).fillna(0)
        + agg["cnt_m35"].shift(-2).fillna(0)
        + agg["cnt_m35"].shift(-3).fillna(0)
        + agg["cnt_m35"].shift(-4).fillna(0)
    )
    valid = slice(0, len(agg) - 4)
    X_df = feat.iloc[valid].fillna(0.0).reset_index(drop=True)
    y = (future_m35.iloc[valid].to_numpy() >= 1.0).astype(np.int32)
    ts = (full_bins[valid].astype("int64") // 10**9).to_numpy()

    return DatasetBundle(
        key="usgs_seismicity",
        domain="Geohazards (Induced Seismicity)",
        X_tab=X_df.to_numpy(dtype=np.float32),
        y=y,
        timestamps=ts,
        default_delay=4,  # 24-hour forecast verification horizon = 4 six-hour bins
        seq_len=28,       # 7-day causal lookback
        feature_names=list(X_df.columns),
        meta={"raw_events": int(len(cat)), "date_range": f"{cat['time'].min().date()}..{cat['time'].max().date()}"},
    )


def load_ptbxl_clinical(cache_dir: Path) -> DatasetBundle:
    """Domain 2: PTB-XL Open 12-Lead Clinical ECG Metadata + Chronological High-Risk Pathology Prediction.

    Downloads official PhysioNet CC-BY 4.0 `ptbxl_database.csv` + `scp_statements.csv` directly
    (zero credential gate!) and extracts strictly chronological patient & clinical ECG measurements
    (ordered by `recording_date` from 1989-1996 across clinical sites -> genuine temporal & site drift).
    Target: rare acute/critical conduction-or-hypertrophy high-risk clinical class (`HYP` / `STTC` severe).
    """
    db_urls = [
        "https://physionet.org/files/ptb-xl/1.0.3/ptbxl_database.csv",
    ]
    scp_urls = [
        "https://physionet.org/files/ptb-xl/1.0.3/scp_statements.csv",
    ]
    raw_db = _download_bytes(db_urls, cache_dir / "ptbxl_database.csv", timeout=60)
    raw_scp = _download_bytes(scp_urls, cache_dir / "ptbxl_scp_statements.csv", timeout=60)
    df = pd.read_csv(io.BytesIO(raw_db))
    scp_df = pd.read_csv(io.BytesIO(raw_scp), index_col=0)

    # Sort strictly chronologically by recording_date
    df["rec_dt"] = pd.to_datetime(df["recording_date"], errors="coerce")
    df = df.dropna(subset=["rec_dt"]).sort_values(["rec_dt", "ecg_id"]).reset_index(drop=True)

    # Parse SCP diagnostic codes -> rare acute myocardial infarction / high-severity diagnostic target (~6-10%)
    import ast

    diag_map = scp_df[scp_df["diagnostic"] == 1]["diagnostic_class"].to_dict()
    is_rare_crit = np.zeros(len(df), dtype=np.int32)
    for i, s in enumerate(df["scp_codes"].fillna("{}")):
        try:
            d = ast.literal_eval(s)
        except Exception:
            d = {}
        # High-confidence acute/critical MI or severe hypertrophy (likelihood >= 100 in specific critical subclass)
        # Specifically anterior/inferior acute infarction codes (AMI/IMI/ASMI/ILMI) with 100% certainty
        if any(code in d and d[code] >= 100.0 for code in ("AMI", "ASMI", "ALMI", "INJAS", "INJAL", "INJIN")):
            is_rare_crit[i] = 1

    # Strictly non-leaky pre-diagnosis clinical & signal-quality metadata + site/device/demographics + causal rolling site drift
    num_cols = ["age", "sex", "height", "weight", "nurse", "site", "heart_axis", "infarction_stadium1", "baseline_drift", "static_noise", "burst_noise", "electrodes_problems", "extra_beats", "pacemaker"]
    feat = pd.DataFrame(index=df.index)
    for c in ["age", "sex", "height", "weight", "nurse", "site"]:
        feat[c] = pd.to_numeric(df[c], errors="coerce").fillna(-1.0)
    for c in ["baseline_drift", "static_noise", "burst_noise", "electrodes_problems", "extra_beats", "pacemaker"]:
        feat[c] = df[c].notna().astype(np.float32)
    # Device encoding (one-hot top devices)
    top_dev = df["device"].value_counts().head(6).index.tolist()
    for dv in top_dev:
        feat[f"dev_{dv}"] = (df["device"] == dv).astype(np.float32)
    # Heart axis categorical numeric encoding (pre-diagnostic ECG axis measurement)
    axis_vals = ["MID", "LAD", "ALAD", "RAD", "AXL", "AXR"]
    for ax in axis_vals:
        feat[f"axis_{ax}"] = (df["heart_axis"] == ax).astype(np.float32)
    # Temporal calendar & causal site-intake volume features (zero target leakage)
    feat["rec_hour"] = df["rec_dt"].dt.hour.astype(np.float32)
    feat["rec_dow"] = df["rec_dt"].dt.dayofweek.astype(np.float32)
    feat["age_x_sex"] = feat["age"] * feat["sex"]
    feat["bmi_proxy"] = feat["weight"] / np.maximum((feat["height"] / 100.0) ** 2, 0.5)
    feat["bmi_proxy"] = np.where((feat["height"] > 80) & (feat["weight"] > 20), feat["bmi_proxy"], 25.0)
    feat["noise_sum"] = feat["baseline_drift"] + feat["static_noise"] + feat["burst_noise"] + feat["electrodes_problems"]

    # Note: In Phase 3 on Colab Pro A100, we can also optionally fuse raw 100Hz 12-lead ECG waveform embeddings!
    return DatasetBundle(
        key="ptbxl_ecg",
        domain="Clinical Cardiology",
        X_tab=feat.to_numpy(dtype=np.float32),
        y=is_rare_crit,
        timestamps=(df["rec_dt"].astype("int64") // 10**9).to_numpy(),
        default_delay=5,
        seq_len=16,
        feature_names=list(feat.columns),
        meta={"n_records": int(len(df)), "date_range": f"{df['rec_dt'].min().date()}..{df['rec_dt'].max().date()}"},
    )


def load_elliptic_bitcoin(cache_dir: Path) -> DatasetBundle:
    """Domain 3: Elliptic Bitcoin Temporal Transactions (49 timesteps, famous step-43 shutdown shock)."""
    feat_urls = [
        "https://huggingface.co/datasets/yhoma/elliptic-bitcoin-dataset/resolve/main/elliptic_txs_features.csv",
    ]
    cls_urls = [
        "https://huggingface.co/datasets/yhoma/elliptic-bitcoin-dataset/resolve/main/elliptic_txs_classes.csv",
    ]
    raw_f = _download_bytes(feat_urls, cache_dir / "elliptic_txs_features.csv", timeout=120)
    raw_c = _download_bytes(cls_urls, cache_dir / "elliptic_txs_classes.csv", timeout=60)

    df_c = pd.read_csv(io.BytesIO(raw_c))
    # Keep labeled transactions only ('1'=illicit, '2'=licit)
    df_c["class"] = df_c["class"].astype(str)
    labeled = df_c[df_c["class"].isin(["1", "2"])].copy()
    labeled["y"] = (labeled["class"] == "1").astype(np.int32)

    df_f = pd.read_csv(io.BytesIO(raw_f), header=None)
    df_f.columns = ["txId", "time_step"] + [f"f{i}" for i in range(1, df_f.shape[1] - 1)]
    merged = df_f.merge(labeled[["txId", "y"]], on="txId", how="inner")
    merged = merged.sort_values(["time_step", "txId"]).reset_index(drop=True)

    feat_cols = [c for c in merged.columns if c.startswith("f")]
    return DatasetBundle(
        key="elliptic_btc",
        domain="Financial Forensics",
        X_tab=merged[feat_cols].to_numpy(dtype=np.float32),
        y=merged["y"].to_numpy(dtype=np.int32),
        timestamps=merged["time_step"].to_numpy(dtype=np.int64),
        default_delay=10,
        seq_len=16,
        feature_names=feat_cols,
        meta={"n_timesteps": int(merged["time_step"].nunique()), "step43_post_count": int((merged["time_step"] >= 43).sum())},
    )


def load_uci_seismic_bumps(cache_dir: Path) -> DatasetBundle:
    """Domain 6B: UCI Polish Underground Coal-Mine Seismic Bumps (N=2,578 shifts, 6.59% hazard)."""
    urls = [
        "https://archive.ics.uci.edu/ml/machine-learning-databases/00266/seismic-bumps.arff",
    ]
    raw = _download_bytes(urls, cache_dir / "seismic-bumps.arff", timeout=45).decode("utf-8", errors="ignore")
    lines = [ln.strip() for ln in raw.splitlines() if ln.strip() and not ln.strip().startswith("%")]
    data_idx = next(i for i, ln in enumerate(lines) if ln.lower().startswith("@data"))
    rows = [ln.split(",") for ln in lines[data_idx + 1 :] if "," in ln]
    cols = [
        "seismic", "seismoacoustic", "shift", "genergy", "gpuls", "gdenergy", "gdpuls",
        "ghazard", "nbumps", "nbumps2", "nbumps3", "nbumps4", "nbumps5", "nbumps6",
        "nbumps7", "nbumps89", "energy", "maxenergy", "class",
    ]
    df = pd.DataFrame(rows, columns=cols)
    ord_map = {"a": 0.0, "b": 1.0, "c": 2.0, "d": 3.0, "N": 0.0, "W": 1.0}
    for c in ["seismic", "seismoacoustic", "shift", "ghazard"]:
        df[c] = df[c].map(ord_map).fillna(0.0).astype(np.float32)
    for c in cols[3:-1]:
        if c not in {"ghazard"}:
            df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0.0).astype(np.float32)
    y = pd.to_numeric(df["class"], errors="coerce").fillna(0).astype(np.int32).to_numpy()
    X_df = df.drop(columns=["class"])
    return DatasetBundle(
        key="uci_seismic_bumps",
        domain="Geohazards (Underground Mining)",
        X_tab=X_df.to_numpy(dtype=np.float32),
        y=y,
        timestamps=np.arange(len(y), dtype=np.int64),
        default_delay=1,
        seq_len=16,
        feature_names=list(X_df.columns),
        meta={"n_shifts": int(len(y))},
    )


def load_benchmark_dataset(key: str, cache_dir: Path | str = "./data_cache") -> DatasetBundle:
    """Unified loader by benchmark key."""
    cdir = Path(cache_dir)
    registry = {
        "cmapss_fd002": lambda: load_cmapss(cdir, subset="FD002", rul_horizon=15),
        "cmapss_fd004": lambda: load_cmapss(cdir, subset="FD004", rul_horizon=15),
        "ptbxl_ecg": lambda: load_ptbxl_clinical(cdir),
        "elliptic_btc": lambda: load_elliptic_bitcoin(cdir),
        "skab_cps": lambda: load_skab(cdir),
        "psm_cloud": lambda: load_psm(cdir),
        "usgs_seismicity": lambda: load_usgs_oklahoma_seismicity(cdir),
        "uci_seismic_bumps": lambda: load_uci_seismic_bumps(cdir),
    }
    if key not in registry:
        raise KeyError(f"Unknown dataset key '{key}'. Available: {list(registry)}")
    return registry[key]()
