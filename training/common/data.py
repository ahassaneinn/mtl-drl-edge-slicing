"""Leak-free data pipeline shared by every supervised model.

Design notes:
  * Targets are taken from the row AFTER the input window (t+1), never from a
    row inside it, so the current Length/RTT/server are not inputs.
  * Per-user chronological split into train/val/test segments, with a purge
    gap of SEQ_LEN rows between segments so no window straddles two segments.
  * The scaler is fit on training rows only.
  * Service is one-hot encoded instead of z-scoring a category code.
  * Persistence baselines are produced from the same windows, so every model
    can be compared against "same as last step".

Usage:
    ds = build_dataset()                     # dict of numpy arrays + metadata
    ds["train"]["X"], ds["train"]["y_server"], ds["train"]["y_len"], ds["train"]["y_rtt"]
"""
from __future__ import annotations

import ipaddress
import json
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd

import config as C

RAW_COLUMNS = [
    "AdjustedTime", "User", "Service", "Length", "ARTT", "SourceIP", "DestinationIP",
    "SourceLongitude", "SourceLatitude", "DestinationLongitude", "DestinationLatitude",
    "SrcConnectedPeers", "SrcTotalBytes",
]


# ---------------------------------------------------------------------------
# Loading and cleaning
# ---------------------------------------------------------------------------
def _is_public(ip: str) -> bool:
    try:
        a = ipaddress.ip_address(str(ip).strip())
    except ValueError:
        return False
    return a.version == 4 and not (a.is_private or a.is_loopback or a.is_multicast
                                   or a.is_reserved or a.is_link_local)


def load_clean(path: Path = C.DATASET_CSV, nrows: Optional[int] = None,
               user_fraction: Optional[float] = None, seed: int = 0) -> pd.DataFrame:
    """Read the GAViST5G aggregated CSV and return one tidy row per (user, second).

    The public endpoint is the server; the other endpoint is the user. Rows whose
    server cannot be identified unambiguously are dropped (the same filter is
    applied to every method, including the baseline, via the exported row list).
    """
    df = pd.read_csv(path, usecols=lambda c: c in RAW_COLUMNS, nrows=nrows)
    df = df.dropna(subset=RAW_COLUMNS).copy()
    df["Service"] = df["Service"].astype(str).str.strip().str.upper()
    df = df[df["Service"].isin(C.SERVICES)]
    df["AdjustedTime"] = pd.to_datetime(df["AdjustedTime"], errors="coerce")
    df = df.dropna(subset=["AdjustedTime"])
    for col in ["Length", "ARTT", "SourceLongitude", "SourceLatitude", "DestinationLongitude",
                "DestinationLatitude", "SrcConnectedPeers", "SrcTotalBytes"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna()

    src_pub = df["SourceIP"].map(_is_public)
    dst_pub = df["DestinationIP"].map(_is_public)
    src_is_server = src_pub & ~dst_pub
    dst_is_server = dst_pub & ~src_pub
    df = df[src_is_server | dst_is_server].copy()
    s = src_is_server[df.index]
    df["ServerIP"] = np.where(s, df["SourceIP"], df["DestinationIP"])
    df["ServerLon"] = np.where(s, df["SourceLongitude"], df["DestinationLongitude"])
    df["ServerLat"] = np.where(s, df["SourceLatitude"], df["DestinationLatitude"])
    df["UserLon"] = np.where(s, df["DestinationLongitude"], df["SourceLongitude"])
    df["UserLat"] = np.where(s, df["DestinationLatitude"], df["SourceLatitude"])
    df = df[df["ServerLon"].between(-180, 180) & df["ServerLat"].between(-90, 90)]

    tod = (df["AdjustedTime"].dt.hour * 3600 + df["AdjustedTime"].dt.minute * 60
           + df["AdjustedTime"].dt.second)
    df["tod_sin"] = np.sin(2 * np.pi * tod / 86400.0)
    df["tod_cos"] = np.cos(2 * np.pi * tod / 86400.0)
    df["LengthLog"] = np.log1p(df["Length"].clip(lower=0))
    df["SrcTotalBytesLog"] = np.log1p(df["SrcTotalBytes"].clip(lower=0))
    df["RowID"] = df.index.astype(np.int64)          # original CSV row (for ns-3 export)
    if user_fraction is not None:                  # smoke test: whole timelines of a few users per service
        rng = np.random.default_rng(seed)
        keep = []
        for _, users in df.groupby("Service")["User"].unique().items():
            k = max(3, int(round(len(users) * user_fraction)))
            keep.extend(rng.choice(users, min(k, len(users)), replace=False).tolist())
        df = df[df["User"].isin(keep)]
    df = df.sort_values(["User", "AdjustedTime", "RowID"]).reset_index(drop=True)
    return df


# ---------------------------------------------------------------------------
# Split
# ---------------------------------------------------------------------------
def assign_segments(df: pd.DataFrame) -> pd.DataFrame:
    """Label each row train / val / test / purge, per user, chronologically."""
    seg = np.full(len(df), "purge", dtype=object)
    for _, idx in df.groupby("User", sort=False).indices.items():
        n = len(idx)
        n_tr = int(n * C.SPLIT[0])
        n_va = int(n * C.SPLIT[1])
        a, b = n_tr, n_tr + C.PURGE_GAP
        c, d = b + n_va, b + n_va + C.PURGE_GAP
        seg[idx[:a]] = "train"
        seg[idx[b:c]] = "val"
        seg[idx[d:]] = "test"
    out = df.copy()
    out["Segment"] = seg
    return out


# ---------------------------------------------------------------------------
# Encoding
# ---------------------------------------------------------------------------
class Scaler:
    """Standard scaler fit on training rows only; serialisable to JSON for ns-3."""

    def __init__(self):
        self.mean_: Optional[np.ndarray] = None
        self.std_: Optional[np.ndarray] = None

    def fit(self, x: np.ndarray) -> "Scaler":
        self.mean_ = x.mean(axis=0)
        self.std_ = x.std(axis=0)
        self.std_[self.std_ < 1e-9] = 1.0
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        return (x - self.mean_) / self.std_

    def inverse_col(self, v: np.ndarray, col: int) -> np.ndarray:
        return v * self.std_[col] + self.mean_[col]

    def to_json(self, path: Path, columns) -> None:
        path.write_text(json.dumps({"columns": list(columns), "mean": self.mean_.tolist(),
                                    "std": self.std_.tolist()}, indent=1))


def encode(df: pd.DataFrame, scaler: Scaler, server_index: Dict[str, int]) -> Dict[str, np.ndarray]:
    num = scaler.transform(df[C.NUMERIC_FEATURES].to_numpy(np.float64)).astype(np.float32)
    onehot = np.zeros((len(df), len(C.SERVICES)), np.float32)
    svc_idx = df["Service"].map({s: i for i, s in enumerate(C.SERVICES)}).to_numpy()
    onehot[np.arange(len(df)), svc_idx] = 1.0
    unknown = len(server_index)                       # servers unseen in training
    sid = df["ServerIP"].map(server_index).fillna(unknown).astype(np.int64).to_numpy()
    return {"feat": np.concatenate([num, onehot], axis=1), "server": sid,
            "len": num[:, C.NUMERIC_FEATURES.index("LengthLog")],
            "rtt": num[:, C.NUMERIC_FEATURES.index("ARTT")],
            "len_raw": df["Length"].to_numpy(np.float64), "rtt_raw": df["ARTT"].to_numpy(np.float64),
            "svc": svc_idx.astype(np.int64)}


# ---------------------------------------------------------------------------
# Windows
# ---------------------------------------------------------------------------
def make_windows(df: pd.DataFrame, enc: Dict[str, np.ndarray], segment: str,
                 seq_len: int = C.SEQ_LEN, flat: bool = False) -> Dict[str, np.ndarray]:
    """Windows of rows [t-seq_len+1 .. t] -> targets at row t+HORIZON.

    The target row is always in `segment`. Input rows must belong to `segment` or to
    the purge gap just before it (purge rows are never anyone's target), so a window
    can never contain a row from another segment. Because the purge gap equals
    seq_len, train windows and val/test windows share no rows at all.
    `flat=True` returns only the last row (for the DNN), still predicting t+1.
    """
    X, ys, yl, yr, svc, last_s, last_l, last_r, row_ids, lraw, rraw = ([] for _ in range(11))
    seg_all = df["Segment"].to_numpy()
    rowid = df["RowID"].to_numpy()
    allowed = {segment, "purge"} if segment != "train" else {"train"}
    for _, idx in df.groupby("User", sort=False).indices.items():
        n = len(idx)
        if n < seq_len + C.HORIZON:
            continue
        seg = seg_all[idx]
        ok = np.isin(seg, list(allowed))
        # number of consecutive allowed rows ending at each position
        run = np.zeros(n, np.int64)
        for i in range(n):
            run[i] = run[i - 1] + 1 if (ok[i] and i > 0) else int(ok[i])
        for end in range(seq_len - 1, n - C.HORIZON):
            t = end + C.HORIZON
            if seg[t] != segment or run[end] < seq_len:
                continue
            win = idx[end - seq_len + 1:end + 1]
            tgt = idx[t]
            X.append(enc["feat"][win[-1:]] if flat else enc["feat"][win])
            ys.append(enc["server"][tgt]); yl.append(enc["len"][tgt]); yr.append(enc["rtt"][tgt])
            svc.append(enc["svc"][tgt]); row_ids.append(rowid[tgt])
            last_s.append(enc["server"][win[-1]]); last_l.append(enc["len"][win[-1]])
            last_r.append(enc["rtt"][win[-1]])
            lraw.append(enc["len_raw"][tgt]); rraw.append(enc["rtt_raw"][tgt])
    if not X:
        raise ValueError(f"No windows for segment {segment}")
    X = np.stack(X).astype(np.float32)
    if flat:
        X = X[:, 0, :]
    return {"X": X, "y_server": np.array(ys), "y_len": np.array(yl, np.float32),
            "y_rtt": np.array(yr, np.float32), "svc": np.array(svc), "row_id": np.array(row_ids),
            "persist_server": np.array(last_s), "persist_len": np.array(last_l, np.float32),
            "persist_rtt": np.array(last_r, np.float32),
            "len_bytes": np.array(lraw), "rtt_ms": np.array(rraw)}


def build_dataset(path: Path = C.DATASET_CSV, nrows: Optional[int] = None, flat: bool = False,
                  out_dir: Optional[Path] = None, user_fraction: Optional[float] = None) -> Dict[str, object]:
    df = assign_segments(load_clean(path, nrows, user_fraction))
    train_rows = df[df["Segment"] == "train"]
    scaler = Scaler().fit(train_rows[C.NUMERIC_FEATURES].to_numpy(np.float64))
    servers = sorted(train_rows["ServerIP"].unique())
    server_index = {ip: i for i, ip in enumerate(servers)}
    enc = encode(df, scaler, server_index)
    ds = {seg: make_windows(df, enc, seg, flat=flat) for seg in ("train", "val", "test")}
    ds.update({"scaler": scaler, "server_index": server_index, "n_servers": len(servers) + 1,
               "n_features": enc["feat"].shape[1], "frame": df})
    check_no_leak(ds)
    if out_dir is not None:
        export_split(ds, out_dir)
    return ds


# ---------------------------------------------------------------------------
# Safety checks and export
# ---------------------------------------------------------------------------
def check_no_leak(ds: Dict[str, object]) -> None:
    """Fail loudly if any target row appears in two segments."""
    seen = {}
    for seg in ("train", "val", "test"):
        for rid in ds[seg]["row_id"]:
            if rid in seen and seen[rid] != seg:
                raise AssertionError(f"Row {rid} is a target in both {seen[rid]} and {seg}")
            seen[rid] = seg


def export_split(ds: Dict[str, object], out_dir: Path) -> None:
    """Write the row-level split, the scaler and the server map for ns-3 and the agents.

    ns-3 must replay train rows in DRL training episodes and test rows in evaluation
    episodes, for every method including the baseline.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    df = ds["frame"]
    df[["RowID", "User", "Service", "ServerIP", "AdjustedTime", "Segment"]].to_csv(
        out_dir / "row_split.csv", index=False)
    ds["scaler"].to_json(out_dir / "scaler.json", C.NUMERIC_FEATURES)
    (out_dir / "server_index.json").write_text(json.dumps(ds["server_index"], indent=1))
    (out_dir / "feature_layout.json").write_text(json.dumps(
        {"numeric": C.NUMERIC_FEATURES, "one_hot_services": list(C.SERVICES),
         "seq_len": C.SEQ_LEN, "horizon": C.HORIZON}, indent=1))


def persistence_metrics(split: Dict[str, np.ndarray]) -> Dict[str, float]:
    """'Same as last step' baseline every model must beat."""
    return {"server_acc": float((split["persist_server"] == split["y_server"]).mean()),
            "len_mse": float(((split["persist_len"] - split["y_len"]) ** 2).mean()),
            "rtt_mse": float(((split["persist_rtt"] - split["y_rtt"]) ** 2).mean())}
