"""Build the replay files that ns-3 (scratch/orchestrator) reads. Run once on the VM.

    python3 prep_replay.py                 # all files, default settings from config.py

Inputs : the GAViST5G CSV (config.DATASET_CSV) and the Windows split
         (artifacts/split/row_split.csv, server_index.json).
Outputs: outputs/replay/
  replay_train.csv      every train row (DRL training episodes pick a time block of it)
  replay_test.csv       every test row, plus the purge rows just before each user's test
                        segment marked role=1 (history only: sent to the agent as past
                        monitoring data, never replayed as flows)
  replay_test_x{k}.csv  the test file with every user cloned k times (scalability sweep)
  servers.csv           server catalogue: id, ip, coordinates, services, calibrated path delay
  users.csv             user coordinates (true lat/lon) and location cluster
  windows.json          the busiest test windows for the 5G-LENA evaluation
  calibration.json      path-delay calibration summary

Notes
  * The dataset stores the USER coordinates swapped (the 'Longitude' column holds the
    latitude, ~45.4, and vice versa). The model features keep the dataset order (that is
    what the forecasters were trained on: f_ulon/f_ulat); geography uses the true values.
  * Server path delay is calibrated per server from TRAINING rows only:
        one-way = max(0.5, (median train ARTT - RAN_RTT_REF_MS) / 2)
    Servers with fewer than 20 train rows (or test-only servers) use a fit of
    median ARTT on geographic RTT over the trained servers.
  * The candidate catalogue for each service is the set of servers seen in TRAIN rows
    for that service (no test information).
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

import config as C

FIBER_KM_PER_MS = 200.0
TCP_FAMILY = {"TCP", "TLSV1.3", "TLSV1.2", "TLSV1", "SSL", "SSLV2", "HTTP", "OCSP", "THRIFT"}
UPF_CENTRAL = (43.6532, -79.3832)     # Toronto (regional core)


def haversine_km(lat1, lon1, lat2, lon2):
    p = np.pi / 180
    a = (np.sin((lat2 - lat1) * p / 2) ** 2
         + np.cos(lat1 * p) * np.cos(lat2 * p) * np.sin((lon2 - lon1) * p / 2) ** 2)
    return 2 * 6371.0 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def load(dataset: Path, split_dir: Path) -> pd.DataFrame:
    rs = pd.read_csv(split_dir / "row_split.csv")
    cols = ["SourceIP", "DestinationIP", "Protocol", "Direction", "Length", "ARTT",
            "SourceLongitude", "SourceLatitude", "DestinationLongitude", "DestinationLatitude",
            "SrcConnectedPeers", "SrcTotalBytes"]
    raw = pd.read_csv(dataset, usecols=cols)
    m = raw.loc[rs["RowID"].to_numpy()].reset_index(drop=True)
    df = rs.copy()
    src_is_server = (m["SourceIP"].to_numpy() == rs["ServerIP"].to_numpy())
    df["f_ulon"] = np.where(src_is_server, m["DestinationLongitude"], m["SourceLongitude"])
    df["f_ulat"] = np.where(src_is_server, m["DestinationLatitude"], m["SourceLatitude"])
    df["srv_lon"] = np.where(src_is_server, m["SourceLongitude"], m["DestinationLongitude"])
    df["srv_lat"] = np.where(src_is_server, m["SourceLatitude"], m["DestinationLatitude"])
    # true user coordinates (the dataset swaps them for the user endpoint)
    swapped = df["f_ulon"].abs().between(40, 60) & df["f_ulat"].between(-90, -60)
    if not swapped.all():
        print(f"[warn] {(~swapped).sum()} rows do not look swapped; using them as stored")
    df["lat"] = np.where(swapped, df["f_ulon"], df["f_ulat"])
    df["lon"] = np.where(swapped, df["f_ulat"], df["f_ulon"])
    df["length"] = m["Length"].astype(np.int64)
    df["artt"] = m["ARTT"].astype(float)
    df["peers"] = m["SrcConnectedPeers"].astype(float)
    df["src_bytes"] = m["SrcTotalBytes"].astype(float)
    df["dl"] = (m["Direction"].astype(str).str.lower() == "downlink").astype(int)
    df["tcp"] = m["Protocol"].astype(str).str.upper().isin(TCP_FAMILY).astype(int)
    t = pd.to_datetime(df["AdjustedTime"])
    df["time_s"] = (t.dt.hour * 3600 + t.dt.minute * 60 + t.dt.second).astype(int)
    df = df.rename(columns={"RowID": "row_id", "User": "user", "Service": "service",
                            "ServerIP": "server_ip", "Segment": "segment"})
    return df


def build_servers(df: pd.DataFrame, split_dir: Path) -> pd.DataFrame:
    idx = json.loads((split_dir / "server_index.json").read_text())
    n_known = len(idx)
    first = df.groupby("server_ip").agg(lat=("srv_lat", "first"), lon=("srv_lon", "first"))
    extra = sorted(set(first.index) - set(idx))
    ids = dict(idx)
    for k, ip in enumerate(extra):          # test-only servers: ids after the model's 'unknown' class
        ids[ip] = n_known + 1 + k
    tr = df[df["segment"] == "train"]
    svc = tr.groupby("server_ip")["service"].agg(lambda s: ";".join(sorted(set(s))))
    # calibration (training rows only)
    ref_lat, ref_lon = df["lat"].median(), df["lon"].median()
    g = tr.groupby("server_ip").agg(artt=("artt", "median"), n=("artt", "size"))
    first["geo_rtt"] = 2 * haversine_km(ref_lat, ref_lon, first["lat"], first["lon"]) / FIBER_KM_PER_MS
    gg = g.join(first)
    fit = gg[gg["n"] >= 20]
    A = np.vstack([np.ones(len(fit)), fit["geo_rtt"].to_numpy()]).T
    w = np.sqrt(fit["n"].to_numpy())
    a, b = np.linalg.lstsq(A * w[:, None], fit["artt"].to_numpy() * w, rcond=None)[0]
    out = first.copy()
    out["server_id"] = [ids[ip] for ip in out.index]
    out["in_train"] = out.index.isin(set(idx)).astype(int)
    out["services"] = svc.reindex(out.index).fillna("")
    med = g["artt"].where(g["n"] >= 20).reindex(out.index)
    prior = med.fillna(a + b * out["geo_rtt"])
    out["prior_rtt_ms"] = prior.round(2)
    out["base_owd_ms"] = np.maximum(0.5, (prior - C.RAN_RTT_REF_MS) / 2).round(3)
    out = out.reset_index().rename(columns={"server_ip": "ip"})
    cal = {"fit_artt_ms": {"a": float(a), "b_per_geo_ms": float(b)}, "ran_rtt_ref_ms": C.RAN_RTT_REF_MS,
           "servers": int(len(out)), "train_servers": int(out["in_train"].sum()),
           "calibrated_from_median": int(med.notna().sum())}
    return out[["server_id", "ip", "lat", "lon", "in_train", "services", "prior_rtt_ms", "base_owd_ms"]], cal


REPLAY_COLS = ["role", "row_id", "user", "service", "server_id", "time_s", "length", "artt", "peers",
               "src_bytes", "dl", "tcp", "f_ulon", "f_ulat", "lat", "lon"]


def with_ids(df, servers):
    m = dict(zip(servers["ip"], servers["server_id"]))
    out = df.copy()
    out["server_id"] = out["server_ip"].map(m).astype(int)
    return out


def replay_train(df):
    r = df[df["segment"] == "train"].copy()
    r["role"] = 0
    return r


def replay_test(df):
    parts = []
    for _, g in df.groupby("user", sort=False):
        seg = g["segment"].to_numpy()
        test_pos = np.flatnonzero(seg == "test")
        if len(test_pos) == 0:
            continue
        first = test_pos[0]
        hist = g.iloc[max(0, first - C.SEQ_LEN):first].copy()
        hist["role"] = 1
        t = g.iloc[test_pos].copy()
        t["role"] = 0
        parts += [hist, t]
    return pd.concat(parts)


def clone_users(r, k, seed=0):
    rng = np.random.default_rng(seed)
    out = [r]
    for c in range(1, k):
        shift = {u: int(rng.integers(-900, 901)) for u in r["user"].unique()}
        x = r.copy()
        x["time_s"] = np.clip(x["time_s"] + x["user"].map(shift), 0, 86399)
        x["user"] = x["user"] + 1000 * c
        x["row_id"] = x["row_id"] + 10_000_000 * c
        out.append(x)
    return pd.concat(out).sort_values(["user", "time_s", "row_id"])


def busiest_windows(r, k, minutes):
    t = r.loc[r["role"] == 0, "time_s"].to_numpy()
    w = minutes * 60
    counts = np.bincount(t // 60, minlength=1440)
    score = np.convolve(counts, np.ones(minutes, int), mode="valid")       # rows in [m, m+minutes)
    chosen = []
    for m in np.argsort(-score):
        if all(abs(m - c) >= minutes for c in chosen):
            chosen.append(int(m))
        if len(chosen) == k:
            break
    out = []
    for i, m in enumerate(sorted(chosen)):
        sel = r[(r["role"] == 0) & (r["time_s"] >= m * 60) & (r["time_s"] < m * 60 + w)]
        out.append({"name": f"w{i + 1}", "t_start": m * 60, "t_end": m * 60 + w, "rows": int(len(sel)),
                    "users": int(sel["user"].nunique()),
                    "video_users": int(sel.loc[sel["service"].map(C.family) == "video", "user"].nunique())})
    return out


def write(r, path):
    r = r.sort_values(["user", "time_s", "row_id"])
    r[REPLAY_COLS].to_csv(path, index=False, float_format="%.6f")
    print(f"  {path.name}: {int((r['role'] == 0).sum())} replay rows, {int((r['role'] == 1).sum())} history rows,"
          f" {r['user'].nunique()} users")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", type=Path, default=C.DATASET_CSV)
    ap.add_argument("--split-dir", type=Path, default=C.ARTIFACTS_DIR / "split")
    ap.add_argument("--out", type=Path, default=C.REPLAY_DIR)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    print("loading", a.dataset)
    df = load(a.dataset, a.split_dir)
    servers, cal = build_servers(df, a.split_dir)
    servers.to_csv(a.out / "servers.csv", index=False)
    df = with_ids(df, servers)
    users = df.groupby("user").agg(lat=("lat", "first"), lon=("lon", "first"))
    keys = (users["lat"].round(2).astype(str) + "," + users["lon"].round(2).astype(str))
    users["cluster"] = pd.factorize(keys)[0]
    users.reset_index().to_csv(a.out / "users.csv", index=False)
    print("writing replay files to", a.out)
    write(replay_train(df), a.out / "replay_train.csv")
    test = replay_test(df)
    write(test, a.out / "replay_test.csv")
    for k in C.USER_SCALES:
        if k > 1:
            write(clone_users(test, k), a.out / f"replay_test_x{k}.csv")
    wins = busiest_windows(test, C.NR_WINDOWS, C.NR_WINDOW_MIN)
    (a.out / "windows.json").write_text(json.dumps(wins, indent=1))
    cal["windows"] = wins
    (a.out / "calibration.json").write_text(json.dumps(cal, indent=1))
    print(json.dumps(cal, indent=1))


if __name__ == "__main__":
    main()
