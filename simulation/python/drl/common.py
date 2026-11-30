"""Shared infrastructure for every Stage 2 policy (learning agents and heuristics).

Design notes:
  * NON-ORACLE STATE: the state never contains the current flow's true demand,
    true RTT or the server recorded in the trace. It only uses what an
    orchestrator knows before the flow starts: the user's last COMPLETED
    observation, the user's current/previous server, location, service, time,
    and per-server measured statistics (EWMA of FlowMonitor outcomes, load).
  * ONE reward and ONE SLA-violation signal for every learning agent.
  * Transitions are linked along each (user, service) trajectory.
  * Per-episode logs (reward, loss, epsilon, violation rate) for convergence curves.
  * Seeds for every agent; train vs evaluation episodes are explicit.

Protocol (JSON lines over TCP, ns-3 is the client) -- see simulation/ns-3/PROTOCOL.md (v3):
  episode_start, history, choose, outcomes, train, episode_end, shutdown
"""
from __future__ import annotations

import json
import math
import socket
import time
from collections import defaultdict, deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

import config as C
from common import utils

VIDEO_SLICES = list(C.VIDEO_SLICES)
GAMING_SLICES = list(C.GAMING_SLICES)


def slices_for(fam: str) -> List[str]:
    return VIDEO_SLICES if fam == "video" else GAMING_SLICES


def slice_rate(name: str) -> float:
    return C.VIDEO_SLICES[name][0] if name in C.VIDEO_SLICES else C.GAMING_SLICES[name][1]


def slice_price(name: str) -> float:
    return C.VIDEO_SLICES[name][1] if name in C.VIDEO_SLICES else C.GAMING_SLICES[name][2]


def rule_slice(fam: str, service: str, demand_mbps: float, rtt_ms: float) -> str:
    """The deployed Stage 1 rule (also used by the heuristics and UCB)."""
    if fam == "video":
        for name, (cap, _) in C.VIDEO_SLICES.items():
            if demand_mbps <= cap:
                return name
        return VIDEO_SLICES[-1]
    if rtt_ms < 0 or rtt_ms <= C.GAMING_RTT_THRESHOLD_MS[service]:   # unknown RTT -> protect
        return C.GAMING_OWN_CLASS[service]
    return C.GAMING_DOWNGRADE_CLASS[service]


# ---------------------------------------------------------------------------
# Reward and SLA signal (single definition)
# ---------------------------------------------------------------------------
def sla_violated(fam: str, service: str, thr: float, rtt: float, req: float, failed: bool) -> bool:
    if failed:
        return True
    if fam == "gaming":
        return rtt > C.GAMING_RTT_THRESHOLD_MS[service]
    return thr < 0.9 * min(req, 40.0) or rtt > C.VIDEO_RTT_THRESHOLD_MS


def reward(fam: str, service: str, slice_name: str, thr: float, rtt: float, loss: float,
           req: float, failed: bool) -> float:
    cost = slice_price(slice_name) / 0.48
    if failed:
        return -4.0 - 0.25 * cost
    req = max(req, 0.1)
    if fam == "video":
        r = (1.75 * min(thr / req, 1.25) + 0.75 * min(thr / 15.0, 1.25) - 0.30 * min(rtt / 150.0, 2.0)
             - 2.0 * loss - 0.35 * cost - 0.25 * min(max(slice_rate(slice_name) - req, 0) / 40.0, 1.0))
        return float(np.clip(r, -5, 4))
    thr_ms = C.GAMING_RTT_THRESHOLD_MS[service]
    sla = 1.5 if rtt <= thr_ms else -2.0 * min((rtt - thr_ms) / thr_ms, 2.0)
    r = sla + 0.5 * min(thr / 8.0, 1.0) + 0.5 * (1 - loss) - 0.25 * cost
    return float(np.clip(r, -5, 3))


# ---------------------------------------------------------------------------
# Online statistics known to the orchestrator
# ---------------------------------------------------------------------------
class ServerStats:
    """EWMA of measured outcomes per (family, server) and live load counters."""

    def __init__(self, alpha: float = 0.05):
        self.alpha = alpha
        self.ewma: Dict[Tuple[str, int], Dict[str, float]] = {}
        self.active = defaultdict(int)          # flows decided but not yet completed

    def features(self, fam: str, sid: int) -> Tuple[float, float, float, float]:
        s = self.ewma.get((fam, sid))
        if not s:
            return 0.0, 0.5, 0.0, 0.0           # thr, rtt, failure, seen-flag
        target = 15.0 if fam == "video" else 8.0
        return (min(s["thr"] / target, 2.0), min(s["rtt"] / 150.0, 2.0), s["fail"], 1.0)

    def update(self, fam: str, sid: int, thr: float, rtt: float, failed: bool) -> None:
        a = self.alpha
        s = self.ewma.setdefault((fam, sid), {"thr": thr, "rtt": rtt, "fail": float(failed)})
        s["thr"] = (1 - a) * s["thr"] + a * thr
        s["rtt"] = (1 - a) * s["rtt"] + a * (rtt if not failed else 300.0)
        s["fail"] = (1 - a) * s["fail"] + a * float(failed)


class UserHistory:
    """Per (user, service) sequence of COMPLETED observations, in the forecaster's
    raw-feature order. Only outcomes already reported by ns-3 are appended, so the
    sequence is causal."""

    def __init__(self, maxlen: int = C.SEQ_LEN):
        self.rows: Dict[Tuple[str, str], deque] = defaultdict(lambda: deque(maxlen=maxlen))
        self.servers: Dict[Tuple[str, str], int] = {}

    def append(self, key, raw_row: Dict[str, float], server_id: int) -> None:
        self.rows[key].append(raw_row)
        self.servers[key] = server_id

    def last(self, key) -> Optional[Dict[str, float]]:
        r = self.rows.get(key)
        return r[-1] if r else None


# ---------------------------------------------------------------------------
# State
# ---------------------------------------------------------------------------
GLOBAL_DIM = 14
CAND_DIM = 9


def build_state(msg: Dict, stats: ServerStats, extra_global: Optional[List[float]] = None,
                extra_cand: Optional[np.ndarray] = None) -> Tuple[np.ndarray, int]:
    """Non-oracle state: [global (14 + extra), candidates (MAX_CANDIDATES x (9 + extra))]."""
    fam = C.family(msg["service"])
    obs = msg.get("observed") or {}
    has_obs = 1.0 if obs.get("last_len_bytes", -1) >= 0 else 0.0
    last_mbps = max(obs.get("last_len_bytes", 0), 0) * 8 / 1e6
    tod = 2 * math.pi * (float(msg.get("time_s", 0)) % 86400) / 86400
    onehot = [1.0 if msg["service"] == s else 0.0 for s in C.SERVICES]
    g = [has_obs, min(last_mbps / 40, 2), min(max(obs.get("last_rtt_ms", 0), 0) / 150, 2),
         min(max(obs.get("last_thr_mbps", 0), 0) / 40, 2),
         msg.get("user_lon", 0) / 180, msg.get("user_lat", 0) / 90,
         math.sin(tod), math.cos(tod)] + onehot
    g = g + list(extra_global or [])
    cands = msg["candidates"][: C.MAX_CANDIDATES]
    prev = msg.get("prev_server_id", -1)
    rows = []
    for c in cands:
        thr, rtt, fail, seen = stats.features(fam, int(c["server_id"]))
        rows.append([min(c.get("distance_km", 0) / 10000, 2), min(c.get("geo_rtt_ms", 0) / 150, 2),
                     thr, rtt, fail, seen, min(stats.active[int(c["server_id"])] / 50, 2),
                     1.0 if int(c["server_id"]) == prev else 0.0,
                     min(c.get("reserved_mbps", 0) / 1000, 2)])
    cand = np.zeros((C.MAX_CANDIDATES, CAND_DIM + (0 if extra_cand is None else extra_cand.shape[1])),
                    np.float32)
    if rows:
        block = np.asarray(rows, np.float32)
        if extra_cand is not None:
            block = np.concatenate([block, extra_cand[: len(rows)]], axis=1)
        cand[: len(rows)] = block
    state = np.concatenate([np.asarray(g, np.float32), cand.ravel()])
    return np.clip(state, -5, 5), len(cands)


# ---------------------------------------------------------------------------
# Replay and trajectories
# ---------------------------------------------------------------------------
class Replay:
    def __init__(self, cap: int, dim: int, seed: int, cost: bool = False):
        self.s = np.zeros((cap, dim), np.float32)
        self.s2 = np.zeros((cap, dim), np.float32)
        self.a = np.zeros(cap, np.int64)
        self.r = np.zeros(cap, np.float32)
        self.c = np.zeros(cap, np.float32)
        self.d = np.zeros(cap, np.float32)
        self.n2 = np.zeros(cap, np.int64)
        self.cap, self.size, self.ptr = cap, 0, 0
        self.rng = np.random.default_rng(seed)

    def add(self, s, a, r, s2, done, n2, c=0.0):
        i = self.ptr
        self.s[i], self.a[i], self.r[i], self.s2[i], self.d[i], self.n2[i], self.c[i] = s, a, r, s2, done, n2, c
        self.ptr = (self.ptr + 1) % self.cap
        self.size = min(self.size + 1, self.cap)

    def sample(self, n):
        i = self.rng.integers(0, self.size, n)
        return self.s[i], self.a[i], self.r[i], self.s2[i], self.d[i], self.n2[i], self.c[i]


@dataclass
class Pending:
    key: Tuple[str, str]
    fam: str
    service: str
    state: np.ndarray
    action: int
    n_cand: int
    server_id: int
    slice_name: str
    outcome: Optional[Dict] = None
    next_state: Optional[np.ndarray] = None
    next_n: int = 0


class Trajectories:
    """Holds decisions until their outcome is known AND the same (user, service) has
    made its next decision (whose state becomes next_state). Last decisions of an
    episode are flushed as terminal."""

    def __init__(self):
        self.by_id: Dict[int, Pending] = {}
        self.last_of_key: Dict[Tuple[str, str], int] = {}

    def add(self, did: int, p: Pending) -> None:
        prev = self.last_of_key.get(p.key)
        if prev is not None and prev in self.by_id:
            self.by_id[prev].next_state, self.by_id[prev].next_n = p.state, p.n_cand
        self.last_of_key[p.key] = did
        self.by_id[did] = p

    def ready(self) -> List[Tuple[int, Pending]]:
        out = [(d, p) for d, p in self.by_id.items() if p.outcome is not None and p.next_state is not None]
        for d, _ in out:
            del self.by_id[d]
        return out

    def flush_terminal(self) -> List[Tuple[int, Pending]]:
        out = [(d, p) for d, p in self.by_id.items() if p.outcome is not None]
        self.by_id.clear()
        self.last_of_key.clear()
        return out


# ---------------------------------------------------------------------------
# Base agent and socket server
# ---------------------------------------------------------------------------
class BaseAgent:
    """Subclasses implement: decide(msg) -> (server_id, slice, state, action, n_cand)
    and optionally learn(steps) -> dict. Everything else is shared."""

    name = "base"
    learns = False

    def __init__(self, out_dir: Path, seed: int):
        self.out_dir = Path(out_dir) / self.name / f"seed{seed}"
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        utils.set_seed(seed)
        self.stats = ServerStats()
        self.history = UserHistory()
        self.traj = Trajectories()
        self.training = True
        self.episode = 0
        self.ep_log = defaultdict(float)
        self.decision_server: Dict[int, int] = {}

    # -- hooks -------------------------------------------------------------
    def decide(self, msg: Dict):
        raise NotImplementedError

    def store(self, p: Pending, done: bool) -> None:
        pass

    def learn(self, steps: int) -> Dict:
        return {}

    def on_outcome(self, p: Pending, item: Dict) -> None:
        pass

    def save(self) -> None:
        pass

    # -- protocol ------------------------------------------------------------
    def handle(self, msg: Dict) -> Dict:
        t = msg["type"]
        if t == "episode_start":
            self.episode = int(msg.get("episode", self.episode + 1))
            self.training = bool(msg.get("training", True)) and self.learns
            self.ep_log = defaultdict(float)
            self.ep_start = time.time()
            self.ep_net = str(msg.get("net", ""))
            # every episode (train or evaluation, any scenario) starts with no monitoring state,
            # so heuristics and learning agents see the same information at test time
            self.stats = ServerStats()
            self.history = UserHistory()
            self.traj = Trajectories()
            return {"ok": True}
        if t == "history":
            # past observations of a user before its first decision in this run (trace rows
            # preceding the replayed window); they enter the causal history only
            for it in msg["items"]:
                key = (str(it["user"]), it["service"])
                self.history.append(key, {k: it[k] for k in ("len_bytes", "rtt_ms", "thr_mbps", "server_lon",
                                                             "server_lat", "user_lon", "user_lat", "peers",
                                                             "src_total_bytes", "time_s") if k in it},
                                    int(it.get("server_id", -1)))
            return {"ok": True}
        if t == "choose":
            t0 = time.perf_counter()
            sid, sl, state, action, n = self.decide(msg)
            self.ep_log["decision_ms"] += (time.perf_counter() - t0) * 1e3
            self.ep_log["decisions"] += 1
            key = (str(msg["user"]), msg["service"])
            self.traj.add(int(msg["decision_id"]), Pending(key, C.family(msg["service"]), msg["service"],
                                                           state, action, n, sid, sl))
            self.stats.active[sid] += 1
            return {"ok": True, "server_id": sid, "slice": sl}
        if t == "outcomes":
            for item in msg["items"]:
                self._outcome(item)
            for _, p in self.traj.ready():
                self._finish(p, done=False)
            return {"ok": True}
        if t == "train":
            for _, p in self.traj.flush_terminal():
                self._finish(p, done=True)
            stats = self.learn(int(msg.get("steps", 0))) if self.training else {}
            return {"ok": True, **stats}
        if t == "episode_end":
            self._write_episode_log()
            self.save()
            return {"ok": True}
        if t == "shutdown":
            self.save()
            return {"ok": True, "bye": True}
        raise ValueError(f"unknown message type {t}")

    def _outcome(self, item: Dict) -> None:
        p = self.traj.by_id.get(int(item["decision_id"]))
        if p is None:
            return
        p.outcome = item
        self.stats.active[p.server_id] = max(0, self.stats.active[p.server_id] - 1)
        failed = bool(item.get("failed", False))
        thr, rtt = float(item.get("throughput_mbps", 0)), float(item.get("rtt_ms", 300))
        self.stats.update(p.fam, p.server_id, thr, rtt, failed)
        self.history.append(p.key, {"len_bytes": float(item.get("demand_bytes", 0)), "rtt_ms": rtt,
                                    "thr_mbps": thr, "server_id": p.server_id,
                                    **{k: item[k] for k in ("server_lon", "server_lat", "user_lon", "user_lat",
                                                            "peers", "src_total_bytes", "time_s") if k in item}},
                            p.server_id)
        self.on_outcome(p, item)

    def _finish(self, p: Pending, done: bool) -> None:
        o = p.outcome
        req = float(o.get("demand_bytes", 0)) * 8 / 1e6
        thr, rtt, loss = float(o.get("throughput_mbps", 0)), float(o.get("rtt_ms", 300)), float(o.get("loss_ratio", 1))
        failed = bool(o.get("failed", False))
        r = reward(p.fam, p.service, p.slice_name, thr, rtt, loss, req, failed)
        v = sla_violated(p.fam, p.service, thr, rtt, req, failed)
        p.outcome["_reward"], p.outcome["_violation"] = r, float(v)
        self.ep_log[f"{p.fam}_reward"] += r
        self.ep_log[f"{p.fam}_n"] += 1
        self.ep_log[f"{p.fam}_violations"] += float(v)
        self.ep_log[f"{p.fam}_price"] += slice_price(p.slice_name)
        if self.training:
            if p.next_state is None:
                p.next_state, p.next_n, done = p.state, p.n_cand, True
            self.store(p, done)

    def _write_episode_log(self) -> None:
        row = {"episode": self.episode, "training": int(self.training), "seed": self.seed,
               "net": getattr(self, "ep_net", ""),
               "wall_s": round(time.time() - getattr(self, "ep_start", time.time()), 1)}
        for fam in ("video", "gaming"):
            n = max(self.ep_log[f"{fam}_n"], 1)
            row[f"{fam}_mean_reward"] = self.ep_log[f"{fam}_reward"] / n
            row[f"{fam}_violation_rate"] = self.ep_log[f"{fam}_violations"] / n
            row[f"{fam}_mean_price"] = self.ep_log[f"{fam}_price"] / n
        row["decision_ms_mean"] = self.ep_log["decision_ms"] / max(self.ep_log["decisions"], 1)
        row.update({k: v for k, v in self.ep_log.items() if k.startswith(("learn_", "assisted_"))})
        utils.append_jsonl(self.out_dir / "episodes.jsonl", row)


def serve(agent: BaseAgent, port: int, host: str = "127.0.0.1") -> None:
    """Blocking JSON-lines server; one ns-3 connection at a time."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as srv:
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind((host, port))
        srv.listen(1)
        print(f"[{agent.name}] listening on {host}:{port}", flush=True)
        while True:
            conn, _ = srv.accept()
            with conn, conn.makefile("rwb") as f:
                for line in f:
                    msg = json.loads(line)
                    try:
                        resp = agent.handle(msg)
                    except Exception as e:          # report errors to ns-3 instead of hanging
                        resp = {"ok": False, "error": repr(e)}
                    f.write((json.dumps(resp) + "\n").encode())
                    f.flush()
                    if resp.get("bye"):
                        return


def epsilon(decisions: int) -> float:
    return max(C.EPS_END, C.EPS_START * math.exp(-decisions / C.EPS_DECAY_DECISIONS))
