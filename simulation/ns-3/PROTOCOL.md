# ns-3 <-> agent protocol (v3) and the simulation scenarios

One ns-3 scenario (`scratch/orchestrator.cc`) serves **every** method, so all methods replay the
same rows on the same network. Python agents are TCP servers; ns-3 is the client. One JSON object
per line; every request gets one JSON reply (`{"ok": false, "error": ...}` aborts the run).

## Messages (ns-3 -> agent)

| type | fields | reply |
|---|---|---|
| `episode_start` | `episode`, `training` (bool), `expected_decisions`, `seed`, `net` | `{ok}` |
| `history` (new in v3) | `items` = past rows of ONE user, oldest first: `{user, service, len_bytes, rtt_ms, thr_mbps, server_id, server_ip, server_lon, server_lat, user_lon, user_lat, peers, src_total_bytes, time_s}`. Sent once, just before the user's first `choose` of the run: the up-to-60 trace rows preceding the replayed window (the purge gap before the test segment, or earlier train rows). They are past monitoring data, never flows. | `{ok}` |
| `choose` | `decision_id`, `user`, `service`, `time_s`, `user_lon`, `user_lat`, `prev_server_id` (-1 if none), `observed` = the user's **last completed** flow `{last_len_bytes, last_rtt_ms, last_thr_mbps}` (omitted if none), `candidates` = up to 30 `{server_id, server_ip, lon, lat, distance_km, geo_rtt_ms, reserved_mbps}` | `{ok, server_id, slice}` |
| `outcomes` | `items` = `{decision_id, throughput_mbps, rtt_ms, loss_ratio, tx_bytes, rx_bytes, duration_s, failed, demand_bytes, server_lon, server_lat, user_lon, user_lat, peers, src_total_bytes, time_s}`, batched every `--report-every` s | `{ok}` |
| `train` | `steps` (0 = agent default); sent once at the end of a training episode | `{ok, ...stats}` |
| `episode_end` | – | `{ok}` |

* **Never sent** in `choose`: the current flow's own `Length`, its trace `ARTT`, or the server
  recorded in the trace. `demand_bytes` is reported only in `outcomes`, after the flow ends.
* `candidates` = the trained servers of the user's service (catalogue from TRAIN rows only),
  ordered by `geo_rtt_ms`, which is the prior path RTT calibrated from TRAIN rows (median trace
  ARTT per server; regression on geographic RTT for servers with < 20 train rows).
  `reserved_mbps` = sum of the reserved slice rates of the server's active flows.
* The reply's `server_id` may be any catalogue server (Stage 1 forecasters predict a server
  label directly); `in_candidates` in the flow log records whether it was one of the candidates.
* `user_lon` / `user_lat` keep the dataset's (swapped) order used by the forecasters' features;
  ns-3 uses the true coordinates for geography.

## Runs (`orchestrator --help` lists every option)

* `--agent=baseline`: recorded server + slice rule on the recorded Length/ARTT (an **oracle
  reference**, not deployable). Any other `--agent` talks to the Python agent on `--port`.
* `--rows-file` + `--t-start/--t-end`: replay rows (role 0) in the time window; DRL training
  episodes use random 3-h windows of `replay_train.csv`, evaluation uses `replay_test.csv`.
* Output: `flow_metrics.csv` (one row per replayed row, failed flows included) and `run_info.json`.
* Seeds: `RngSeedManager::SetSeed(1); SetRun(--seed)`.

## Network models (`--net`)

Common to both: flows are the dataset's 1-s (user, server) intervals, in the dataset's direction
(Downlink = server -> UE, Uplink = UE -> server) and transport (TCP for TCP/TLS/HTTP, UDP for
UDP/QUIC/RTP...). Each flow sends exactly its `Length` bytes, paced at the slice's reserved rate
(UDP) or app-limited to it by an event-driven token bucket (TCP). Packet size: 8900 B on
jumbo-frame links (MTU 9000) in the abstract network, 1400 B in 5G-LENA (`--pkt` overrides). One-way delay is measured end-to-end from send timestamps
carried in the payload; `rtt_ms` = mean one-way delay of the data + minimum one-way delay (as the
uncongested return path). A flow fails if it delivers < `--fail-ratio` (0.9) of its bytes before
its deadline (3 x the transfer time at the slice rate + 2 s, between 5 and 120 s).

Core and transport (both models): gNB -> backhaul (`--backhaul-mbps`, delay to the UPF) -> UPF
-> N6 (`--n6-mbps`) -> Internet exchange -> per-server link (`--server-mbps`, calibrated
one-way delay = (median train ARTT - 10 ms RAN/core reference) / 2). `--upf=central` puts the
UPF in the regional core (Toronto, ~1.9 ms backhaul), `--upf=edge` is local breakout (0.25 ms).
Every hop uses strict-priority queues (PfifoFast): gaming slices (TOS 0x10) before video and
background traffic.

* **abstract** (training + full test set): each gNB site is a shared, capacity-limited cell
  (`--cell-dl-mbps` 200 / `--cell-ul-mbps` 50, `--ran-owd-ms` 4) instead of a private link per
  user; optional background load per cell (`--bg-load` = mean share of the cell used by other
  traffic: every 60 s each cell's DL/UL capacity drops by a random U(0, 2 x bg-load) share,
  capped at 90%); optional server outages
  (`--outage-mtbf-s`, `--outage-mttr-s`).
* **nr** (5G-LENA, busiest test windows): `--gnbs` sites on a hexagonal layout (`--isd` 200 m),
  3GPP TR 38.901 UMi street canyon, n78 (`--freq-ghz` 3.5, `--bandwidth-mhz` 40, `--numerology`
  1, TDD `DL|DL|DL|F|UL|...`), shadowing, fast fading regenerated every `--channel-update-ms`,
  inter-cell interference, ideal (direct-path) beamforming, OFDMA QoS scheduler
  (`--scheduler`, default `ns3::NrMacSchedulerOfdmaQos`). UEs of a dataset location cluster are
  dropped at random in the same cell; `--bg-ues` background UEs per cell with `--bg-rate-mbps`
  of DL traffic. `--ue-speed > 0` makes UEs random-walk inside their cell (no handover).
  **Every slice is a dedicated QoS flow per UE** (packet filters on the slice's port range):

  | slice | 5QI | GBR = MBR |
  |---|---|---|
  | VIDEO_1/5/10/20/40MBPS | 4 (GBR non-conversational video) | 1/5/10/20/40 Mbps |
  | GAMING_50MS | 3 (GBR real-time gaming, PDB 50 ms) | 40 Mbps |
  | GAMING_100MS | 7 (non-GBR interactive gaming, PDB 100 ms) | – |
  | GAMING_150MS | 9 (non-GBR default) | – |

  so gaming latency comes from scheduling priority / packet delay budget, not only from a
  bandwidth reservation.

## Ports (do not change without changing both sides)

Slice `s` (0..7 in config order) uses ports `20000 + 1000 s .. + 999`: the receiving sink listens
on the base port, sources use ephemeral ports (49152-65535), so the NR packet filters classify DL
packets by the UE port and UL packets by the server port.
