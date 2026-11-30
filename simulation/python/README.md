# Linux Python: agents, replay files, runs and evaluation (Ubuntu VM)
`setup_vm.sh` (one folder up) copies this folder to `<ns-3>/edge_slice/` and the Windows outputs to
`edge_slice/artifacts/` (`split/`, `mtl/`). Activate the venv first: `source ~/edge-slice-venv/bin/activate`.
```
cd ~/ns-3-edge-slice/edge_slice
python3 run_linux.py check        # everything in place?
python3 run_linux.py prep         # outputs/replay/* (replay rows, servers, users, NR windows)
python3 run_linux.py smoke        # a few thousand rows end to end (abstract + nr)
python3 run_linux.py run --jobs 4            # all methods x seeds, abstract scenarios
python3 run_linux.py run --nr-only --jobs 2  # 5G-LENA windows (config.NR_METHODS x NR_SEEDS)
python3 run_linux.py evaluate     # outputs/results/
```
Evaluation scenarios (all on the same test rows within a scenario): `abstract`, `upf_edge`,
`dynamic` (background load + server outages), `scale_x2`, `scale_x4` (users cloned), and
`nr_w1..w3` (5G-LENA, busiest 10-min test windows).

Results in `outputs/results/`: `ns3_summary_<scenario>.csv` (mean + 95% CI over seeds, three
pricing scenarios, savings vs the baseline), `validation_<scenario>.csv` (simulated vs measured
RTT per service, baseline), `convergence.csv/.png` (training curves). Logs: agents in
`outputs/drl/<method>/seed<k>/` (`episodes.jsonl`, `agent.log`), ns-3 in
`outputs/ns3/<scenario>/<method>/seed<k>/ns3.log`; failed jobs in `outputs/failures.log`.

Methods: `baseline` (oracle reference), Stage 1 forecasters (`mt_*`, `mt_*_st`, `st_*`; ONNX),
heuristics (`heur_*`), SOTA agents (`ucb`, `dsam`, `cmma_ddqn`), ours (`pure_jddqn`, `mtl_jddqn`,
`cr_bddqn` + 2 ablations). Budget knobs in `config.py`: `TRAIN_EPISODES`, `TRAIN_WINDOW_HOURS`,
`NR_METHODS`, `NR_SEEDS`, `NR_WINDOWS`, `NR_ARGS`, `DYNAMIC_ARGS`.
