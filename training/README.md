# training/: offline training and Bayesian optimisation (Stage 1 models)

## Run everything (one command)
Open **Anaconda Prompt**, then:
```
conda activate <your-env>
cd <repo>\training
python run_windows.py check          # versions, GPU, missing packages, dataset path
python run_windows.py all --smoke    # end-to-end crash test on 5% of users per service
python run_windows.py all            # the real run: split, BO, 5-seed training, ablation, summary
```
* **Resumable:** stop with Ctrl+C (or after a reboot) and run the same command again. BO continues
  from its database and finished seeds are skipped.
* **Log:** everything printed is also appended to `outputs\run_log.txt`. To watch it from another
  window or from Jupyter: `Get-Content $HOME\edge_slice_runs\outputs\run_log.txt -Wait -Tail 40` (PowerShell).
* **Sleep:** the script keeps the PC awake while it runs. The display may still turn off.
* **Failures:** a crashing model is logged in `outputs\failures.log` and the queue moves on.
* Single stages: `split`, `bo`, `train`, `ablation`, `summarize`; `--models mt_gru sdf_mtl` to limit
  models; `--trials 20` to change the BO budget (default 40).

## Where outputs go
`%USERPROFILE%\edge_slice_runs\outputs\` by default — outside the repo and outside synced folders on purpose
(syncing a live SQLite database and thousands of model files can lock or corrupt them). Set the `EDGE_SLICE_OUTPUT_DIR`
environment variable to use another folder.
* `split\` row split, scaler, server map, `split_report.json`
* `mtl\bo\` Optuna studies (`bo.sqlite3`), best parameters, trial tables
* `mtl\<model>\seed<k>\` results.json, learning curves, .keras, .onnx (SDF-MTL also conformal_*.json)
* `results\mtl_summary.csv` mean ± 95% CI over the 5 seeds

`split\` and `mtl\` are the inputs of the simulation stage (see `../simulation/README.md`).

## Models
| Group | Models |
|---|---|
| Ours (MT-EUA backbones) | mt_dnn, mt_lstm, mt_gru, mt_transformer, mt_autoformer, mt_fedformer, mt_tft |
| Our novel SOTA MTL | sdf_mtl |
| Literature SOTA (single-task) | st_lsttn, st_stft, st_tft |
| Stage 2 forecaster (used by MTL-JDDQN) | forecaster_gru2 |

The DRL agents (Pure JDDQN, MTL-JDDQN, CR-BDDQN and the literature agents) learn inside the
ns-3 loop, so they are trained on the Linux machine (`../simulation/python`).

## Loss
The MT-EUA backbones keep the authors' custom QoS loss, `custom_qos_loss` (DeepCog alpha-OMC
extended with the over-provisioning slope beta; alpha = 10, eps = 0.01, beta = 5, set in
`config.CUSTOM_LOSS`).

## New environment (only if needed)
`requirements-gpu.txt` (Python 3.10 + TensorFlow 2.10.1, native-Windows GPU) or `requirements-cpu.txt`.
