# GNN-Predict-Delay

Experiments for forecasting high-delay network links from delay and traceroute
measurements. The supported model comparison is **GraphSAGE vs. LSTM**.

## Project layout

- `test_gnn/test_gnn/dataset_organization/`: align raw delay and traceroute CSV files.
- `test_gnn/dataset_builder.py`: build graph samples for GraphSAGE.
- `test_gnn/dataset_builder_lstm.py`: build temporal sequences for LSTM.
- `test_gnn/train_gnn.py`, `test_gnn/train_lstm.py`: model training and
  chronological train/validation/test evaluation.
- `test_gnn/hyperparameter_optimizer.py`,
  `test_gnn/hyperparameter_optimizer_lstm.py`: Optuna searches.
- `test_gnn/run_optimization.py`,
  `test_gnn/run_optimization_lstm.py`: run the configured horizon/seed protocol.
- `results_artifacts/`: generated datasets, Optuna studies, checkpoints, and
  run configurations. Keep this directory out of version control.

## Install

```powershell
python -m pip install -r requirements.txt
```

## Prepare training CSVs

Pass the locations of the raw datasets explicitly; no personal machine paths
are embedded in the preparation scripts.

```powershell
python -m test_gnn.test_gnn.dataset_organization.dataset_organization_train `
  --delay-dir "D:\data\delay" `
  --trace-dir "D:\data\traceroute" `
  --output-dir datasets_generated
```

The CSVs are expected to contain delay and traceroute data in the format used
by the source datasets. The model scripts default to the delay column
`Atraso`; change it with `--column-delay` when your CSVs use a different name.

## Run the experiments

Both runners use the same defaults: 85th-percentile delay threshold calculated
from the training period, chronological 70%/15%/15% train/validation/test
splits, and horizons of 3, 10, and 30 minutes.

```powershell
python -m test_gnn.run_optimization `
  --data-dir datasets_generated `
  --horizons 3 10 30 `
  --seeds 42 43 44

python -m test_gnn.run_optimization_lstm `
  --data-dir datasets_generated `
  --horizons 3 10 30 `
  --seeds 42 43 44
```

Use `--n-trials`, `--timeout`, and `--epochs` to control runtime. For example,
`--n-trials 1 --timeout 120 --epochs 2 --limit-samples 300` is useful for a
small smoke run. Optuna selects trials using validation F1-macro; the test
split is evaluated only once after the best parameters are selected.

For an optional search near the reported GraphSAGE configuration, add
`--search-profile near-reference` to the GraphSAGE runner. Its first trial uses
256 hidden channels, 4 layers, dropout 0.2, learning rate 0.001951, batch size
32, label smoothing 0.05, sample weighting 1.5, gradient norm 0.5, and no
scheduler. It uses a provisional weight decay of 0.0001, not the table's
3.335026, whose value conflicts with the original search range. Confirm the
original value before claiming a reproduction. Later trials search nearby
settings while weight decay uses the standard range. The default `standard`
profile remains available. Use a separate output directory for each profile:
studies can resume, and existing studies do not enqueue the reference again.

Each run writes a `config.json`, SQLite Optuna study, JSON study summary, and
final model under `results_artifacts/experiments/<model>/horizon_<n>min/seed_<n>/`.
The checkpoint records the threshold, split cutoff, requested horizon, and
effective horizon.

### Horizon resolution

The prediction horizon is rounded **up** to the first available observation
at or after the requested number of minutes. For example, with five-minute
measurements, a requested horizon of 3 minutes is evaluated as 5 minutes;
10- and 30-minute horizons remain exact. Check `effective_horizon_minutes` in
the run configuration/model metadata before interpreting results.

## Build LSTM dataset caches (optional)

```powershell
python -m test_gnn.build_dataset_lstm `
  --data-dir datasets_generated `
  --horizons 3 10 30 `
  --output-dir results_artifacts/datasets/lstm
```

Caches from an older protocol are rejected; rebuild them before training.

## GraphSAGE ablation

The `test_gnn.run_ablation` module runs A0-A7 using one existing graph cache
and fixed hyperparameters from a GraphSAGE Optuna study summary. It reads the
original delay/traceroute CSVs to reconstruct the training-only correlation
and topology graphs and verifies the reconstructed combined graph, labels and
last-delay features against the cache before training. Use the same CSVs and
code version as the original dataset; legacy caches do not contain the
separate graphs. The original cache is not modified.

| Variant | Edges | Node inputs |
|---|---|---|
| A0 | none | delay |
| A1 | none | delay + hops |
| A2 | correlation | delay |
| A3 | correlation | delay + hops |
| A4 | topology | delay |
| A5 | topology | delay + hops |
| A6 | correlation + topology | delay |
| A7 | correlation + topology | delay + hops |

Delay-only variants mask the four hop features while retaining all nine input
channels. With no edges, GraphSAGE still applies its own-node transform and
neighbor-layer bias. Graph variants use the original edge cutoff; consequently
their edge counts can differ. The current model does not use edge weights.
The correlation graph uses absolute Spearman correlation, and the topology
graph uses the existing hop statistics and unordered-path similarity.

```powershell
python -m test_gnn.run_ablation `
  --dataset-joblib "CAMINHO_DO_CACHE_GNN.joblib" `
  --data-dir "CAMINHO_DOS_CSVS_ORIGINAIS" `
  --study-json "CAMINHO_DO_ESTUDO_GNN.json" `
  --output-dir "results_artifacts/ablation_h30" `
  --seeds 42 43 44 --epochs 20 --device cuda
```

By default only validation is evaluated. `--evaluate-test` explicitly enables
test evaluation; freeze the comparison before doing so. Each variant/seed
writes `config.json`, `metrics.json` and model checkpoints. Existing checkpoints
are not overwritten. Use a fresh output directory for another run.
`predict_delay` does not support ablation checkpoints. The cache's pointwise
labels are not onset-of-event labels. Temporal alignment and imputation need
auditing before making operational anticipation claims.

## Predict with a trained model

GraphSAGE prediction uses the model's saved threshold and training graph:

```powershell
python -m test_gnn.test_gnn.dataset_organization.dataset_organization_predict `
  --delay-dir "D:\data\delay_2024" `
  --trace-dir "D:\data\traceroute_2024" `
  --output-dir datasets_generated_prediction

python -m test_gnn.predict_delay `
  --model-path "CAMINHO_DO_MODELO_GRAPHSAGE.pt" `
  --data-dir datasets_generated_prediction `
  --output-path results_artifacts\predictions\graphsage_30min.csv
```

LSTM test evaluation uses the held-out chronological test portion of a
protocol-compatible cache:

```powershell
python -m test_gnn.predict_lstm `
  --model-path "CAMINHO_DO_MODELO_LSTM.pt" `
  --dataset-joblib "CAMINHO_DO_CACHE_COMPATIVEL.joblib" `
  --output-path results_artifacts\predictions\lstm_metrics.json
```

## Dataset

The local `datasets_generated` directory contains 650 CSV files combining RNP
delay and traceroute measurements collected through the perfSONAR API. Each
file represents a source-destination pair and follows the naming pattern
`dataset_<pair>_links_hops.csv`. This generated directory is ignored by Git.

The files contain the traceroute timestamp (`Timestamp`), matched delay
timestamp (`Data`), delay in milliseconds (`Atraso`), hop count (`Num_Hops`),
and observed IP paths and hostnames. The preparation script matches the nearest
delay measurement within 80 minutes; the match can be later than the
traceroute or missing. These CSVs are used to construct GraphSAGE graph samples
and LSTM sequences for high-delay classification.

The inspected files contain timestamps from 2024. A 2023 delay and traceroute
collection is listed on [IEEE DataPort](https://ieee-dataport.org/documents/datasets-delay-traceroute-2024),
but its relationship to the generated 2024 files has not been confirmed.
