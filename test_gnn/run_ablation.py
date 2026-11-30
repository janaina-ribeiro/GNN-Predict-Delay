from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from torch_geometric.data import Data

from .dataset_builder import (
    DelayGraphDataset,
    _build_edge_index,
    _compute_topology_features,
    _infer_step_minutes,
    _resample_frame,
)
from .train_gnn import train_model


VARIANTS = {
    "A0": ("none", False),
    "A1": ("none", True),
    "A2": ("correlation", False),
    "A3": ("correlation", True),
    "A4": ("topology", False),
    "A5": ("topology", True),
    "A6": ("combined", False),
    "A7": ("combined", True),
}


class AblationDataset(Dataset):
    def __init__(self, base: DelayGraphDataset, edge_index, edge_weight, use_hops: bool):
        if base.num_node_features != 9:
            raise ValueError("Ablation requires the 5 delay + 4 hops feature layout.")
        self.base = base
        self.edge_index = edge_index
        self.edge_weight = edge_weight
        self.use_hops = use_hops

    def __len__(self):
        return len(self.base)

    def __getitem__(self, idx):
        x = self.base.features[idx]
        if not self.use_hops:
            x = x.clone()
            x[:, 5:] = 0
        return Data(
            x=x,
            y=self.base.labels[idx],
            edge_index=self.edge_index,
            edge_weight=self.edge_weight,
            timestamp=self.base.sample_timestamps[idx],
        )

    def __getattr__(self, name):
        return getattr(self.base, name)


def build_ablation_graphs(base: DelayGraphDataset, data_dir: Path, min_corr: float):
    base.root = data_dir
    frames = base._load_frames()
    frequency = int(round(np.median([
        _infer_step_minutes(frame["Timestamp"]) for frame in frames.values()
    ]))) or 5
    if frequency != base._freq_minutes:
        raise ValueError("CSV frequency differs from the cached dataset.")
    resampled = {
        link: _resample_frame(frame, frequency, None, base.column_delay)
        for link, frame in frames.items()
    }
    combined = base._combine(resampled).set_index("Timestamp")
    delay_cols = [f"delay_{link}" for link in base.links]
    target_index = pd.DatetimeIndex(base.sample_timestamps)
    positions = combined.index.get_indexer(target_index)
    if (positions < base._offset_steps).any():
        raise ValueError("Cached sample timestamps cannot be aligned with the CSVs.")
    labels = combined[delay_cols].to_numpy()
    for start in range(0, len(positions), 256):
        end = min(start + 256, len(positions))
        idx = positions[start:end]
        expected = labels[idx] > base.delay_threshold
        if not np.array_equal(expected, base.labels[start:end].numpy()):
            raise ValueError("CSV-derived labels do not match the cached labels.")
        last_delay = labels[idx - base._offset_steps].astype(np.float32)
        if not np.allclose(
            last_delay, base.features[start:end, :, 4].numpy(),
            rtol=1e-6, atol=1e-6,
        ):
            raise ValueError("CSV-derived delay features do not match the cache.")

    training = combined.loc[combined.index <= base.training_cutoff, delay_cols]
    training_frames = {
        link: frame.loc[frame["Timestamp"] <= base.training_cutoff]
        for link, frame in frames.items()
    }
    topology = _compute_topology_features(training_frames)
    similarities = base._compute_path_similarity_matrix(training_frames)
    reconstructed, weights = _build_edge_index(
        training, min_corr, topology, similarities, alpha=1 - base.topology_weight
    )
    if not torch.equal(reconstructed, base.edge_index) or not torch.allclose(
        weights, base.edge_weight, rtol=1e-6, atol=1e-6
    ):
        raise ValueError(
            "Reconstructed combined graph differs from cache. Check the original "
            "CSVs, code version and --min-corr; do not compare these variants."
        )
    base.topo_features = topology
    correlation = _build_edge_index(
        training, min_corr, alpha=1.0, fallback_complete=False
    )
    topo_graph = _build_edge_index(
        training, min_corr, topology, similarities, alpha=0.0, fallback_complete=False
    )
    if correlation[0].shape[1] == 0 or topo_graph[0].shape[1] == 0:
        raise ValueError("An ablation graph has no edges; inspect the cutoff and data.")
    return {
        "none": (torch.empty((2, 0), dtype=torch.long), torch.empty(0)),
        "correlation": correlation,
        "topology": topo_graph,
        "combined": (base.edge_index, base.edge_weight),
    }


def run(args):
    base = DelayGraphDataset.load_joblib(args.dataset_joblib)
    with args.study_json.open(encoding="utf-8") as file:
        study = json.load(file)
    config = study["base_config"]
    if (
        config["horizon_minutes"] != base.horizon_minutes
        or config["window_size"] != base._window_size
        or config["train_ratio"] != base.train_ratio
        or config["val_ratio"] != base.val_ratio
        or config["min_corr"] != args.min_corr
    ):
        raise ValueError("Study configuration does not match the cache or --min-corr.")
    params = study["best_params"]
    required = (
        "hidden_channels", "num_layers", "dropout", "lr", "weight_decay",
        "batch_size", "label_smoothing", "sample_weight_alpha",
        "max_grad_norm", "scheduler",
    )
    missing = [key for key in required if key not in params]
    if missing:
        raise ValueError(f"Study is missing best parameters: {missing}")

    graphs = build_ablation_graphs(base, args.data_dir, args.min_corr)
    print("Graph edge counts:", {key: value[0].shape[1] for key, value in graphs.items()})
    for variant in args.variants:
        graph_name, use_hops = VARIANTS[variant]
        edge_index, edge_weight = graphs[graph_name]
        data = AblationDataset(base, edge_index, edge_weight, use_hops)
        for seed in args.seeds:
            out = args.output_dir / variant / f"seed_{seed}"
            model_path = out / "model.pt"
            if model_path.exists() or model_path.with_suffix(".joblib").exists():
                raise FileExistsError(f"Results already exist at {out}; choose a new output directory.")
            out.mkdir(parents=True, exist_ok=True)
            settings = {
                "dataset_joblib": str(args.dataset_joblib),
                "study_json": str(args.study_json),
                "data_dir": str(args.data_dir),
                "variant": variant,
                "graph": graph_name,
                "use_hops": use_hops,
                "edge_count": edge_index.shape[1],
                "seed": seed,
                "evaluate_test": args.evaluate_test,
                "best_params": params,
            }
            with (out / "config.json").open("w", encoding="utf-8") as file:
                json.dump(settings, file, indent=2)
            training = argparse.Namespace(
                **params,
                dataset_joblib=args.dataset_joblib,
                train_ratio=base.train_ratio,
                val_ratio=base.val_ratio,
                horizon_minutes=base.horizon_minutes,
                window_size=base._window_size,
                min_corr=args.min_corr,
                device=args.device,
                seed=seed,
                epochs=args.epochs,
                patience=args.patience,
                evaluate_test=args.evaluate_test,
                model_path=model_path,
                ablation_variant=variant,
            )
            print(f"\nTraining {variant}, seed {seed}, edges {edge_index.shape[1]}")
            artifact = train_model(training, dataset=data)
            metadata = artifact["metadata"]
            result = {
                **settings,
                "effective_horizon_minutes": base.effective_horizon_minutes,
                "best_epoch": metadata["best_epoch"],
                "validation": metadata["training_history"][metadata["best_epoch"] - 1]["val"],
                "test": metadata["test_metrics"],
            }
            with (out / "metrics.json").open("w", encoding="utf-8") as file:
                json.dump(result, file, indent=2)


def main():
    parser = argparse.ArgumentParser(description="Controlled GraphSAGE A0-A7 ablation")
    parser.add_argument("--dataset-joblib", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--study-json", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--variants", nargs="+", choices=list(VARIANTS), default=list(VARIANTS))
    parser.add_argument("--seeds", nargs="+", type=int, default=[42])
    parser.add_argument("--min-corr", type=float, default=0.3)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--evaluate-test", action="store_true")
    args = parser.parse_args()
    if args.epochs < 1 or args.patience < 0:
        parser.error("--epochs must be positive and --patience must be nonnegative")
    run(args)


if __name__ == "__main__":
    main()
