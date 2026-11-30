from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from .hyperparameter_optimizer import HyperparameterOptimizer
from .experiment_protocol import PROTOCOL_VERSION


def run_protocol(args: argparse.Namespace) -> None:
    if args.dataset_joblib is not None and (
        len(args.horizons) != 1 or len(args.seeds) != 1
    ):
        raise ValueError(
            "--dataset-joblib can be used for only one horizon and one seed."
        )

    for horizon in args.horizons:
        for seed in args.seeds:
            run_dir = args.output_dir / f"horizon_{horizon}min" / f"seed_{seed}"
            run_dir.mkdir(parents=True, exist_ok=True)
            study_name = f"graphsage_h{horizon}_seed{seed}"
            if args.search_profile != "standard":
                study_name += f"_{args.search_profile}"
            dataset_joblib = args.dataset_joblib
            base_args = argparse.Namespace(
                data_dir=args.data_dir,
                links=args.links,
                window_size=args.window_size,
                horizon_minutes=horizon,
                min_corr=args.min_corr,
                delay_threshold=args.delay_threshold,
                delay_percentile=85.0,
                column_delay=args.column_delay,
                limit_samples=args.limit_samples,
                dataset_joblib=dataset_joblib,
                train_ratio=args.train_ratio,
                val_ratio=args.val_ratio,
                epochs=args.epochs,
                device=args.device,
                seed=seed,
                hidden_channels=64,
                num_layers=2,
                dropout=0.2,
                lr=1e-3,
                weight_decay=1e-4,
                batch_size=16,
                label_smoothing=0.1,
                sample_weight_alpha=2.0,
                max_grad_norm=1.0,
                scheduler="plateau",
                scheduler_factor=0.5,
                scheduler_patience=5,
                scheduler_t0=10,
                patience=10,
                model_path=run_dir / "trial_model.pt",
            )
            config = {
                key: str(value) if isinstance(value, Path) else value
                for key, value in vars(base_args).items()
            }
            config.update(
                {
                    "model": "graphsage",
                    "n_trials": args.n_trials,
                    "timeout": args.timeout,
                    "study_name": study_name,
                    "search_profile": args.search_profile,
                    "protocol_version": PROTOCOL_VERSION,
                }
            )
            with (run_dir / "config.json").open("w", encoding="utf-8") as file:
                json.dump(config, file, indent=2)

            optimizer = HyperparameterOptimizer(
                base_args=base_args,
                n_trials=args.n_trials,
                timeout=args.timeout,
                study_name=study_name,
                metric="val_f1_macro",
                sampler_seed=seed,
                search_profile=args.search_profile,
            )
            best_params, best_value = optimizer.optimize()
            study_path = optimizer.save_study()
            model_path = optimizer.train_best_model()
            print(
                f"GraphSAGE horizon={horizon} seed={seed}: "
                f"best validation F1-macro={best_value:.4f}; "
                f"parameters={best_params}; model={model_path}; study={study_path}"
            )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Optimize GraphSAGE for chronological delay-prediction experiments."
    )
    parser.add_argument("--data-dir", type=Path, default=Path("datasets_generated"))
    parser.add_argument("--output-dir", type=Path, default=Path("results_artifacts/experiments/graphsage"))
    parser.add_argument("--links", nargs="*", default=None)
    parser.add_argument("--horizons", nargs="+", type=int, default=[3, 10, 30])
    parser.add_argument("--seeds", nargs="+", type=int, default=[42])
    parser.add_argument("--window-size", type=int, default=6)
    parser.add_argument("--min-corr", type=float, default=0.3)
    parser.add_argument("--delay-threshold", type=float, default=None)
    parser.add_argument("--column-delay", type=str, default="Atraso")
    parser.add_argument("--limit-samples", type=int, default=None)
    parser.add_argument("--train-ratio", type=float, default=0.7)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--n-trials", type=int, default=15)
    parser.add_argument(
        "--search-profile",
        choices=["standard", "near-reference"],
        default="standard",
        help="Optuna search space; near-reference starts with the paper-inspired configuration.",
    )
    parser.add_argument("--timeout", type=int, default=14400)
    parser.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    parser.add_argument(
        "--dataset-joblib",
        type=Path,
        default=None,
        help="Current-protocol prebuilt GraphSAGE dataset; only one horizon/seed.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    run_protocol(parse_args())
