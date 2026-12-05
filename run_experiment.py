import argparse
import json
import platform
import time
from pathlib import Path

import matplotlib
import numpy as np
import torch
import torchvision

from data import load_data
from models import Autoencoder, VariationalAutoencoder
from training import (
    evaluate_ae,
    evaluate_vae,
    make_shuffle_generator,
    make_validation_noise,
    train_ae_epoch,
    train_vae_epoch,
)


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["ae", "vae"], required=True)
    parser.add_argument("--seed", type=int, choices=[0, 1, 2], required=True)
    parser.add_argument("--latent-dim", type=int, choices=[2, 16], default=16)
    args = parser.parse_args()

    if args.latent_dim == 2 and (args.model != "vae" or args.seed != 0):
        parser.error("The M=2 experiment must be a VAE with seed 0.")

    run_name = f"{args.model}_m{args.latent_dim}_seed{args.seed}"
    run_dir = Path("results") / run_name
    checkpoint_path = Path("checkpoints") / f"{run_name}.pt"

    if run_dir.exists() or checkpoint_path.exists():
        raise FileExistsError(
            f"Outputs already exist for {run_name}. "
            "Inspect them before deliberately moving or removing them."
        )

    # Use CPU for all runs, with a fixed thread count.
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)

    train_images, val_images = load_data()
    validation_noise = make_validation_noise()

    # Reset before creating each model.
    torch.manual_seed(args.seed)

    if args.model == "ae":
        model = Autoencoder(latent_dim=args.latent_dim)
    else:
        model = VariationalAutoencoder(latent_dim=args.latent_dim)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=1e-3,
        betas=(0.9, 0.999),
        eps=1e-8,
        weight_decay=0,
    )
    shuffle_generator = make_shuffle_generator(args.seed)

    config = {
        "model": args.model,
        "seed": args.seed,
        "latent_dim": args.latent_dim,
        "epochs": 5,
        "batch_size": 128,
        "train_size": 20000,
        "validation_size": 5000,
        "split_seed": 42,
        "shuffle_seed": 20000 + args.seed,
        "validation_noise_seed": 31415,
        "validation_samples": 5,
        "binarization_threshold": 128,
        "optimizer": {
            "name": "Adam",
            "lr": 1e-3,
            "betas": [0.9, 0.999],
            "eps": 1e-8,
            "weight_decay": 0,
        },
        "kl_weight": 1,
        "parameter_count": sum(p.numel() for p in model.parameters()),
        "device": "cpu",
        "threads": torch.get_num_threads(),
        "deterministic_algorithms": True,
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "machine": platform.machine(),
            "processor": platform.processor(),
            "torch": torch.__version__,
            "torchvision": torchvision.__version__,
            "numpy": np.__version__,
            "matplotlib": matplotlib.__version__,
        },
    }

    run_dir.mkdir(parents=True)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    write_json(run_dir / "config.json", config)

    best_score = float("inf")
    best_epoch = None
    best_validation = None
    run_start = time.perf_counter()

    for epoch in range(1, 6):
        epoch_start = time.perf_counter()

        if args.model == "ae":
            train_metrics = {
                "reconstruction": train_ae_epoch(
                    model, train_images, optimizer, shuffle_generator
                )
            }
            val_metrics = {
                "reconstruction": evaluate_ae(model, val_images)
            }
            score = val_metrics["reconstruction"]
        else:
            train_metrics = train_vae_epoch(
                model, train_images, optimizer, shuffle_generator
            )
            val_metrics = evaluate_vae(
                model, val_images, validation_noise
            )
            score = val_metrics["total"]

        improved = score < best_score

        if improved:
            best_score = score
            best_epoch = epoch
            best_validation = val_metrics.copy()

            torch.save(
                {
                    "model_state": model.state_dict(),
                    "config": config,
                    "epoch": epoch,
                    "validation": val_metrics,
                },
                checkpoint_path,
            )

        record = {
            "epoch": epoch,
            "train": train_metrics,
            "validation": val_metrics,
            "selected_as_best": improved,
            "seconds": time.perf_counter() - epoch_start,
        }

        with (run_dir / "epochs.jsonl").open("a") as log:
            log.write(json.dumps(record) + "\n")

        print(
            f"{run_name} | epoch {epoch}/5 | "
            f"train={train_metrics} | validation={val_metrics} | "
            f"saved_best={improved}",
            flush=True,
        )

    summary = {
        "run": run_name,
        "best_epoch": best_epoch,
        "best_validation": best_validation,
        "parameter_count": config["parameter_count"],
        "run_seconds": time.perf_counter() - run_start,
        "timing_scope": (
            "Five epochs including training, validation, "
            "checkpoint saving, and epoch logging; excludes setup."
        ),
        "checkpoint": str(checkpoint_path),
    }
    write_json(run_dir / "summary.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()