import csv
import json
from pathlib import Path

import numpy as np
import torch

from data import load_data, load_test_data
from models import Autoencoder, VariationalAutoencoder
from training import evaluate_ae, evaluate_vae


def write_csv(path, rows):
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    per_run_path = Path("results/test_per_run.csv")
    aggregate_path = Path("results/test_aggregate.csv")

    if per_run_path.exists() or aggregate_path.exists():
        raise FileExistsError(
            "Test results already exist. Inspect the saved results "
            "rather than repeating evaluation."
        )

    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)

    train_images, _ = load_data()
    test_images = load_test_data()

    assert test_images.shape == (10000, 784)
    assert torch.all((test_images == 0) | (test_images == 1)).item()

    # Fit the baseline on training images, never test images.
    probabilities = train_images.mean(dim=0).clamp(1e-4, 1 - 1e-4)

    baseline_nll = -(
        test_images * probabilities.log()
        + (1 - test_images) * torch.log1p(-probabilities)
    ).sum(dim=1).mean().item()

    generator = torch.Generator().manual_seed(27182)
    test_noise = torch.randn(10000, 5, 16, generator=generator)

    rows = [{
        "run": "baseline",
        "selected_epoch": "",
        "reconstruction": baseline_nll,
        "kl": "",
        "total_negative_elbo": "",
        "parameters": 784,
        "training_run_seconds": "",
    }]

    for model_type in ("ae", "vae"):
        for seed in (0, 1, 2):
            name = f"{model_type}_m16_seed{seed}"

            # These are our own locally generated checkpoints.
            checkpoint = torch.load(
                Path("checkpoints") / f"{name}.pt",
                map_location="cpu",
                weights_only=False,
            )
            summary = json.loads(
                (Path("results") / name / "summary.json").read_text()
            )

            config = checkpoint["config"]
            assert config["model"] == model_type
            assert config["seed"] == seed
            assert config["latent_dim"] == 16
            assert checkpoint["epoch"] == summary["best_epoch"]

            if model_type == "ae":
                model = Autoencoder()
            else:
                model = VariationalAutoencoder()

            model.load_state_dict(checkpoint["model_state"])

            if model_type == "ae":
                metrics = {
                    "reconstruction": evaluate_ae(model, test_images)
                }
            else:
                metrics = evaluate_vae(model, test_images, test_noise)

            rows.append({
                "run": name,
                "selected_epoch": checkpoint["epoch"],
                "reconstruction": metrics["reconstruction"],
                "kl": metrics.get("kl", ""),
                "total_negative_elbo": metrics.get("total", ""),
                "parameters": summary["parameter_count"],
                "training_run_seconds": summary["run_seconds"],
            })

            print(f"{name}: {metrics}", flush=True)

    write_csv(per_run_path, rows)

    aggregates = []

    for model_type in ("ae", "vae"):
        selected = [
            row for row in rows
            if row["run"].startswith(f"{model_type}_m16_seed")
        ]

        metrics = ["reconstruction"]
        if model_type == "vae":
            metrics += ["kl", "total_negative_elbo"]

        for metric in metrics:
            values = np.array([row[metric] for row in selected])

            aggregates.append({
                "model": f"{model_type}_m16",
                "metric": metric,
                "mean": values.mean(),
                "sample_std": values.std(ddof=1),
            })

    write_csv(aggregate_path, aggregates)

    print(f"\nBaseline test NLL: {baseline_nll:.6f} nats/image")

    for row in aggregates:
        print(
            f"{row['model']} {row['metric']}: "
            f"{row['mean']:.6f} ± {row['sample_std']:.6f}"
        )

    print("Saved final test results")


if __name__ == "__main__":
    main()