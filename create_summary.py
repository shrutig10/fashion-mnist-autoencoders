import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from data import load_data
import torch


RESULTS = Path("results")
FIGURES = Path("figures")


def read_run(name):
    folder = RESULTS / name
    summary = json.loads((folder / "summary.json").read_text())
    epochs = [
        json.loads(line)
        for line in (folder / "epochs.jsonl").read_text().splitlines()
    ]

    assert len(epochs) == 5, f"Expected five epochs for {name}"
    assert [row["epoch"] for row in epochs] == [1, 2, 3, 4, 5]

    return summary, epochs


def write_csv(path, rows):
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    FIGURES.mkdir(exist_ok=True)

    names = [
        f"{model}_m16_seed{seed}"
        for model in ("ae", "vae")
        for seed in (0, 1, 2)
    ] + ["vae_m2_seed0"]

    runs = {name: read_run(name) for name in names}
    rows = []

    for name, (summary, epochs) in runs.items():
        validation = summary["best_validation"]

        rows.append({
            "run": name,
            "best_epoch": summary["best_epoch"],
            "reconstruction": validation["reconstruction"],
            "kl": validation.get("kl", ""),
            "total_negative_elbo": validation.get("total", ""),
            "parameters": summary["parameter_count"],
            "run_seconds": summary["run_seconds"],
        })

    # Recalculate the baseline from training probabilities only.
    train, validation = load_data()
    probabilities = train.mean(dim=0).clamp(1e-4, 1 - 1e-4)
    baseline_nll = -(
        validation * probabilities.log()
        + (1 - validation) * torch.log1p(-probabilities)
    ).sum(dim=1).mean().item()

    rows.insert(0, {
        "run": "baseline",
        "best_epoch": "",
        "reconstruction": baseline_nll,
        "kl": "",
        "total_negative_elbo": "",
        "parameters": 784,
        "run_seconds": "",
    })
    write_csv(RESULTS / "validation_per_run.csv", rows)

    aggregate_rows = []

    for model in ("ae", "vae"):
        selected = [
            row for row in rows
            if row["run"].startswith(f"{model}_m16_seed")
        ]

        metrics = ["reconstruction", "run_seconds"]
        if model == "vae":
            metrics += ["kl", "total_negative_elbo"]

        for metric in metrics:
            values = np.array([row[metric] for row in selected])

            aggregate_rows.append({
                "model": f"{model}_m16",
                "metric": metric,
                "mean": values.mean(),
                "sample_std": values.std(ddof=1),
            })

    write_csv(RESULTS / "validation_aggregate.csv", aggregate_rows)

    # Reconstruction curves: a separate panel for each model.
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))

    for ax, model in zip(axes, ("ae", "vae")):
        for seed in (0, 1, 2):
            _, epochs = runs[f"{model}_m16_seed{seed}"]
            x = [row["epoch"] for row in epochs]
            color = f"C{seed}"

            ax.plot(
                x,
                [row["train"]["reconstruction"] for row in epochs],
                color=color,
                linestyle="--",
                label=f"Seed {seed} train",
            )
            ax.plot(
                x,
                [row["validation"]["reconstruction"] for row in epochs],
                color=color,
                label=f"Seed {seed} validation",
            )

        ax.set_title(f"{model.upper()}, M=16")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Reconstruction (nats/image)")
        ax.set_xticks([1, 2, 3, 4, 5])
        ax.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(FIGURES / "reconstruction_curves.png", dpi=200)
    plt.close(fig)

    # VAE KL and total curves for all three M=16 seeds.
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))

    for ax, metric, title in zip(
        axes, ("kl", "total"), ("KL", "Total negative ELBO")
    ):
        for seed in (0, 1, 2):
            _, epochs = runs[f"vae_m16_seed{seed}"]
            x = [row["epoch"] for row in epochs]

            for split, style in (("train", "--"), ("validation", "-")):
                ax.plot(
                    x,
                    [row[split][metric] for row in epochs],
                    color=f"C{seed}",
                    linestyle=style,
                    label=f"Seed {seed} {split}",
                )

        ax.set_title(f"VAE M=16: {title}")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Nats/image")
        ax.set_xticks([1, 2, 3, 4, 5])
        ax.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(FIGURES / "vae_objective_curves.png", dpi=200)
    plt.close(fig)

    # Include curves for the additional M=2 experiment.
    _, epochs = runs["vae_m2_seed0"]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))

    for ax, metric in zip(axes, ("reconstruction", "kl", "total")):
        for split, style in (("train", "--"), ("validation", "-")):
            ax.plot(
                [row["epoch"] for row in epochs],
                [row[split][metric] for row in epochs],
                linestyle=style,
                label=split,
            )
        ax.set_title(f"VAE M=2: {metric}")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Nats/image")
        ax.set_xticks([1, 2, 3, 4, 5])
        ax.legend()

    fig.tight_layout()
    fig.savefig(FIGURES / "vae_m2_curves.png", dpi=200)
    plt.close(fig)

    for row in aggregate_rows:
        print(
            f"{row['model']} {row['metric']}: "
            f"{row['mean']:.6f} ± {row['sample_std']:.6f}"
        )

    print("Saved two validation tables and three curve figures.")


if __name__ == "__main__":
    main()