from pathlib import Path

import matplotlib.pyplot as plt
import torch

from data import load_data
from models import Autoencoder, VariationalAutoencoder


FIGURES = Path("figures")


def load_model(model_type, latent_dim):
    name = f"{model_type}_m{latent_dim}_seed0"

    # Load only our own locally generated checkpoints.
    checkpoint = torch.load(
        Path("checkpoints") / f"{name}.pt",
        map_location="cpu",
        weights_only=False,
    )

    if model_type == "ae":
        model = Autoencoder(latent_dim=latent_dim)
    else:
        model = VariationalAutoencoder(latent_dim=latent_dim)

    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    print(f"Loaded {name}, selected epoch {checkpoint['epoch']}")
    return model


def show_image(ax, pixels):
    ax.imshow(
        pixels.reshape(28, 28).numpy(),
        cmap="gray",
        vmin=0,
        vmax=1,
        interpolation="nearest",
    )
    ax.set_xticks([])
    ax.set_yticks([])

    for spine in ax.spines.values():
        spine.set_visible(False)


def save_grid(images, path, title):
    fig, axes = plt.subplots(8, 8, figsize=(8, 8))

    for ax, image in zip(axes.flat, images):
        show_image(ax, image)

    fig.suptitle(title)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main():
    FIGURES.mkdir(exist_ok=True)
    _, validation = load_data()

    ae = load_model("ae", 16)
    vae = load_model("vae", 16)
    vae_2d = load_model("vae", 2)

    with torch.no_grad():
        # A: first 16 validation images, in their existing order.
        originals = validation[:16]
        ae_probabilities = torch.sigmoid(ae(originals))

        mu, _ = vae.encode(originals)
        vae_probabilities = torch.sigmoid(vae.decode(mu))

        fig, axes = plt.subplots(3, 16, figsize=(16, 3.8))

        for row, (label, images) in enumerate((
            ("Original", originals),
            ("AE", ae_probabilities),
            ("VAE: decode μ", vae_probabilities),
        )):
            for column, image in enumerate(images):
                show_image(axes[row, column], image)

            axes[row, 0].set_ylabel(label, fontsize=9)

        fig.suptitle("First 16 validation images — seed-0 models")
        fig.tight_layout(rect=(0, 0, 1, 0.93))
        fig.savefig(FIGURES / "reconstruction_comparison.png", dpi=200)
        plt.close(fig)

        # B: z1 increases left to right; z2 increases bottom to top.
        coordinates = torch.linspace(-2, 2, 9)
        codes = torch.tensor([
            [z1.item(), z2.item()]
            for z2 in coordinates.flip(0)
            for z1 in coordinates
        ])
        grid_probabilities = torch.sigmoid(vae_2d.decode(codes))

        fig, axes = plt.subplots(9, 9, figsize=(9, 9))

        for row in range(9):
            for column in range(9):
                show_image(
                    axes[row, column],
                    grid_probabilities[row * 9 + column],
                )

                if row == 8:
                    axes[row, column].set_xlabel(
                        f"{coordinates[column].item():.1f}"
                    )

                if column == 0:
                    axes[row, column].set_ylabel(
                        f"{coordinates[8 - row].item():.1f}",
                        rotation=0,
                        labelpad=15,
                    )

        fig.suptitle("VAE M=2: decoded latent grid")
        fig.supxlabel("Latent coordinate z₁")
        fig.supylabel("Latent coordinate z₂")
        fig.tight_layout(rect=(0.03, 0.03, 1, 0.96))
        fig.savefig(FIGURES / "latent_grid_m2.png", dpi=200)
        plt.close(fig)

        # C: exactly 64 prior codes, without selecting examples.
        code_generator = torch.Generator().manual_seed(123)
        codes = torch.randn(64, 16, generator=code_generator)
        probabilities = torch.sigmoid(vae.decode(codes))

        pixel_generator = torch.Generator().manual_seed(124)
        binary_images = torch.bernoulli(
            probabilities,
            generator=pixel_generator,
        )

        save_grid(
            probabilities,
            FIGURES / "generated_probabilities.png",
            "VAE M=16: 64 prior samples — pixel probabilities",
        )
        save_grid(
            binary_images,
            FIGURES / "generated_binary.png",
            "VAE M=16: corresponding sampled binary images",
        )

    print("Saved all four required image-experiment figures.")


if __name__ == "__main__":
    main()