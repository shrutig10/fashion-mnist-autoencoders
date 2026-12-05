from torchvision.datasets import FashionMNIST
import numpy as np
import torch
import matplotlib.pyplot as plt

def load_data():
    """Get the FashionMNIST dataset, randomly get training and validation images, and prepare them for training."""
    dataset = FashionMNIST(
        root="data",
        train=True,
        download=True,
    )

    raw_images = dataset.data

    rng = np.random.default_rng(42)
    indices = rng.permutation(60000)

    train_raw = raw_images[indices[:20000]]
    val_raw = raw_images[indices[20000:25000]]

    train_images = (train_raw >= 128).to(torch.float32).flatten(start_dim=1)
    val_images = (val_raw >= 128).to(torch.float32).flatten(start_dim=1)

    return train_images, val_images

def main():
    train_images, val_images = load_data()

    print("Prepared training shape:", train_images.shape)
    print("Prepared validation shape:", val_images.shape)
    print("Training pixel values:", torch.unique(train_images))
    print("Validation pixel values:", torch.unique(val_images))

    # Use a baseline model (average of training images) 
    baseline_probs = train_images.mean(dim=0)
    baseline_probs = baseline_probs.clamp(min=1e-4, max=1 - 1e-4)

    print("Baseline shape:", baseline_probs.shape)
    print("Baseline minimum:", baseline_probs.min().item())
    print("Baseline maximum:", baseline_probs.max().item())

    # Calculate negative log likelihood of the baseline model on the validation set
    pixel_nll = -(
        val_images * torch.log(baseline_probs)
        + (1 - val_images) * torch.log1p(-baseline_probs)
    )

    image_nll = pixel_nll.sum(dim=1)
    average_nll = image_nll.mean()

    print("Pixel NLL shape:", pixel_nll.shape)
    print("Image NLL shape:", image_nll.shape)
    print("Baseline validation NLL:", average_nll.item(), "nats/image")

    # Show the baseline model as an image
    plt.imshow(
        baseline_probs.reshape(28, 28).numpy(),
        cmap="gray",
        vmin=0,
        vmax=1,
    )
    plt.title("Baseline pixel probabilities")
    plt.axis("off")
    plt.colorbar(label="Probability pixel is on")
    plt.tight_layout()
    plt.savefig("baseline_probs.png", dpi=150)
    plt.show()

def load_test_data():
    dataset = FashionMNIST(
        root="data",
        train=False,
        download=True,
    )

    return (
        (dataset.data >= 128)
        .to(torch.float32)
        .flatten(start_dim=1)
    )


if __name__ == "__main__":
    main()