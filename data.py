from torchvision.datasets import FashionMNIST
import numpy as np
import torch
import matplotlib.pyplot as plt

def main():

    # Download the FashionMNIST dataset and print basic info
    dataset = FashionMNIST(
        root="data",
        train=True,
        download=True,
    )

    raw_images = dataset.data

    print("Shape:", raw_images.shape)
    print("Data type:", raw_images.dtype)
    print("Minimum pixel:", raw_images.min().item())
    print("Maximum pixel:", raw_images.max().item())


    # Select 20,000 random images for training and 5,000 for validation
    rng = np.random.default_rng(42)
    indices = rng.permutation(60000)

    train_indices = indices[:20000]
    val_indices = indices[20000:25000]

    train_raw = raw_images[train_indices]
    val_raw = raw_images[val_indices]

    print("Training shape:", train_raw.shape)
    print("Validation shape:", val_raw.shape)
    print("Overlapping indices:", np.intersect1d(train_indices, val_indices).size)

    # Turn pixel into 0 or 1 (threshold at 128) and flatten the images starting at dim1 so number of images stays the same
    train_images = (train_raw >= 128).to(torch.float32).flatten(start_dim=1)
    val_images = (val_raw >= 128).to(torch.float32).flatten(start_dim=1)

    print("Prepared training shape:", train_images.shape)
    print("Prepared validation shape:", val_images.shape)
    print("Prepared data type:", train_images.dtype)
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


if __name__ == "__main__":
    main()