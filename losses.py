from torch.nn import functional as F


def reconstruction_loss(logits, targets):
    pixel_losses = F.binary_cross_entropy_with_logits(
        logits,
        targets,
        reduction="none",
    )

    image_losses = pixel_losses.sum(dim=1)
    return image_losses.mean()

def kl_loss(mu, logvar):
    coordinate_losses = 0.5 * (
        mu.square() + logvar.exp() - 1 - logvar
    )

    image_losses = coordinate_losses.sum(dim=1)
    return image_losses.mean()

def vae_loss(logits, targets, mu, logvar):
    reconstruction = reconstruction_loss(logits, targets)
    kl = kl_loss(mu, logvar)
    total = reconstruction + kl

    return total, reconstruction, kl