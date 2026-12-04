from torch.nn import functional as F


def reconstruction_loss(logits, targets):
    pixel_losses = F.binary_cross_entropy_with_logits(
        logits,
        targets,
        reduction="none",
    )

    image_losses = pixel_losses.sum(dim=1)
    return image_losses.mean()