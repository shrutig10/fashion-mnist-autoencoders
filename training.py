import torch
from losses import reconstruction_loss, kl_loss, vae_loss

def make_shuffle_generator(seed):
    return torch.Generator().manual_seed(20000 + seed)


def training_batches(images, generator, batch_size=128):
    order = torch.randperm(len(images), generator=generator)

    for start in range(0, len(images), batch_size):
        batch_indices = order[start:start + batch_size]
        yield images[batch_indices]

def train_ae_epoch(model, images, optimizer, shuffle_generator):
    model.train()
    loss_sum = 0.0
    image_count = 0

    for x in training_batches(images, shuffle_generator):
        optimizer.zero_grad(set_to_none=True)

        logits = model(x)
        loss = reconstruction_loss(logits, x)

        assert torch.isfinite(logits).all().item(), "Non-finite logits"
        assert torch.isfinite(loss).item(), "Non-finite loss"

        loss.backward()

        for name, parameter in model.named_parameters():
            assert parameter.grad is not None, f"No gradient for {name}"
            assert torch.isfinite(parameter.grad).all().item(), (
                f"Non-finite gradient for {name}"
            )

        optimizer.step()

        loss_sum += loss.item() * len(x)
        image_count += len(x)

    return loss_sum / image_count

def evaluate_ae(model, images, batch_size=128):
    model.eval()
    loss_sum = 0.0
    image_count = 0

    with torch.no_grad():
        for start in range(0, len(images), batch_size):
            x = images[start:start + batch_size]

            logits = model(x)
            loss = reconstruction_loss(logits, x)

            assert torch.isfinite(logits).all().item(), "Non-finite logits"
            assert torch.isfinite(loss).item(), "Non-finite loss"

            loss_sum += loss.item() * len(x)
            image_count += len(x)

    return loss_sum / image_count

def train_vae_epoch(model, images, optimizer, shuffle_generator):
    model.train()
    sums = {"reconstruction": 0.0, "kl": 0.0, "total": 0.0}
    image_count = 0

    for x in training_batches(images, shuffle_generator):
        optimizer.zero_grad(set_to_none=True)

        logits, mu, logvar = model(x)
        total, reconstruction, kl = vae_loss(logits, x, mu, logvar)

        for value in (logits, mu, logvar, total, reconstruction, kl):
            assert torch.isfinite(value).all().item(), (
                "Non-finite VAE output or loss"
            )

        total.backward()

        for name, parameter in model.named_parameters():
            assert parameter.grad is not None, f"No gradient for {name}"
            assert torch.isfinite(parameter.grad).all().item(), (
                f"Non-finite gradient for {name}"
            )

        optimizer.step()

        sums["reconstruction"] += reconstruction.item() * len(x)
        sums["kl"] += kl.item() * len(x)
        sums["total"] += total.item() * len(x)
        image_count += len(x)

    return {name: value / image_count for name, value in sums.items()}

def make_validation_noise():
    generator = torch.Generator().manual_seed(31415)
    return torch.randn(5000, 5, 16, generator=generator)

def evaluate_vae(model, images, noise, batch_size=128):
    model.eval()
    sums = {"reconstruction": 0.0, "kl": 0.0, "total": 0.0}
    image_count = 0

    assert noise.shape[:2] == (len(images), 5)

    with torch.no_grad():
        for start in range(0, len(images), batch_size):
            x = images[start:start + batch_size]
            mu, logvar = model.encode(x)

            batch_noise = noise[start:start + len(x), :, :mu.shape[1]]
            assert batch_noise.shape == (len(x), 5, mu.shape[1])

            reconstruction = x.new_zeros(())

            for k in range(5):
                z = model.reparameterize(mu, logvar, batch_noise[:, k, :])
                logits = model.decode(z)

                assert torch.isfinite(logits).all().item(), (
                    "Non-finite validation logits"
                )

                reconstruction += reconstruction_loss(logits, x) / 5

            kl = kl_loss(mu, logvar)
            total = reconstruction + kl

            for name, value in (
                ("reconstruction", reconstruction),
                ("kl", kl),
                ("total", total),
            ):
                assert torch.isfinite(value).item(), (
                    f"Non-finite validation {name}"
                )
                sums[name] += value.item() * len(x)

            image_count += len(x)

    return {name: value / image_count for name, value in sums.items()}