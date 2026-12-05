import torch

from data import load_data
from models import Autoencoder, VariationalAutoencoder

from losses import kl_loss, reconstruction_loss, vae_loss
from training import make_shuffle_generator, training_batches


def check_data_and_shapes():
    train_images, val_images = load_data()

    assert train_images.shape == (20000, 784)
    assert val_images.shape == (5000, 784)

    for images in (train_images, val_images):
        assert torch.all((images == 0) | (images == 1)).item(), (
            "Images must contain only 0 and 1"
        )

    x = train_images[:4]

    ae = Autoencoder()
    ae_codes = ae.encode(x)
    ae_logits = ae(x)

    assert ae_codes.shape == (4, 16)
    assert ae_logits.shape == (4, 784)

    vae = VariationalAutoencoder()
    mu, logvar = vae.encode(x)
    z = vae.reparameterize(mu, logvar)
    vae_logits = vae.decode(z)

    assert mu.shape == (4, 16)
    assert logvar.shape == (4, 16)
    assert z.shape == (4, 16)
    assert vae_logits.shape == (4, 784)

    print("PASS: binary data and model shapes")

def check_kl_and_sampling():
    zeros = torch.zeros(1, 2, dtype=torch.float64)

    torch.testing.assert_close(
        kl_loss(zeros, zeros),
        torch.tensor(0.0, dtype=torch.float64),
        rtol=0,
        atol=1e-6,  # maximum allowed difference
    )

    mu = torch.tensor([[1.0, 0.0]], dtype=torch.float64)
    logvar = torch.log(
        torch.tensor([[0.25, 1.0]], dtype=torch.float64)
    )

    torch.testing.assert_close(
        kl_loss(mu, logvar),
        torch.tensor(0.81814718, dtype=torch.float64),
        rtol=0,
        atol=1e-6,
    )

    vae = VariationalAutoencoder()
    eps = torch.tensor([[-1.0, 0.5]], dtype=torch.float64)

    torch.testing.assert_close(
        vae.reparameterize(mu, logvar, eps),
        torch.tensor([[0.5, 0.5]], dtype=torch.float64),
        rtol=0,
        atol=1e-6,
    )

    torch.testing.assert_close(
        vae.reparameterize(mu, logvar, torch.zeros_like(mu)),
        mu,
        rtol=0,
        atol=1e-6,
    )

    print("PASS: KL values and reparameterized sampling")

# Need to check that the reconstruction loss gradients reach both encoder heads (separate from checking KL). 
# If they don't, then the KL loss will not be able to train the encoder.
def check_reconstruction_gradients():
    torch.manual_seed(0)

    train_images, _ = load_data()
    x = train_images[:32]

    vae = VariationalAutoencoder()
    vae.zero_grad(set_to_none=True)

    logits, mu, logvar = vae(x)
    reconstruction = reconstruction_loss(logits, x)
    reconstruction.backward()

    for name, layer in (
        ("mean", vae.mean_layer),
        ("log variance", vae.logvar_layer),
    ):
        grad = layer.weight.grad

        assert grad is not None, f"{name} head received no gradient"
        assert torch.isfinite(grad).all().item(), (
            f"{name} head has NaN or Inf gradients"
        )
        assert grad.abs().sum().item() > 0, (
            f"{name} head has only zero gradients"
        )

        print(f"{name} head gradient norm: {grad.norm().item():.6f}")

    print("PASS: reconstruction gradients reach both encoder heads")

def check_finite_values():
    torch.manual_seed(0)

    train_images, _ = load_data()
    x = train_images[:32]

    for model in (Autoencoder(), VariationalAutoencoder()):
        model.zero_grad(set_to_none=True)

        if isinstance(model, VariationalAutoencoder):
            logits, mu, logvar = model(x)
            total, reconstruction, kl = vae_loss(logits, x, mu, logvar)
            values = (logits, mu, logvar, total, reconstruction, kl)
        else:
            logits = model(x)
            total = reconstruction_loss(logits, x)
            values = (logits, total)

        for value in values:
            assert torch.isfinite(value).all().item(), (
                "An output or loss contains NaN or Inf"
            )

        total.backward()

        for name, parameter in model.named_parameters():
            assert parameter.grad is not None, f"No gradient for {name}"
            assert torch.isfinite(parameter.grad).all().item(), (
                f"NaN or Inf gradient for {name}"
            )

        print(f"PASS: finite outputs, losses, and gradients for {type(model).__name__}")

def check_ae_overfit():
    torch.manual_seed(0)

    train_images, _ = load_data()
    x = train_images[:32]

    baseline_probs = train_images.mean(dim=0).clamp(
        min=1e-4,
        max=1 - 1e-4,
    )

    baseline_pixel_losses = -(
        x * baseline_probs.log()
        + (1 - x) * torch.log1p(-baseline_probs)
    )
    baseline_loss = baseline_pixel_losses.sum(dim=1).mean()

    ae = Autoencoder()

    with torch.no_grad():
        initial_loss = reconstruction_loss(ae(x), x).item()

    print(f"Baseline on 32 images: {baseline_loss.item():.6f}")
    print(f"Initial AE loss on 32 images: {initial_loss:.6f}")

    # train the AE for 1000 steps and check that it beats the baseline
    optimizer = torch.optim.Adam(
        ae.parameters(),
        lr=1e-3,
        betas=(0.9, 0.999),
        eps=1e-8,
        weight_decay=0,
    )

    ae.train()
    passed = False

    for step in range(1, 1001):
        optimizer.zero_grad(set_to_none=True)

        logits = ae(x)
        loss = reconstruction_loss(logits, x)

        assert torch.isfinite(logits).all().item(), (
            "Non-finite training outputs"
        )
        assert torch.isfinite(loss).item(), "Non-finite training loss"

        loss.backward()

        for name, parameter in ae.named_parameters():
            assert parameter.grad is not None, f"No gradient for {name}"
            assert torch.isfinite(parameter.grad).all().item(), (
                f"Non-finite gradient for {name}"
            )

        optimizer.step()

        with torch.no_grad():
            updated_logits = ae(x)
            updated_loss = reconstruction_loss(updated_logits, x).item()

        assert torch.isfinite(updated_logits).all().item(), (
            "Non-finite updated outputs"
        )
        assert updated_loss < float("inf"), "Non-finite updated loss"

        if step == 1 or step % 100 == 0:
            print(f"Step {step}: AE loss = {updated_loss:.6f}")

        if updated_loss < baseline_loss.item():
            print(
                f"PASS: AE beats baseline after {step} updates "
                f"({updated_loss:.6f} < {baseline_loss.item():.6f})"
            )
            passed = True
            break

    assert passed, "AE did not beat the baseline within 1000 updates"

def check_shuffle_order():
    image_ids = torch.arange(20000).reshape(-1, 1)

    ae_generator = make_shuffle_generator(0)
    vae_generator = make_shuffle_generator(0)

    previous_order = None

    for epoch in range(2):
        ae_order = torch.cat(
            list(training_batches(image_ids, ae_generator))
        ).flatten()

        torch.randn(1000)  # Simulate extra VAE noise draws.

        vae_order = torch.cat(
            list(training_batches(image_ids, vae_generator))
        ).flatten()

        assert torch.equal(ae_order, vae_order), (
            "AE and VAE image orders differ"
        )
        assert torch.equal(ae_order.sort().values, torch.arange(20000)), (
            "An epoch must contain every image exactly once"
        )

        if previous_order is not None:
            assert not torch.equal(ae_order, previous_order), (
                "Image order repeated across epochs"
            )

        previous_order = ae_order.clone()

    print("PASS: matching, noise-independent shuffles across epochs")

if __name__ == "__main__":
    check_data_and_shapes()
    check_kl_and_sampling()
    check_reconstruction_gradients()
    check_finite_values()
    check_ae_overfit()
    check_shuffle_order()