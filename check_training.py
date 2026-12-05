import torch

from data import load_data
from models import Autoencoder, VariationalAutoencoder
from training import make_shuffle_generator, train_ae_epoch, evaluate_ae, train_vae_epoch, make_validation_noise, evaluate_vae

def main():
    torch.manual_seed(0)

    train_images, val_images = load_data()    
    images = train_images[:288]

    model = Autoencoder()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=1e-3,
        betas=(0.9, 0.999),
        eps=1e-8,
        weight_decay=0,
    )
    shuffle_generator = make_shuffle_generator(0)

    epoch_loss = train_ae_epoch(
        model,
        images,
        optimizer,
        shuffle_generator,
    )

    print(f"Diagnostic AE training loss: {epoch_loss:.6f} nats/image")

    validation_loss = evaluate_ae(model, val_images)
    print(f"Diagnostic AE validation loss: {validation_loss:.6f} nats/image")

    final_training_loss = evaluate_ae(model, images)
    print(
        f"Diagnostic AE training-subset loss after epoch: "
        f"{final_training_loss:.6f} nats/image"
    )

    torch.manual_seed(0)

    vae = VariationalAutoencoder()
    vae_optimizer = torch.optim.Adam(
        vae.parameters(),
        lr=1e-3,
        betas=(0.9, 0.999),
        eps=1e-8,
        weight_decay=0,
    )
    vae_shuffle_generator = make_shuffle_generator(0)

    vae_metrics = train_vae_epoch(
        vae,
        images,
        vae_optimizer,
        vae_shuffle_generator,
    )

    for name, value in vae_metrics.items():
        print(f"Diagnostic VAE training {name}: {value:.6f} nats/image")

    validation_noise = make_validation_noise()
    print("Validation noise shape:", validation_noise.shape)

    assert torch.equal(validation_noise, make_validation_noise())
    print("PASS: validation noise is reproducible")

    vae_validation = evaluate_vae(vae, val_images, validation_noise)

    for name, value in vae_validation.items():
        print(f"Diagnostic VAE validation {name}: {value:.6f} nats/image")

    repeated = evaluate_vae(vae, val_images, validation_noise)

    rebatched = evaluate_vae(
        vae,
        val_images,
        validation_noise,
        batch_size=97,
    )

    for name in vae_validation:
        original = torch.tensor(vae_validation[name], dtype=torch.float64)

        torch.testing.assert_close(
            original,
            torch.tensor(repeated[name], dtype=torch.float64),
            rtol=0,
            atol=1e-6,
        )

        torch.testing.assert_close(
            original,
            torch.tensor(rebatched[name], dtype=torch.float64),
            rtol=1e-6,
            atol=1e-5,
        )

    print("PASS: VAE validation is repeatable and stable across batch sizes")

if __name__ == "__main__":
    main()