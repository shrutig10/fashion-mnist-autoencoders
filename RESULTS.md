# Experiment results

## Data and independent Bernoulli baseline

- Split generator: NumPy default_rng, seed 42.
- Training images: 20,000.
- Validation images: 5,000.
- Overlapping training/validation indices: 0.
- Binarization: raw pixel values >= 128 become 1; others become 0.
- Prepared tensors: float32, with 784 pixels per image.
- Verified both splits contain only 0 and 1.
- Baseline probabilities estimated from training images only.
- Probabilities clipped to [0.0001, 0.9999].
- Baseline validation NLL: 381.6631164550781 nats/image.
- Baseline figure: baseline_probs.png.
- Test set has not been evaluated.

## Autoencoder implementation checks

- Architecture: 784 → 128 → 64 → 16 → 64 → 128 → 784.
- ReLU after hidden layers; no activation on code or output logits.
- All linear layers include biases.
- Encoder parameters: 109,776.
- Decoder parameters: 110,544.
- Total trainable parameters: 220,320.
- Verified batch-of-four code shape: (4, 16).
- Verified batch-of-four output shape: (4, 784).
- Reconstruction loss sums over pixels, then averages over images.
- Zero-logit loss check: 543.427490234375 nats/image,
  consistent with 784 × ln(2), within floating-point rounding.
- Model has not been trained yet.

## Variational autoencoder implementation checks

- Shared encoder: 784 → 128 → 64, with ReLU after each layer.
- Separate linear heads: 64 → 16 means and 64 → 16 log variances.
- Sampling: z = mu + exp(logvar / 2) * epsilon.
- Decoder: 16 → 64 → 128 → 784, with ReLU after hidden layers.
- No activation on means, log variances, or output logits.
- Encoder parameters: 110,816.
- Decoder parameters: 110,544.
- Total trainable parameters: 221,360.
- Verified batch-of-four shapes:
  logits (4, 784), means (4, 16), log variances (4, 16).
- Required sampling example produced (0.5, 0.5).
- Zero noise produced z = mu.
- KL at zero means and zero log variances: 0.0.
- Required numerical KL example: 0.8181471805599453.
- Combined-loss check:
  reconstruction 543.427490234375, KL 0.0,
  total 543.427490234375 nats/image.
- KL coefficient is 1.
- Model has not been trained yet.

## Required sanity checks

All checks passed before the main training runs.

1. Data and shapes:
   - Training and validation tensors have shapes (20000, 784)
     and (5000, 784), and contain only 0 and 1.
   - AE codes and VAE means, log variances, and sampled codes
     have shape (B, 16).
   - Both models produce logits of shape (B, 784).

2. KL:
   - Zero means and log variances give KL = 0.
   - Required numerical example gives 0.8181471805599453.

3. Sampling:
   - Required example gives z = (0.5, 0.5).
   - Zero noise gives z = mu.

4. Reconstruction-only gradients:
   - Mean-head weight gradient norm: 0.427945.
   - Log-variance-head weight gradient norm: 0.281098.
   - Both are finite and nonzero.

5. AE overfit check on 32 training images:
   - Baseline probabilities fitted on all 20,000 training images.
   - Baseline loss on the 32 images: 388.473114 nats/image.
   - Initial AE loss: 544.516785 nats/image.
   - AE beat the baseline after 25 updates.
   - Final AE loss: 388.214233 nats/image.
   - This diagnostic model will not be used for the main runs.

6. Numerical checks:
   - Both models passed finite-output, loss, and gradient checks.
   - No NaN or Inf was detected during the overfit check.

## Training and validation diagnostics

These diagnostics used fresh models trained for one epoch on only
288 training images, with batches of 128, 128, and 32.
They are not main experiment results.

- AE training loss during updates: 543.723029 nats/image.
- AE training-subset loss after updates: 539.930630 nats/image.
- AE validation reconstruction: 540.122543 nats/image.
- VAE training reconstruction: 544.534810 nats/image.
- VAE training KL: 0.102158 nats/image.
- VAE training total: 544.636983 nats/image.
- VAE validation reconstruction: 538.062573 nats/image.
- VAE validation KL: 0.095933 nats/image.
- VAE validation total: 538.158512 nats/image.

Verified:
- Every training image appears exactly once per epoch.
- The smaller final batch is retained.
- AE/VAE shuffle orders match for matching seeds.
- Extra sampling noise does not affect shuffle order.
- Shuffle order changes across epochs.
- Validation noise has shape (5000, 5, 16), generated with seed 31415.
- Repeated VAE validation gives matching results.
- Changing validation batch size preserves results within tolerance.

## Image experiments

- AE and VAE probability reconstructions appeared dimmer than
  the binary originals.
- In the M=2 latent grid, images appeared brighter moving right
  and darker moving down.
- Generated probability images and their binary samples had
  corresponding structures.
- Probability displays contained grayscale values; sampled binary
  images contained only black and white pixels.
- Prior generations included a mixture of recognizable clothing-like
  shapes and unclear shapes. All 64 samples were retained.