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