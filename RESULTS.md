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