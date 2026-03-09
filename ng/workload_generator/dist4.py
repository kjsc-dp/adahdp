import numpy as np
import matplotlib.pyplot as plt



def generate_non_uniform_samples(n_samples, low=1, high=50, a=5, b=2):
    """
    Generate samples in [low, high] following a Beta distribution
    (not uniform, not normal).

    Parameters:
    -----------
    n_samples : int
        Number of samples to generate.
    low : float, optional
        Lower bound of the output range (default = 1).
    high : float, optional
        Upper bound of the output range (default = 50).
    a, b : float, optional
        Shape parameters of the Beta distribution.

    Returns:
    --------
    np.ndarray
        Array of generated samples in the range [low, high].
    """
    # Generate from Beta distribution on [0,1]
    samples = np.random.beta(a, b, n_samples)

    # Scale to [low, high]
    scaled_samples = low + samples * (high - low)

    return scaled_samples

def generate_mixture_beta_samples(
    n_samples,
    low=1,
    high=50,
    weights=(0., 1.),          # mixture weights for the two components
    a1=2, b1=5,                  # shape params for first beta
    a2=5, b2=2                   # shape params for second beta
):
    """
    Generate samples in [low, high] following a mixture of two Beta distributions.

    Parameters
    ----------
    n_samples : int
        Number of samples to generate.
    low, high : float
        Output range of the samples.
    weights : tuple of floats
        Weights for the two Beta components; must sum to 1.
    a1, b1 : float
        Shape parameters for the first Beta distribution.
    a2, b2 : float
        Shape parameters for the second Beta distribution.

    Returns
    -------
    np.ndarray
        Array of generated samples in the range [low, high].
    """
    w1, w2 = weights
    assert abs(w1 + w2 - 1.0) < 1e-8, "weights must sum to 1"

    # Choose which component each sample comes from
    choices = np.random.choice([0, 1], size=n_samples, p=weights)

    # Draw from the corresponding Beta distribution
    samples = np.empty(n_samples)
    n1 = np.sum(choices == 0)
    n2 = n_samples - n1

    # First component
    samples[choices == 0] = np.random.beta(a1, b1, n1)
    # Second component
    samples[choices == 1] = np.random.beta(a2, b2, n2)

    # Scale to [low, high]
    scaled_samples = low + samples * (high - low)

    return scaled_samples

#scaled_samples = generate_mixture_beta_samples(n_samples=10000)
scaled_samples = generate_mixture_beta_samples(n_samples=10000, low=200, high=400, weights=(0.9, 0.1), a1=3, b1=9, a2=7, b2=2)
#scaled_samples = generate_mixture_beta_samples(n_samples=10000, low=200, high=400, a=5, b=2)

# Plot the distribution
plt.figure(figsize=(8, 4))
plt.hist(scaled_samples, bins=50, color='blue', edgecolor='black', alpha=0.7)
plt.title("Workload E Distribution", fontsize=14)
plt.xlabel("Number of Queries", fontsize=14)
plt.ylabel("Frequency", fontsize=14)
plt.tick_params(labelsize=14)  # ✅ Set tick label size
plt.grid(alpha=0.3)
plt.show()

# Show some basic stats
print(f"Min: {scaled_samples.min():.2f}, Max: {scaled_samples.max():.2f}")
print(f"Mean: {scaled_samples.mean():.2f}, Std: {scaled_samples.std():.2f}")
