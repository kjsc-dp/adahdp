import numpy as np
import matplotlib.pyplot as plt

def generate_non_uniform_samples(n_samples, low=1, high=50, a=5, b=2):
    samples = np.random.beta(a, b, n_samples)
    scaled_samples = low + samples * (high - low)
    return scaled_samples

def generate_mixture_beta_samples(
    n_samples,
    low=1,
    high=50,
    weights=(0., 1.),
    a1=2, b1=5,
    a2=5, b2=2
):
    w1, w2 = weights
    assert abs(w1 + w2 - 1.0) < 1e-8, "weights must sum to 1"

    choices = np.random.choice([0, 1], size=n_samples, p=weights)
    samples = np.empty(n_samples)

    n1 = np.sum(choices == 0)
    n2 = n_samples - n1

    samples[choices == 0] = np.random.beta(a1, b1, n1)
    samples[choices == 1] = np.random.beta(a2, b2, n2)

    scaled_samples = low + samples * (high - low)
    return scaled_samples


# # Generate samples D
# scaled_samples = generate_mixture_beta_samples(
#     n_samples=100000,
#     low=1,
#     high=60,
#     weights=(0.1, 0.9),
#     a1=3, b1=2,
#     a2=6, b2=1
# )
# #
# #
# # # Generate samples E
# scaled_samples = generate_mixture_beta_samples(
#     n_samples=100000,
#     low=80,
#     high=200,
#     weights=(0.4, 0.6),
#     a1=7, b1=2,
#     a2=1, b2=6
# )
#
# Generate samples F
# scaled_samples = generate_mixture_beta_samples(
#     n_samples=100000,
#     low=200,
#     high=400,
#     weights=(0.3, 0.7),
#     a1=7, b1=2,
#     a2=5, b2=6
# )

# Generate samples Original G
# scaled_samples = generate_mixture_beta_samples(
#     n_samples=100000,
#     low=100,
#     high=200,
#     weights=(0.3, 0.7),
#     a1=2, b1=6,
#     a2=7, b2=2
# )

# Generate samples G
scaled_samples = generate_mixture_beta_samples(
    n_samples=100000,
    low=100,
    high=350,
    weights=(0.33, 0.67),
    a1=2, b1=6,
    a2=7, b2=2
)

# Compute mean
mean_val = np.mean(scaled_samples)

# Plot histogram as density
plt.figure(figsize=(8, 4))
plt.hist(scaled_samples, bins=50, density=True, color='blue', edgecolor='black', alpha=0.7)
plt.axvline(mean_val, color='red', linestyle='--', linewidth=2, label=f"Mean = {mean_val:.2f}")

plt.title("Workload G Distribution", fontsize=14)
plt.xlabel("Number of Queries", fontsize=14)
plt.ylabel("Density", fontsize=14)  # <-- changed from Frequency to Density
plt.tick_params(labelsize=14)
plt.grid(alpha=0.3)
plt.legend(fontsize=12)
plt.show()

# Print stats
print(f"Min: {scaled_samples.min():.2f}, Max: {scaled_samples.max():.2f}")
print(f"Mean: {mean_val:.2f}, Std: {scaled_samples.std():.2f}")