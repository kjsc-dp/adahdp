import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import truncnorm


class WorkloadDist:
    def __init__(self, wl_id):
        self.wl_dist = None

        # Parameters for three different workloads
        self.params = [
            {"mean": 50, "sd": 15, "label": "Workload A"},
            {"mean": 100, "sd": 30, "label": "Workload B"},
            {"mean": 150, "sd": 40, "label": "Workload C"},
        ]

        self.low = 1
        self.upp = 300
        self.generate(wl_id)

    # Helper function to create truncated normal distributions
    def get_truncnorm(self, mean, sd, low, upp, size=10000):
        a, b = (low - mean) / sd, (upp - mean) / sd
        return truncnorm(a, b, loc=mean, scale=sd).rvs(size)

    def generate_mixture_beta_samples(self,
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

    def generate(self, wl_id):

        if wl_id == "A":
            self.wl_dist = self.get_truncnorm(50, 15, self.low, self.upp)

        elif wl_id == "B":
            self.wl_dist = self.get_truncnorm(100, 20, self.low, self.upp)

        elif wl_id == "C":
            self.wl_dist = self.get_truncnorm(150, 30, self.low, self.upp)

        elif wl_id == "D":
            # Generate samples D
            self.wl_dist = self.generate_mixture_beta_samples(
                n_samples=100000,
                low=1,
                high=60,
                weights=(0.1, 0.9),
                a1=3, b1=2,
                a2=6, b2=1
            )

        elif wl_id == "E":
            # # Generate samples E
            self.wl_dist = self.generate_mixture_beta_samples(
                n_samples=100000,
                low=80,
                high=200,
                weights=(0.4, 0.6),
                a1=7, b1=2,
                a2=1, b2=6
            )

        elif wl_id == "F":
            # Generate samples F
            self.wl_dist = self.generate_mixture_beta_samples(
                n_samples=100000,
                low=200,
                high=400,
                weights=(0.3, 0.7),
                a1=7, b1=2,
                a2=5, b2=6
            )

        elif wl_id == "G":
            # Generate samples G
            self.wl_dist = self.generate_mixture_beta_samples(
                n_samples=100000,
                low=100,
                high=350,
                weights=(0.33, 0.67),
                a1=2, b1=6,
                a2=7, b2=2
            )

    def sample(self):
        return int(np.random.choice(self.wl_dist))

