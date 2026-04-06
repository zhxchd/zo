import numpy as np
import torch

class SubsetAwareDataset(torch.utils.data.Dataset):
    def __init__(self, dataset, m=128):
        self.dataset = dataset
        self.m = m
        total_samples = len(dataset)

        assert m % 2 == 0, "m should be even"
        half_m = m // 2

        self.membership_matrix = torch.zeros((total_samples, m), dtype=torch.bool)

        # m subsets, each sample belongs to half of the subsets
        for element in range(total_samples):
            sampled = np.random.choice(m, half_m, replace=False)
            for subset_id in sampled:
                self.membership_matrix[element, subset_id] = True

    # return x, y and membership_vector for each batch so don't need to do m passes
    def __getitem__(self, index):
        data, target = self.dataset[index]

        membership_vector = self.membership_matrix[index]

        return data, target, membership_vector

    def __len__(self):
        return len(self.dataset)
    

# the following is the 1d version of the advanced composition theorem 
# in the response privacy paper (https://arxiv.org/abs/2601.14033)

# p: array of shape (m,)
# support: array of shape (m,)
def get_noise_var(p, support, b):
    mu = np.sum(support * p) # scalar
    centered = support - mu # shape: (m,)
    var = np.sum(centered**2 * p) # scalar
    noise_var = var / b / 2.0
    if noise_var <= 0.0:
        noise_var = 1e-10
    return noise_var

# p: array of shape (m,)
# support: array of shape (m,)
# noisy_result: scalar
# noise_var: scalar
def update_p(p, support, noisy_result, noise_var):
    diff = support - noisy_result  # Shape (m,)
    log_likelihoods = -0.5 * (diff ** 2) / noise_var # Shape (m,)
    log_p = np.log(p + 1e-300) + log_likelihoods
    c = log_p.max()
    log_sum = c + np.log(np.sum(np.exp(log_p - c)))
    p = np.exp(log_p - log_sum)
    return p
