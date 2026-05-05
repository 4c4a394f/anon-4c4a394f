import torch
from torch.utils.data import IterableDataset, DataLoader
import numpy as np
import matplotlib.pyplot as plt

from jfm.jfm import JointFM
from jfm.models.mlp import JointMLP

class GaussianSamplerDataset(IterableDataset):

    def __init__(self, n_samples):
        self.n_samples = n_samples
        sigma = 0.1
        self.mode_0 = torch.distributions.MultivariateNormal(
            loc = torch.tensor([1.0, -1.0]),
            covariance_matrix = torch.tensor([
                [sigma, sigma/2],
                [sigma/2, sigma],
            ]),
        )
        sigma = 0.05
        self.mode_1 = torch.distributions.MultivariateNormal(
            loc = torch.tensor([-1.0, 1.0]),
            covariance_matrix = torch.tensor([
                [sigma, -sigma/2],
                [-sigma/2, sigma],
            ]),
        )

    def __iter__(self):
        for _ in range(self.n_samples):
            yield self.sample()

    def __len__(self):
        return self.n_samples

    def sample(self):
        if np.random.rand() < 0.5:
            data = self.mode_0.sample((1, )).type(torch.float32)
        else:
            data = self.mode_1.sample((1, )).type(torch.float32)
            
        x = data[:,0]
        y = data[:,1]

        return x, y

if __name__ == '__main__':

    if torch.cuda.is_available():
        device = 'cuda'
    elif torch.backends.mps.is_available():
        device = 'mps'
    else:
        device = 'cpu'

    print(f"Device: {device}")

    # Training data
    data_loader = DataLoader(GaussianSamplerDataset(100_000), batch_size=1024)

    v_jfm = JointMLP(n_inputs_x=1, n_inputs_y=1, layer_sizes=[64, 64, 32], device=device)

    jfm = JointFM(v_jfm,
                  n_epochs = 100,
                  lr = 1e-3,
                  device = device)

    # Train JFM
    jfm.fit(data_loader)

    # Test data
    x, y = next(iter(data_loader))
    x = x.to(device)
    y = y.to(device)

    with torch.no_grad():
      
        n_bins = 20

        # Bin x
        xmin, xmax = x.min(), x.max()
        bin_width = (xmax - xmin) / n_bins

        # compute bin indices
        idx = torch.floor((x - xmin) / bin_width).long()
        idx = torch.clamp(idx, 0, n_bins - 1)

        # snap to bin centers
        x_binned = xmin + (idx + 0.5) * bin_width

        # Forward flow x -> y
        y_noise = jfm.sample_prior_like(x_binned).to(device)
        _, y_pred = jfm.reverse(x_binned, y_noise, 64)

        # Bin y
        ymin, ymax = y.min(), y.max()
        bin_width = (ymax - ymin) / n_bins

        # compute bin indices
        idx = torch.floor((y - ymin) / bin_width).long()
        idx = torch.clamp(idx, 0, n_bins - 1)

        # snap to bin centers
        y_binned = ymin + (idx + 0.5) * bin_width

        # Reverse flow x <- y
        x_noise = jfm.sample_prior_like(y_binned).to(device)
        x_pred, _ = jfm.forward(x_noise, y_binned, 64)

        # Convert to numpy
        x = x.cpu().numpy()
        y = y.cpu().numpy()

        x_binned = x_binned.cpu().numpy()
        y_pred = y_pred.cpu().numpy()

        x_pred = x_pred.cpu().numpy()
        y_binned = y_binned.cpu().numpy()

        # Plot
        fig, axs = plt.subplots(1, 3, figsize=(12,4))

        axs[0].scatter(x_binned, y_pred, c="steelblue", alpha=0.05, s=8)
        axs[0].set_title(r'$p(y|x)p(x)$')
        axs[0].set_xlabel(r'$x$')
        axs[0].set_ylabel(r'$y$')

        axs[1].scatter(x,y, c="steelblue", alpha=0.1, s=8)
        axs[1].set_title(r'$p(x,y)$')
        axs[1].set_xlabel(r'$x$')

        axs[2].scatter(x_pred,y_binned, c="steelblue", alpha=0.05, s=8)
        axs[2].set_title(r'$p(x|y)p(y)$')
        axs[2].set_xlabel(r'$x$')

        all_limits = np.array([
            [ax.get_xlim(), ax.get_ylim()]
            for ax in axs
        ])

        m = 1.01 * np.max(np.abs(all_limits))

        for ax in axs:
            ax.set_xlim(-m, m)
            ax.set_ylim(-m, m)

        plt.show()
