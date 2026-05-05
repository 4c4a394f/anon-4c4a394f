import matplotlib.pyplot as plt
import torch
from torch.utils.data import IterableDataset, DataLoader
from matplotlib.animation import FuncAnimation

from jfm.fm import FM
from jfm.jfm import JointFM
from jfm.models.mlp import MLP, JointMLP

class SpiralSamplerDataset(IterableDataset):

    def __init__(self, n_samples, n_turns=1.2, sigma_x=0.2, sigma_y=0.05):
        self.n_samples = n_samples
        self.n_turns = n_turns
        self.sigma_x = sigma_x
        self.sigma_y = sigma_y

    def __iter__(self):
        for _ in range(self.n_samples):
            yield self.sample()

    def __len__(self):
        return self.n_samples

    def sample(self):
        theta = torch.rand(1) * (self.n_turns * 2 * torch.pi - 0.75) + 0.75
        y = torch.randint(0, 2, (1,))

        r = theta

        angle = theta + y * torch.pi

        x = torch.stack([
            r * torch.cos(angle),
            r * torch.sin(angle)
        ], dim=-1).squeeze(0)  # -> (2,)

        x = x + torch.randn_like(x) * self.sigma_x
        x = x / 3
        y = torch.concat((y,1-y)).float()
        y = y + torch.randn_like(y) * self.sigma_y

        return x, y

def plot_scatter(ax,x,labels,title=None):
    x = x.cpu().numpy()

    I0 = labels==0
    I1 = labels==1
    h0 = ax.scatter(x[I0,0],x[I0,1],c='C0',alpha=0.4, s=8)
    h1 = ax.scatter(x[I1,0],x[I1,1],c='C1',alpha=0.4, s=8)
    ax.set_xticks([])
    ax.set_yticks([])
    if title is not None:
        ax.set_title(title)
    ax.set_aspect("equal")
    return h0, h1

if __name__ == '__main__':

    if torch.cuda.is_available():
        device = 'cuda'
    elif torch.backends.mps.is_available():
        device = 'mps'
    else:
        device = 'cpu'

    print(f"Device: {device}")

    layer_sizes = [128,128,128,128]
    batch_size = 250
    lr = 1e-3
    n_epochs = 100

    n_samples = 100000
    n_samples_test = 1000

    # Data

    ds = SpiralSamplerDataset(n_samples=n_samples)
    loader = DataLoader(ds, batch_size=n_samples_test)

    x, y = next(iter(loader))
    labels = torch.argmax(y,dim=-1).numpy()

    fig, ax = plt.subplots()
    plot_scatter(ax, x, labels, title=r'$x_{\text{data}}$')
    ylim = ax.get_ylim()
    xlim = ax.get_xlim()
    plt.show()

    loader = DataLoader(ds, batch_size=batch_size)

    # Flow Matching

    v_fm = MLP(n_inputs=2, layer_sizes=layer_sizes, device=device)

    fm = FM(v_fm,
              n_epochs = n_epochs,
              batch_size = batch_size,
              lr = lr,
              device = device)

    print("-- FM --")
    fm.fit(loader)

    #Forward 
    z_all = fm.forward(y.to(device), n_steps=200, keep=True)
    title = r'$\text{FM } y \to x$'

    fig, ax = plt.subplots()
    h0, h1 = plot_scatter(ax, z_all[0], labels, title=title)
    ax.set_ylim(ylim)
    ax.set_xlim(xlim)

    z_all = z_all.cpu().numpy()
    I0 = labels == 0
    I1 = labels == 1

    def update(t):
        h0.set_offsets(z_all[t][I0])
        h1.set_offsets(z_all[t][I1])
        return h0, h1

    ani = FuncAnimation(fig, update, frames=len(z_all), interval=50)
    plt.show()

    # Reverse
    z_all = fm.reverse(x.to(device), n_steps=200, keep=True)
    title = r'$\text{FM } x \leftarrow y$'

    fig, ax = plt.subplots()
    h0, h1 = plot_scatter(ax, z_all[0], labels, title=title)
    ax.set_ylim(ylim)
    ax.set_xlim(xlim)

    z_all = z_all.cpu().numpy()

    ani = FuncAnimation(fig, update, frames=len(z_all), interval=50)
    plt.show()

    # Joint Flow Matching

    v_jfm = JointMLP(n_inputs_x=2, n_inputs_y=2, layer_sizes=layer_sizes, device=device)

    mean_x_0 = 0.0
    sigma_x_0 = 1.0
    mean_y_1 = 0.0
    sigma_y_1 = 0.1
    jfm = JointFM(v_jfm,
                  n_epochs = n_epochs,
                  batch_size = batch_size,
                  lr = lr,
                  mean_x_0 = mean_x_0,
                  sigma_x_0 = sigma_x_0,
                  mean_y_1 = mean_y_1,
                  sigma_y_1 = sigma_y_1,
                  device = device)

    print("-- JFM --")
    jfm.fit(loader)

    # Forward
    x_noise = jfm.sample_prior_like(x, mean=mean_x_0, sigma=sigma_x_0).to(device)
    x_all, y_all = jfm.forward(x_noise, y.to(device), n_steps=200, keep=True)
    title0 = r'$\text{JFM } x_0 \to x_{\text{data}}$'
    title1 = r'$\text{JFM } y_{\text{data}} \to y_1$'

    fig, ax = plt.subplots(2,1, figsize=(6.4, 9.6))
    h00, h01 = plot_scatter(ax[0], x_all[0], labels, title=title0)
    h10, h11 = plot_scatter(ax[1], y_all[0], labels, title=title1)
    ax[0].set_ylim(ylim)
    ax[0].set_xlim(xlim)
    ax[1].set_ylim([-1.5, 1.5])
    ax[1].set_xlim([-1.5, 1.5])

    x_all = x_all.cpu().numpy()
    y_all = y_all.cpu().numpy()
    I0 = labels == 0
    I1 = labels == 1

    def update(t):
        h00.set_offsets(x_all[t][I0])
        h01.set_offsets(x_all[t][I1])
        h10.set_offsets(y_all[t][I0])
        h11.set_offsets(y_all[t][I1])
        return h00, h01, h10, h11

    ani = FuncAnimation(fig, update, frames=len(x_all), interval=50)
    plt.show()

    # Reverse
    y_noise = jfm.sample_prior_like(y, mean=mean_y_1, sigma=sigma_y_1).to(device)
    x_all, y_all = jfm.reverse(x.to(device), y_noise, n_steps=200, keep=True)
    title0 = r'$\text{JFM } x_0 \leftarrow x_{\text{data}}$'
    title1 = r'$\text{JFM } y_{\text{data}} \leftarrow y_1$'

    fig, ax = plt.subplots(2,1, figsize=(6.4, 9.6))
    h00, h01 = plot_scatter(ax[0], x_all[0], labels, title=title0)
    h10, h11 = plot_scatter(ax[1], y_all[0], labels, title=title1)
    ax[0].set_ylim(ylim)
    ax[0].set_xlim(xlim)
    ax[1].set_ylim([-1.5, 1.5])
    ax[1].set_xlim([-1.5, 1.5])

    x_all = x_all.cpu().numpy()
    y_all = y_all.cpu().numpy()

    ani = FuncAnimation(fig, update, frames=len(x_all), interval=50)
    plt.show()
