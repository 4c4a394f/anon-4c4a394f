import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

from jfm.jicg import JointICG
from jfm.models.unet import JointUNet
from jfm.utils import denormalise_for_display

from matplotlib.colors import LinearSegmentedColormap

def plot_classified_im_with_conf(x, y_pred, conf, class_names, ax):

    cmap = LinearSegmentedColormap.from_list(
    "conf",
    ["darkred", "orangered", "forestgreen"]
)

    if isinstance(x, torch.Tensor):
        x = denormalise_for_display(x)
        x = x.permute((0,2,3,1))

    x, y_pred, conf = [
        z.cpu().numpy() if isinstance(z, torch.Tensor) else z
        for z in (x, y_pred, conf)
    ]

    for i in range(len(ax)):
        if x.shape[-1] == 1:
            ax[i].imshow(x[i,:,:,0], cmap='gray')
        else:
            ax[i].imshow(x[i])
        ax[i].set_xticks([])
        ax[i].set_yticks([])
        title_str = f'pred: {class_names[y_pred[i]]}\n'
        title_str += f'conf: {conf[i]:.2f}'
        ax[i].set_title(title_str, color=cmap(conf[i]))

if __name__ == '__main__':
    seed = 27
    data_root = "./data"

    if torch.cuda.is_available():
        device = 'cuda'
    elif torch.backends.mps.is_available():
        device = 'mps'
    else:
        device = 'cpu'

    print(f"Device: {device}")

    transform = transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize( 
                    mean=[0.1307],
                    std=[0.3081]
                ),
            ])

    train_ds = datasets.MNIST(root=data_root,train=True,download=True, transform=transform)
    test_ds = datasets.MNIST(root=data_root,train=False,download=True, transform=transform)
    n_val = 10000
    
    # split train into test and val
    n_train = len(train_ds) - n_val
    generator = torch.Generator().manual_seed(seed)
    indices = torch.randperm(len(train_ds), generator=generator)
    train_idx = indices[:n_train].tolist()
    val_idx   = indices[n_train:].tolist()

    val_ds   = torch.utils.data.Subset(train_ds,   val_idx)
    train_ds = torch.utils.data.Subset(train_ds, train_idx)

    im_shape = (1,28,28)
    num_classes = 10
    class_names = np.arange(num_classes)

    v_jfm = JointUNet(x_shape = im_shape,
            y_shape = (num_classes,),
            model_channels = 64,
            num_res_blocks = 1,
            attention_resolutions = (1, 2),
            channel_mult = (1, 2, 4),
            num_heads = 2,
            classifier_hidden = [256]).to(device)

    jigc = JointICG(velocity_model=v_jfm, 
                    im_shape = im_shape,
                    num_classes=num_classes, 
                    lr=3e-4,
                    batch_size=256,
                    n_epochs = 50,
                    save_dir = Path(f'./checkpoints_mnist'),
                    device=device)
    
    jigc.fit(train_ds, val_ds)

    n = 16
    test_loader   = DataLoader(test_ds, batch_size=n,
                               shuffle=False, drop_last=True)

    k = 0
    for x_test,y_test in test_loader:

        results_test = jigc.evaluate_classification_with_confidence([(x_test,y_test)])

        y_gen = torch.randint(0,10,(n,)).to(device)        
        x_gen = jigc.evaluate_generation(y_gen)
        results_gen = jigc.evaluate_classification_with_confidence([(x_gen,y_gen)])

        n_rows = int(np.sqrt(n))
        n_cols = 2*n_rows
        fig, ax = plt.subplots(n_rows,n_cols,figsize=(12,8))

        plot_classified_im_with_conf(x_test, 
                                     results_test['y_pred'],
                                     results_test['conf'],
                                     class_names,
                                     ax[:, :n_rows].ravel())
 
        plot_classified_im_with_conf(x_gen, 
                                     results_gen['y_pred'],
                                     results_gen['conf'],
                                     class_names,
                                     ax[:, n_rows:].ravel())
 
        fig.text(0.25, 0.95, "Test Images",
                ha='center', fontsize=16)

        fig.text(0.75, 0.95, "Generated Images",
                ha='center', fontsize=16)

        fig.add_artist(plt.Line2D(
            [0.5, 0.5],
            [0.02, 0.93],
            transform=fig.transFigure,
            linewidth=2,
            color = 'k'
        ))

        plt.tight_layout(rect=[0, 0, 1, 0.93])
        plt.show()