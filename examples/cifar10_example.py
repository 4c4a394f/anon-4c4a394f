import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

from jfm.jicg import JointICG
from jfm.models.unet import JointUNet
from jfm.utils import denormalise_for_display

from mnist_example import plot_classified_im_with_conf

def plot_ims(x, ax, title=None):

    if isinstance(x, torch.Tensor):
        x = denormalise_for_display(x)
        x = x.permute((0,2,3,1))
        x = x.cpu().numpy()

    for i in range(len(ax)):
        if x.shape[-1] == 1:
            ax[i].imshow(x[i,:,:,0], cmap='gray')
        else:
            ax[i].imshow(x[i])
        ax[i].set_xticks([])
        ax[i].set_yticks([])
        ax[i].axis('on')
        if title is not None and i==0:
            ax[i].set_title(title)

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

    
    train_transform = transforms.Compose([
        transforms.RandomHorizontalFlip(),
        transforms.RandomResizedCrop(
            size=32,
            scale=(0.8, 1.0),
            ratio=(0.9, 1.1),
            antialias=True
        ),
        transforms.ColorJitter(
            brightness=0.2,
            contrast=0.2,
            saturation=0.2,
            hue=0.1
        ),
        transforms.ToTensor(),
        transforms.Normalize( 
            mean=[0.4914, 0.4822, 0.4465],
            std=[0.2470, 0.2435, 0.2616]
        ),
    ])

    test_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.4914, 0.4822, 0.4465],
            std=[0.2470, 0.2435, 0.2616]
        ),
    ])


    train_ds = datasets.CIFAR10(root=data_root,train=True,download=True, transform=train_transform)
    val_ds = datasets.CIFAR10(root=data_root,train=True,download=True, transform=test_transform)
    test_ds = datasets.CIFAR10(root=data_root,train=False,download=True, transform=test_transform)
    n_val = 5000
    
    # split train into test and val
    n_train = len(train_ds) - n_val
    generator = torch.Generator().manual_seed(seed)
    indices = torch.randperm(len(train_ds), generator=generator)
    train_idx = indices[:n_train].tolist()
    val_idx   = indices[n_train:].tolist()

    val_ds   = torch.utils.data.Subset(val_ds,   val_idx)
    train_ds = torch.utils.data.Subset(train_ds, train_idx)

    im_shape = (3,32,32)
    num_classes = 10
    class_names = test_ds.classes

    v_jfm = JointUNet(x_shape = im_shape,
            y_shape = (num_classes,),
            model_channels = 128,
            num_res_blocks = 2,
            attention_resolutions = (1, 2),
            channel_mult = (1, 2, 2, 4),
            num_heads = 4,
            classifier_hidden = [512, 256]).to(device)

    jigc = JointICG(velocity_model=v_jfm, 
                    im_shape = im_shape,
                    num_classes=num_classes, 
                    lr=3e-4,
                    batch_size=128,
                    n_epochs = 500,
                    save_dir = Path(f'./checkpoints_cifar10'),
                    device=device)
    
    jigc.fit(train_ds, val_ds)

    n = 16
    test_loader   = DataLoader(test_ds, batch_size=n,
                               shuffle=False, drop_last=True)
    
    for x_test,y_test in test_loader:

        n = 4
        _, x_0, _ = jigc.classify(x_test[:n].to(device))

        fig, ax = plt.subplots(n,num_classes+1,figsize=(10,5))
        fig.text(0.5, 0.97, r"Conditional reconstruction from $x_0$ of the 'original'",
                   ha='center', fontsize=12)
        for a in ax.ravel():
            a.axis("off")

        plt.ion()
        plot_ims(x_test[:n],ax[:,0],'original')
        plt.tight_layout()
        plt.pause(0.01)
        plt.show()

        for k in range(num_classes):
            y_0 = torch.ones((n,)).long()*k
            x_1, _ = jigc.generate(y_0.to(device), x_0)
            plt.ion()
            plot_ims(x_1,ax[:,k+1],class_names[k])
            plt.pause(0.01)
            plt.show()
        
        plt.ioff()
        plt.show()

        n = len(x_test)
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
