import os
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm

from .jfm import JointFM
from .utils import denormalise_for_display

# Joint Image Classifier Generator
class JointICG(JointFM):
    
    def __init__(self, velocity_model, im_shape, num_classes, 
                 lr=3e-4,
                 batch_size=256,
                 n_epochs=100,
                 n_classify_samples=10,  # y0 seeds for confidence estimation
                 n_steps_classify=5,     # ODE steps for classification
                 n_gen=25,               # images to generate for visual check
                 n_steps_generate=200,   # ODE steps for generation
                 gen_every=20,
                 save_dir=None,
                 device='cpu'):
        
        super().__init__(velocity_model = velocity_model, 
                         n_epochs = n_epochs,
                         lr = lr,
                         batch_size = batch_size,
                         mean_x_0 = 0.0,
                         sigma_x_0 = 1.0,
                         mean_y_1 = 0.0,
                         sigma_y_1 = 0.1,
                         save_dir = save_dir,
                         device=device)

        self.im_shape = im_shape
        self.x_dim = np.prod(im_shape)
        self.y_dim = num_classes

        self.n_classify_samples=n_classify_samples
        self.n_steps_classify=n_steps_classify
        self.n_gen=n_gen
        self.n_steps_generate=n_steps_generate
        self.gen_every=gen_every



    @torch.no_grad()
    def classify(self, x, n_steps=20, stochastic=False):
        self.velocity_model.eval()

        B = len(x)
        x_1 = x.flatten(1).clone().to(self.device)
        if stochastic:
            sigma = self.sigma_y_1
        else:
            sigma = 0.0

        y_1 = self.sample_prior(B, self.y_dim, mean=self.mean_y_1, sigma=sigma).to(self.device)
        x_0, y_0 = self.reverse(x_1, y_1, n_steps)

        labels_pred = y_0.argmax(dim=-1)

        return labels_pred, x_0, y_0
    
    @torch.no_grad()
    def generate(self, y, x_0=None, n_steps=200):
        self.velocity_model.eval()
        B = len(y)

        if x_0 is None:
            x_0 = self.sample_prior(B, self.x_dim, mean=self.mean_x_0, sigma=self.sigma_x_0).to(self.device)
        y_0 = torch.nn.functional.one_hot(y, num_classes=self.y_dim).float().to(self.device)

        x_1, y1 = self.forward(x_0, y_0, n_steps)

        return x_1.view((B,)+ self.im_shape), y1

    @torch.no_grad()
    def evaluate_classification(self, val_data):
        """
        Run classification on validation data.
        """
        if isinstance(val_data, torch.utils.data.dataset.Dataset):
            batch_size = self.batch_size
            if batch_size > len(val_data):
                batch_size = len(val_data)

            val_loader   = DataLoader(val_data,   batch_size=batch_size,
                                    shuffle=False, drop_last=True)
        else:
            val_loader = val_data

        self.velocity_model.eval()
        correct = 0
        total = 0
        labels_true_all = []
        labels_pred_all = []

        for x, y in tqdm(val_loader, delay=10):
            x = x.to(self.device)
            y = y.to(self.device)

            labels_pred, _, _ = self.classify(
                x, n_steps=self.n_steps_classify
            )

            labels_pred_all.append(labels_pred)
            labels_true_all.append(y) 
            correct += (labels_pred == y).sum().item()
            total   += len(labels_pred)

        labels_pred_all = torch.concat(labels_pred_all, dim=0)
        labels_true_all = torch.concat(labels_true_all, dim=0)
        acc   = correct / total

        return {'acc': acc,
                'y_pred': labels_pred_all,
                'y_true': labels_true_all} 

    @torch.no_grad()
    def evaluate_generation(self, y=None, class_labels=None, save_file=None):
        
        self.velocity_model.eval()
        if y is None:
            if self.y_dim > self.n_gen:
                y = torch.randint(0, self.y_dim, size=(self.n_gen,))
            else:
                y = torch.arange(self.y_dim)

        y = y.to(self.device)
        x, _ = self.generate(y, n_steps=self.n_steps_generate)      
        y = y.cpu().numpy()

        if save_file is not None:
            x_save = denormalise_for_display(x)

            save_file = f'{self.save_dir}/{save_file}'

            rows = int(np.floor(np.sqrt(len(x_save))))
            cols = int(np.ceil(len(x_save) / rows))

            _, axes = plt.subplots(rows, cols, figsize=(5,5))
            for i, ax in enumerate(axes.flatten()):
                if i < len(x):
                    img = x_save[i].permute(1, 2, 0).cpu().numpy()
                    if img.shape[-1] == 1:
                        img = img.squeeze(-1)
                        ax.imshow(img, cmap='gray')
                    else:
                        ax.imshow(img)
                    if class_labels is None:
                        ax.set_title(y[i], fontsize=8)
                    else:
                        ax.set_title(class_labels[y[i]], fontsize=8)
                ax.axis('off')

            plt.tight_layout()
            plt.savefig(save_file, dpi=300)
            plt.close()
            print(f"  -> saved generated images to {save_file}")

        return x

    @torch.no_grad()
    def evaluate_classification_with_confidence(self, val_data):

        if isinstance(val_data, torch.utils.data.dataset.Dataset):
            batch_size = self.batch_size
            if batch_size > len(val_data):
                batch_size = len(val_data)

            val_loader   = DataLoader(val_data, batch_size=batch_size,
                                    shuffle=False, drop_last=False)
        else:
            val_loader = val_data

        self.velocity_model.eval()

        results = {            
            'y_pred': [],
            'y_true': [],
            'conf': [],
        }

        for x, y in tqdm(val_loader, delay=10):
            x = x.to(self.device)
            y = y.to(self.device)

            y_preds = []
            for i in range(self.n_classify_samples):
                y_pred, _, _ = self.classify(x, n_steps=self.n_steps_classify, stochastic=True)
                y_preds.append(y_pred)

            y_preds = torch.stack(y_preds).cpu()
            final_pred = torch.mode(y_preds, dim=0).values
            conf = (final_pred == y_preds).float().mean(axis=0)

            results['conf'].append(conf)
            results['y_pred'].append(final_pred)
            results['y_true'].append(y.cpu())

        for key, value in results.items():
            results[key] = torch.concat(value, dim=0)

        results['acc'] = (results['y_pred'] == results['y_true']).float().mean().item()

        return results

    def fit_step(self, x, y, optimiser):
        x = x.flatten(1)
        y = F.one_hot(y, self.y_dim).float().to(self.device)
        return super().fit_step(x, y, optimiser)

    def fit(self, train_loader, val_loader):
        super().fit(train_loader, val_loader)

        filename = self.save_dir / 'best.pt'
        if os.path.exists(filename):
            print(f"  -> loading best weights from {filename}...")
            data = torch.load(filename, map_location=self.device, weights_only=True)
            self.velocity_model.load_state_dict(data['velocity_model'])
 
    def validate(self, epoch, val_loader):
        self.velocity_model.eval()

        acc = self.evaluate_classification(val_loader)['acc']
        self.history.setdefault('acc', []).append(acc)

        if self.save_dir is not None:
            if ('best_acc' not in self.history or acc > self.history['best_acc']):
                self.history['best_acc'] = acc
                save_file = self.save_dir / 'best.pt'
                torch.save({
                    'velocity_model': self.velocity_model.state_dict(),
                }, save_file)

            if epoch % self.gen_every == 0 or epoch == self.n_epochs:
                self.evaluate_generation(save_file=f'generated_epoch_{epoch:04d}.png')

        return f"| acc={acc:.3f}"
