import torch
import numpy as np

def denormalise_for_display(x, target_mean=0.45):
    B = len(x)
    
    if target_mean is not None:
        # rough [0, 1] range first — global, not per channel
        x_min = x.flatten(1).min(dim=1).values.view(B,1,1,1)
        x = x - x_min
        x_max = x.flatten(1).max(dim=1).values.view(B,1,1,1)
        x = x / (x_max + 1e-8)

        # global gamma to hit target mean brightness
        mean = x.flatten(1).mean(dim=1)
        I = mean > 1e-6
        gamma = torch.log(torch.tensor(target_mean)) / \
                torch.log(mean[I].clamp(1e-6, 1 - 1e-6))
        x[I] = x[I].pow(gamma.clamp(0.1, 10).view(torch.sum(I),1,1,1))

    return x.clamp(0, 1)

def compute_ece(conf, correct, n_bins=10):
    bins = np.linspace(0, 1, n_bins + 1)
    ece = 0.0

    for i in range(n_bins):
        if i == n_bins - 1:
            mask = (conf >= bins[i]) & (conf <= bins[i+1])
        else:
            mask = (conf >= bins[i]) & (conf < bins[i+1])

        if np.any(mask):
            bin_acc = correct[mask].mean()
            bin_conf = conf[mask].mean()

            ece += (mask.sum() / len(conf)) * abs(bin_acc - bin_conf)

    return ece