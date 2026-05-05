import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

class JointFM():

    def __init__(self, velocity_model, n_epochs=100, 
                batch_size=128, lr=1e-4,
                mean_x_0=0.0, sigma_x_0=1.0, 
                mean_y_1=0.0, sigma_y_1=1.0,
                save_dir = None, device='cpu'):
        self.velocity_model = velocity_model
        self.n_epochs = n_epochs
        self.batch_size = batch_size
        self.lr = lr
        self.mean_x_0 = mean_x_0
        self.sigma_x_0 = sigma_x_0
        self.mean_y_1 = mean_y_1
        self.sigma_y_1 = sigma_y_1
        self.save_dir = save_dir
        self.device = device

    def sample_prior(self, B, D, mean=0, sigma=1.0):
        """Gaussian prior."""
        noise = torch.randn(B, D) * sigma
        noise = noise + mean
        return noise

    def sample_prior_like(self, z, mean=0, sigma=1.0):
        B, D = z.shape
        return self.sample_prior(B, D, mean, sigma)

    def interpolate(self, z_0, z_1, t):
        """Linear interpolation. Returns (z_t, v_t)."""
        t = t.view(-1, 1)

        z_t = (1 - t) * z_0 + t * z_1
        v_t = z_1 - z_0
        return z_t, v_t

    def step(self, z_t, v_z, dt):
        """Flow step."""
        return z_t + dt * v_z

    def flow(self, x, y, n_steps, direction=1, keep=False):
        B = len(x)
        dt = 1.0 / n_steps
        x_t = x.clone()
        y_t = y.clone()

        if keep:
            x_all = [x_t]
            y_all = [y_t]

        if direction == 1:
            t_start = 0.0
        elif direction == -1:
            t_start = 1.0
        else:
            raise RuntimeError("Flow direction must be in {-1,1}.")

        for i in range(n_steps):
            t_val = t_start + direction * i * dt

            t = torch.full((B,), t_val, device=self.device)

            v_x, v_y = self.velocity_model(x_t, y_t, t)

            x_t = self.step(x_t, direction*v_x, dt)
            y_t = self.step(y_t, direction*v_y, dt)

            if keep:
                x_all.append(x_t.clone())
                y_all.append(y_t.clone())

        if keep:
            x_t = torch.stack(x_all)
            y_t = torch.stack(y_all)

        return x_t, y_t

    @torch.no_grad()
    def forward(self, x0, y0, n_steps, keep=False):
        return self.flow(x0, y0, n_steps, direction=1, keep=keep) 

    @torch.no_grad()
    def reverse(self, x1, y1, n_steps, keep=False):
        return self.flow(x1, y1, n_steps, direction=-1, keep=keep)

    def fit_step(self, x, y, optimiser):
        """
        Single training step.
        velocity model: takes (x_t, y_t, t) -> (v_x, v_y)
            x_t: (B, D) 
            y_t: (B, K) 
            t:   (B,)
        """
        B = len(x)

        # sample priors
        x_0 = self.sample_prior_like(x, self.mean_x_0, self.sigma_x_0).to(self.device)
        y_1 = self.sample_prior_like(y, self.mean_y_1, self.sigma_y_1).to(self.device)

        x_1 = x
        y_0 = y

        # sample t
        t = torch.rand(B, device=self.device)

        # x: (noisy->clean as t increases)
        x_t, v_x_target = self.interpolate(x_0, x_1, t)

        # y: (clean->noisy as t increases)
        y_t, v_y_target = self.interpolate(y_0, y_1, t)

        # forward pass
        v_x, v_y = self.velocity_model(x_t, y_t, t)

        # losses
        loss_x = F.mse_loss(v_x, v_x_target)
        loss_y = F.mse_loss(v_y, v_y_target)

        loss = loss_x + loss_y

        # optimise
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()

        return loss_x.item(), loss_y.item()

    def fit_epoch(self, train_loader, optimiser):
        """
        Single training epoch.
        """

        self.velocity_model.train()
        total_x, total_y = 0, 0

        for x, y in tqdm(train_loader, delay=10):
            x = x.to(self.device)
            y = y.to(self.device)

            lx, ly = self.fit_step(x, y, optimiser)

            total_x += lx
            total_y += ly

        n = len(train_loader)
        return total_x / n, total_y / n

    def fit(self, train_data, val_data=None):
        """
        Training.
        """
        if self.save_dir is not None:
            self.save_dir.mkdir(exist_ok=True)


        if isinstance(train_data, torch.utils.data.dataset.Dataset):
            batch_size = self.batch_size
            if batch_size > len(train_data):
                batch_size = len(train_data)

            train_loader = DataLoader(train_data, 
                                      batch_size=batch_size,
                                      shuffle=True, 
                                      drop_last=True, )
        else:
            train_loader = train_data

        val_loader = None
        if val_data is not None:
            if isinstance(val_data, torch.utils.data.Dataset):
                batch_size = self.batch_size
                if batch_size > len(val_data):
                    batch_size = len(val_data)
                val_loader = DataLoader(val_data, 
                                        batch_size=batch_size,
                                        shuffle=False, drop_last=True)
            else:
                val_loader = val_data


        optimiser = torch.optim.AdamW(self.velocity_model.parameters(),
                                      lr=self.lr)

        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimiser, T_max=self.n_epochs
        )

        self.history = {
            'loss_x': [], 'loss_y': [],
        }

        print(f"Model params: {sum(p.numel() for p in self.velocity_model.parameters()):,}")
        epoch_start = 1
        if self.save_dir is not None:
            checkpoints = sorted(self.save_dir.glob('checkpoint_epoch_*.pt'))
            if checkpoints:
                print(f"  -> loading model from {checkpoints[-1]}...")
                data = torch.load(checkpoints[-1], map_location=self.device, weights_only=False)
                epoch_start = data['epoch']+1
                self.velocity_model.load_state_dict(data['velocity_model'])
                optimiser.load_state_dict(data['optimiser'])
                scheduler.load_state_dict(data['scheduler'])
                self.history = data['history']

        if epoch_start <= self.n_epochs:
            print(f"Training...")

            for epoch in range(epoch_start, self.n_epochs+1):
                loss_x, loss_y = self.fit_epoch(train_loader, optimiser)
                scheduler.step()

                self.history['loss_x'].append(loss_x)
                self.history['loss_y'].append(loss_y)

                # validate — subclass extends this hook
                val_info = self.validate(epoch, val_loader) if val_loader is not None else ""

                print(f"Epoch {epoch:4d} | "
                    f"loss_x={loss_x:.3} loss_y={loss_y:.3} {val_info}")

            self.save_checkpoint(epoch, optimiser, scheduler)
        
        return self

    def save_checkpoint(self, epoch, optimiser, scheduler):
        if self.save_dir is None:
            return
        save_file = self.save_dir / f'checkpoint_epoch_{epoch:04d}.pt'
        torch.save({
            'epoch': epoch,
            'velocity_model': self.velocity_model.state_dict(),
            'optimiser': optimiser.state_dict(),
            'scheduler': scheduler.state_dict(),
            'history': self.history,
        }, save_file)
        print(f"  -> saved model to {save_file}")

    def validate(self, val_loader):
        """Override in subclasses. Base version does nothing — no inherent validation metric."""
        return ""
