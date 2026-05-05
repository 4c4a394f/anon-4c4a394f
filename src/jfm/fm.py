import torch
import torch.nn.functional as F

from .jfm import JointFM

class FM(JointFM):
    
    def flow(self, x, n_steps, direction=1, keep=False): 
        B = len(x)
        dt = 1.0 / n_steps
        x_t = x.clone()

        if keep:
            x_all = [x_t]

        if direction == 1:
            t_start = 0.0
        elif direction == -1:
            t_start = 1.0
        else:
            raise RuntimeError("Flow direction must be in {-1,1}.")

        for i in range(n_steps):
            t_val = t_start + direction * i * dt
 
            t = torch.full((B,), t_val, device=self.device)

            v_x = self.velocity_model(x_t, t)
 
            x_t = self.step(x_t, direction*v_x, dt)
            if keep:
                x_all.append(x_t.clone())

        if keep:
            x = torch.stack(x_all)

        return x

    @torch.no_grad()
    def forward(self, x0, n_steps, keep=False):
        x1 = self.flow(x0, n_steps, direction=1, keep=keep)
        return x1

    @torch.no_grad()
    def reverse(self, x1, n_steps, keep=False):
        x0 = self.flow(x1, n_steps, direction=-1, keep=keep)
        return x0

    def fit_step(self, x, y, optimiser):
        B = len(x)

        z_0 = y
        z_1 = x

        # sample t
        t = torch.rand(B, device=self.device)

        # z: (x -> y as t increases)
        z_t, v_z_target = self.interpolate(z_0, z_1, t)              

        # forward pass
        v_z = self.velocity_model(z_t, t)

        loss = F.mse_loss(v_z, v_z_target)

        # optimise
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()

        return loss.item(), 0

