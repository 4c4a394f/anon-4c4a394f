import torch

class MLP(torch.nn.Module):
    def __init__(self, n_inputs, layer_sizes: list[int], device: str = 'cpu'):
        super().__init__()
        self.n_inputs = n_inputs
        self.device = device
        layer_input_size = n_inputs+1
        self.layers = torch.nn.ModuleList()
        for units in layer_sizes:
            self.layers.append(torch.nn.Linear(layer_input_size, units))
            layer_input_size = units

        self.final = torch.nn.Linear(layer_input_size, n_inputs)
        self.to(self.device)

    def forward(self, x, t):
        t = t.unsqueeze(1)
        h = torch.concat([x, t], dim=1)
  
        for layer in self.layers:
            h = layer(h)
            h = torch.nn.functional.silu(h)

        v = self.final(h)

        return v

class JointMLP(MLP):
    def __init__(self, n_inputs_x, n_inputs_y, layer_sizes: list[int], device: str = 'cpu'):
        super().__init__(n_inputs_x + n_inputs_y, layer_sizes, device)
        self.n_inputs_x = n_inputs_x

    def forward(self, x, y, t):

        h = torch.concat([x, y], dim=1)
        v = super().forward(h, t)

        return v[:,:self.n_inputs_x], v[:,self.n_inputs_x:]