import torch
import numpy as np


def reduce_tensor(S):
    """
    S: (N, C, H, W) -> (N, C)
    """
    return torch.sum(torch.abs(S), dim=(2, 3))


def compute_correlation_matrix(S):
    """
    S: (N, C)
    خروجی: (C, C)
    """
    n = S.shape[0]

    S_mean = torch.mean(S, dim=0, keepdim=True)
    S_bar = S - S_mean

    gram = torch.matmul(S_bar.t(), S_bar)
    diag_vals = torch.diag(gram).clamp(min=1e-8)

    inv_sqrt_diag = torch.diag(1.0 / torch.sqrt(diag_vals))
    S_hat = torch.matmul(S_bar, inv_sqrt_diag) * (1.0 / np.sqrt(n))

    return torch.matmul(S_hat.t(), S_hat)


def grouping_algorithm(C, d):
    """
    C: (num_filters, num_filters)
    d: group size
    """
    m = C.shape[0]
    G = []
    Q = list(range(m))
    C_working = C.clone()

    while len(Q) >= d:
        j = Q[0]
        row_vals = C_working[j, Q]
        _, topk_idx = torch.topk(row_vals, d)
        T = [Q[idx] for idx in topk_idx.tolist()]

        G.append(T)

        for idx in T:
            if idx in Q:
                Q.remove(idx)

        C_working[T, :] = -float("inf")
        C_working[:, T] = -float("inf")

    if Q:
        G.append(Q)

    return G


class GroupingModule:
    def __init__(self, model, d, device):
        self.model = model
        self.d = d
        self.device = device
        self.activations = {}
        self.hooks = []

    def _get_activation(self, name):
        def hook(module, inputs, output):
            self.activations[name] = output.detach()
        return hook

    def generate_groups(self, dataloader):
        self.model.eval()

        for name, layer in self.model.named_modules():
            if isinstance(layer, torch.nn.Conv2d):
                self.hooks.append(
                    layer.register_forward_hook(self._get_activation(name))
                )

        accumulated_S = {}

        with torch.no_grad():
            for inputs, _ in dataloader:
                inputs = inputs.to(self.device)
                self.model(inputs)

                for name, output in self.activations.items():
                    reduced = reduce_tensor(output)
                    accumulated_S.setdefault(name, []).append(reduced.cpu())

        for h in self.hooks:
            h.remove()
        self.hooks.clear()

        final_S = {
            name: torch.cat(tensors, dim=0)
            for name, tensors in accumulated_S.items()
        }

        layer_groups = {}
        for name, S in final_S.items():
            C = compute_correlation_matrix(S)
            groups = grouping_algorithm(C, self.d)
            layer_groups[name] = groups

        return layer_groups
