import torch
from tqdm import tqdm


class GlobalRankingModule:
    def __init__(self, model, layer_groups, device):
        self.model = model
        self.layer_groups = layer_groups
        self.device = device
        self.named_modules = dict(self.model.named_modules())

    @torch.no_grad()
    def calculate_importance(self, dataloader):
        self.model.eval()
        importance_scores = []

        all_orig_probs = []
        all_orig_preds = []
        all_inputs = []

        print("Phase 3.1: Gathering baseline predictions...")
        for inputs, _ in dataloader:
            inputs = inputs.to(self.device)
            outputs = torch.softmax(self.model(inputs), dim=1)
            _, preds = torch.max(outputs, dim=1)

            all_orig_probs.append(outputs)
            all_orig_preds.append(preds)
            all_inputs.append(inputs)

        print("Phase 3.2: Calculating Global Ranking scores...")

        total_groups = sum(len(groups) for groups in self.layer_groups.values())
        pbar = tqdm(total=total_groups, desc="Ranking Groups")

        for layer_name, groups in self.layer_groups.items():
            layer = self.named_modules[layer_name]
            orig_weights = layer.weight.detach().clone()

            for group_idx, group in enumerate(groups):
                layer.weight[group] = 0.0
                group_importance = 0.0

                for inputs, orig_probs, orig_preds in zip(
                    all_inputs, all_orig_probs, all_orig_preds
                ):
                    masked_outputs = torch.softmax(self.model(inputs), dim=1)
                    masked_preds = torch.argmax(masked_outputs, dim=1)

                    indicator = (masked_preds != orig_preds).float()
                    q_idx = orig_preds.unsqueeze(1)

                    p_orig_q = orig_probs.gather(1, q_idx).squeeze(1)
                    p_masked_q = masked_outputs.gather(1, q_idx).squeeze(1)

                    loss_term = indicator + torch.abs(p_orig_q - p_masked_q)
                    group_importance += loss_term.sum().item()

                importance_scores.append({
                    'layer': layer_name,
                    'group_idx': group_idx,
                    'channels': group,
                    'score': group_importance,
                })

                layer.weight[group].copy_(orig_weights[group])
                pbar.update(1)

        pbar.close()
        importance_scores.sort(key=lambda x: x['score'])
        return importance_scores
