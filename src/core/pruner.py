import torch
import torch.nn as nn


class SPvRPruner:
    def __init__(self, model, ranked_list, target_pruning_ratio):
        self.model = model
        self.ranked_list = ranked_list
        self.target_ratio = target_pruning_ratio
        self.total_params = sum(p.numel() for p in model.parameters())
        self.target_params = self.total_params * (1 - target_pruning_ratio)

    def get_pruning_plan(self):
        current_params = self.total_params
        pruned_groups = []

        for group_info in self.ranked_list:
            if current_params <= self.target_params:
                break

            layer_name = group_info['layer']
            channels = group_info['channels']

            layer = dict(self.model.named_modules())[layer_name]

            # Conv2d weight shape: [out_channels, in_channels, k_h, k_w]
            group_param_count = len(channels) * (
                layer.weight.shape[1] * layer.weight.shape[2] * layer.weight.shape[3]
            )

            pruned_groups.append(group_info)
            current_params -= group_param_count

        return pruned_groups

    def generate_new_config(self, pruned_groups):
        layer_configs = {}

        for name, m in self.model.named_modules():
            if isinstance(m, nn.Conv2d):
                layer_configs[name] = m.out_channels

        for group in pruned_groups:
            layer_configs[group['layer']] -= len(group['channels'])

        return layer_configs
