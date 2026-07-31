import os
import torch
from src.models.resnet import get_resnet18_cifar
from src.core.pruner import SPvRPruner


def main():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Device: {device}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    os.makedirs('checkpoints', exist_ok=True)

    model = get_resnet18_cifar().to(device)
    ranked_list = torch.load('checkpoints/global_ranking.pth', map_location='cpu')

    pruning_ratio = 0.70
    pruner = SPvRPruner(model, ranked_list, pruning_ratio)

    pruned_groups = pruner.get_pruning_plan()
    new_config = pruner.generate_new_config(pruned_groups)

    print(f"✅ Pruning Plan Generated for {pruning_ratio * 100}% reduction.")
    print("\n--- New Architecture Sample ---")
    for layer, channels in list(new_config.items())[:5]:
        print(f"Layer: {layer} | Remaining Channels: {channels}")

    torch.save(new_config, 'checkpoints/pruned_config.pth')
    print("Saved to checkpoints/pruned_config.pth")


if __name__ == "__main__":
    main()
