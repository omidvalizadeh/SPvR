import os
import torch
from src.models.resnet import get_resnet18_cifar
from src.data_loader import get_ranking_subset
from src.core.ranking import GlobalRankingModule


def main():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Device: {device}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    os.makedirs('checkpoints', exist_ok=True)

    model = get_resnet18_cifar().to(device)
    checkpoint = torch.load('checkpoints/baseline/best.pth', map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])

    layer_groups = torch.load('checkpoints/layer_groups.pth', map_location='cpu')

    ranking_loader = get_ranking_subset(samples_per_class=50)

    ranker = GlobalRankingModule(model, layer_groups, device)
    global_ranked_list = ranker.calculate_importance(ranking_loader)

    save_path = 'checkpoints/global_ranking.pth'
    torch.save(global_ranked_list, save_path)

    print(f"\nRanking complete. Saved to {save_path}")
    print("Top 5 Least Important Groups:")
    for i, g in enumerate(global_ranked_list[:5], start=1):
        print(
            f"Rank {i}: Layer {g['layer']} | "
            f"Group {g['group_idx']} | Score: {g['score']:.4f}"
        )


if __name__ == "__main__":
    main()
