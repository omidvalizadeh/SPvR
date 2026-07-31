import torch.nn as nn
from torchvision.models import resnet18


def get_resnet18_cifar(num_classes: int = 10):
    """
    ResNet18 مناسب CIFAR-10:
    - conv1: 3x3 stride=1
    - maxpool حذف می‌شود
    - fc برای num_classes تنظیم می‌شود
    """
    model = resnet18(weights=None)

    # Adjust for CIFAR resolution
    model.conv1 = nn.Conv2d(
        3, 64, kernel_size=3, stride=1, padding=1, bias=False
    )
    model.maxpool = nn.Identity()

    # Adjust classifier
    model.fc = nn.Linear(model.fc.in_features, num_classes)

    return model
