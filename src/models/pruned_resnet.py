import torch
import torch.nn as nn


def conv3x3(in_planes, out_planes, stride=1):
    return nn.Conv2d(in_planes, out_planes, kernel_size=3, stride=stride, padding=1, bias=False)


class PrunedBasicBlock(nn.Module):
    def __init__(self, in_planes, out_conv1, out_conv2, stride=1):
        super(PrunedBasicBlock, self).__init__()
        self.conv1 = conv3x3(in_planes, out_conv1, stride)
        self.bn1 = nn.BatchNorm2d(out_conv1)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = conv3x3(out_conv1, out_conv2)
        self.bn2 = nn.BatchNorm2d(out_conv2)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != out_conv2:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, out_conv2, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_conv2)
            )

    def forward(self, x):
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        out = self.relu(out)
        return out


class PrunedResNet18(nn.Module):
    def __init__(self, config):
        super(PrunedResNet18, self).__init__()
        # بررسی حذف لایه اول (Layer Collapse)
        if config['conv1'] > 0:
            self.conv1 = nn.Conv2d(3, config['conv1'], kernel_size=3, stride=1, padding=1, bias=False)
            self.bn1 = nn.BatchNorm2d(config['conv1'])
            current_in = config['conv1']
        else:
            self.conv1 = nn.Identity()  # لایه حذف شده طبق خروجی فاز 4
            self.bn1 = nn.Identity()
            current_in = 3  # ورودی مستقیماً به بلاک بعدی می‌رود

        self.relu = nn.ReLU(inplace=True)

        # ساخت لایه‌ها بر اساس کانال‌های باقی‌مانده در فایل Config
        self.layer1 = self._make_layer(config, 'layer1', current_in, [1])
        current_in = config['layer1.1.conv2']
        self.layer2 = self._make_layer(config, 'layer2', current_in, [1, 2])
        current_in = config['layer2.1.conv2']
        self.layer3 = self._make_layer(config, 'layer3', current_in, [1, 2])
        current_in = config['layer3.1.conv2']
        self.layer4 = self._make_layer(config, 'layer4', current_in, [1, 2])

        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(config['layer4.1.conv2'], 10)

    def _make_layer(self, config, layer_name, in_planes, strides):
        layers = []
        for i, stride in enumerate(strides):
            out1 = config[f'{layer_name}.{i}.conv1']
            out2 = config[f'{layer_name}.{i}.conv2']
            layers.append(PrunedBasicBlock(in_planes, out1, out2, stride))
            in_planes = out2
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        return x