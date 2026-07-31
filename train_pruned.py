import torch
import torch.nn as nn
import torch.optim as optim
from src.data_loader import get_dataloaders
from src.models.pruned_resnet import PrunedResNet18
from tqdm import tqdm

# ۱. تنظیمات
device = 'cuda' if torch.cuda.is_available() else 'cpu'
config = torch.load('checkpoints/pruned_config.pth')

# ۲. ساخت مدل فیزیکی با ابعاد جدید و Re-initialization خودکار
model = PrunedResNet18(config).to(device)
print(f"🚀 Training Pruned Model From Scratch (TFS)...")
print(f"Total Params in Pruned Model: {sum(p.numel() for p in model.parameters()):,}")

# ۳. تنظیمات آموزشی مشابه Baseline (بخش 4.3 مقاله)
trainloader, testloader = get_dataloaders(batch_size=128)
criterion = nn.CrossEntropyLoss()
optimizer = optim.SGD(model.parameters(), lr=0.1, momentum=0.9, weight_decay=5e-4)
scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=200)

best_acc = 0
for epoch in range(200):
    model.train()
    loop = tqdm(trainloader, leave=False, desc=f"Epoch {epoch + 1}/200")
    for inputs, labels in loop:
        inputs, labels = inputs.to(device), labels.to(device)
        optimizer.zero_grad()
        loss = criterion(model(inputs), labels)
        loss.backward()
        optimizer.step()

    # ارزیابی
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for inputs, labels in testloader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

    acc = 100. * correct / total
    scheduler.step()
    print(f"Epoch {epoch + 1}: Acc = {acc:.2f}% | Best = {best_acc:.2f}%")

    if acc > best_acc:
        best_acc = acc
        torch.save(model.state_dict(), 'checkpoints/pruned_model_final.pth')

print(f"✅ Final Pruned Accuracy: {best_acc:.2f}%")
