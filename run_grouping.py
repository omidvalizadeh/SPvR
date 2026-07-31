import torch
from src.models.resnet import get_resnet18_cifar
from src.data_loader import get_ranking_subset
from src.core.grouping import GroupingModule

# ۱. تنظیمات دستگاه
device = 'cuda' if torch.cuda.is_available() else 'cpu'

# ۲. بارگذاری مدل "بهترین" که در فاز اول ساختید
model = get_resnet18_cifar().to(device)
checkpoint = torch.load('checkpoints/baseline/best.pth', map_location=device)
#model.load_state_dict(checkpoint) # یا checkpoint['model_state_dict'] بسته به نحوه ذخیره شما
model.load_state_dict(checkpoint['model_state_dict'])



# ۳. آماده‌سازی زیرمجموعه ۵۰۰ تایی برای رتبه‌بندی طبق مقاله
ranking_loader = get_ranking_subset(samples_per_class=50)

# ۴. اجرای ماژول گروه‌بندی (فاز دوم)
# d=2 برای CIFAR10 طبق جدول پارامترهای مقاله
d = 2
grouper = GroupingModule(model, d, device)
layer_groups = grouper.generate_groups(ranking_loader)

# ۵. مشاهده خروجی
print("✅ فاز دوم با موفقیت انجام شد.")
for layer_name, groups in list(layer_groups.items())[:3]: # نمایش ۳ لایه اول برای تست
    #print(f"Layer: {layer_name} | Number of Groups: {len(groups)} | Group Size: {len(groups)}")
    print(
        f"Layer: {layer_name} | Number of Groups: {len(groups)} | "
        f"First Group Size: {len(groups[0]) if groups else 0}"
    )
# ذخیره گروه‌ها برای استفاده در فاز سوم (Ranking)
torch.save(layer_groups, 'checkpoints/layer_groups.pth')