
import torch
from model import ImmaPureCCTVNet

model = ImmaPureCCTVNet(num_classes=7)
total_params = sum(p.numel() for p in model.parameters())
trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"📊 إجمالي المعلمات الهندسية بدقة: {total_params:,}")
print(f"🛠️  المعلمات القابلة للتدريب: {trainable_params:,}")
print(f"💾 الحجم التقريبي للنموذج (MB): {total_params * 4 / (1024 ** 2):.4f}")
