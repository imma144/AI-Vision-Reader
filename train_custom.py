import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import os
import time

from model import ImmaPureCCTVNet


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def train_pure_model(data_dir="data", epochs=30, batch_size=16, lr=0.0005):
    print("===============================================================")
    print("🚀 ImmaPureCCTVNet - Calibrated Pure Custom Training Script 🚀")
    print("===============================================================")
    data_transforms = {
        'train': transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=15),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ]),
        'val': transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ]),
    }

    if not os.path.exists(data_dir):
        print(f"❌ خطأ: المجلد '{data_dir}' غير موجود!")
        return

    full_dataset = datasets.ImageFolder(root=data_dir)
    classes = full_dataset.classes
    num_classes = len(classes)
    print(f"✅ الفئات المكتشفة: {classes}")
    print(f"📦 إجمالي الصور المتوفرة: {len(full_dataset)}")
    generator = torch.Generator().manual_seed(42)
    train_size = int(0.8 * len(full_dataset))
    val_size = len(full_dataset) - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(
        full_dataset, [train_size, val_size], generator=generator
    )
    train_dataset.dataset.transform = data_transforms['train']
    val_dataset.dataset.transform = data_transforms['val']

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ImmaPureCCTVNet(num_classes=num_classes).to(device)

    print(f"📊 إجمالي عدد المعلمات: {count_parameters(model):,}")

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)

    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=2)

    best_acc = 0.0

    for epoch in range(epochs):
        start_time = time.time()
        print(f"\nالجلسة {epoch+1}/{epochs}")
        print("-" * 30)

        model.train()
        running_loss = 0.0
        running_corrects = 0

        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(inputs)
            _, preds = torch.max(outputs, 1)
            loss = criterion(outputs, labels)

            loss.backward()
            optimizer.step()

            running_loss += loss.item() * inputs.size(0)
            running_corrects += torch.sum(preds == labels.data)

        epoch_loss = running_loss / train_size
        epoch_acc = (running_corrects.double() / train_size) * 100
        print(f"⚙️ [التدريب] الخسارة: {epoch_loss:.4f} | الدقة: {epoch_acc:.2f}%")

        model.eval()
        val_loss = 0.0
        val_corrects = 0

        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                outputs = model(inputs)
                _, preds = torch.max(outputs, 1)
                loss = criterion(outputs, labels)

                val_loss += loss.item() * inputs.size(0)
                val_corrects += torch.sum(preds == labels.data)

        val_loss = val_loss / val_size
        val_acc = (val_corrects.double() / val_size) * 100
        print(f"🔍 [التحقق] الخسارة: {val_loss:.4f} | الدقة: {val_acc:.2f}%")

        scheduler.step(val_acc)

        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), "imma_pure_model.pt")
            print("💾 تم حفظ أفضل نموذج مستقر بنجاح!")

        print(f"⏳ زمن الجلسة: {time.time() - start_time:.2f} ثانية")

    print(f"\n🎉 اكتمل التدريب المعاير! أعلى دقة تحقق مستقرة: {best_acc:.2f}%")


if __name__ == "__main__":
    train_pure_model(data_dir="data", epochs=50, batch_size=32, lr=0.0004)
