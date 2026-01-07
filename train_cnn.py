import os
import random
import argparse

import matplotlib
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset, random_split
from torchvision import datasets, transforms

import time




def parse_args():
    # ================================
    # 0) Komut satırı argümanları
    # ================================
    # PowerShell/terminal içinde "SAMPLES_PER_CLASS = 500" yazmak Python kodunu değiştirmez.
    # Bunun yerine script'i parametre ile çalıştırıyoruz:
    #   python train_cnn.py --samples-per-class 500
    # Tam veri ile:
    #   python train_cnn.py --samples-per-class -1
    parser = argparse.ArgumentParser(description="Surface Crack Detection - SimpleCNN (PyTorch) - TRAIN")
    parser.add_argument(
        "--samples-per-class",
        type=int,
        default=500,
        help="Hızlı mod için her sınıftan kaç örnek alınacağı. Tam veri için -1 ver.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=10,
        help="Epoch sayısı (varsayılan: 10)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Batch size (varsayılan: 32)",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=0,
        help="DataLoader worker sayısı. Windows'ta 0 daha stabil olabilir.",
    )
    parser.add_argument(
        "--show-plots",
        action="store_true",
        help="Grafikleri ekranda göstermek için kullan (plt.show). Varsayılan: dosyaya kaydeder.",
    )
    return parser.parse_args()


def main():
    # ================================
    # 1) Tekrarlanabilirlik (Reproducibility)
    # ================================
    # Aynı kodu tekrar çalıştırdığında benzer sonuçlar almak için seed ayarlıyoruz.
    SEED = 42
    random.seed(SEED)
    torch.manual_seed(SEED)

    args = parse_args()

    # Eğer --show-plots verilmezse, matplotlib GUI açmasın (terminali bloklamasın) diye Agg backend kullanıyoruz.
    if not args.show_plots:
        matplotlib.use("Agg")

    import matplotlib.pyplot as plt

    # ================================
    # 2) Cihaz seçimi (GPU varsa CUDA)
    # ================================
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Kullanılan cihaz: {device}")

    # Eğer CUDA kullanıyorsan, sabit input boyutlarında (224x224) cuDNN benchmark genelde hız kazandırır.
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True

    # ================================
    # 3) Veri yolu ve dönüşümler (Transforms)
    # ================================
    # Dataset klasör yapısı şu şekilde olmalı:
    # dataset/
    #   Positive/
    #   Negative/
    # ImageFolder bu yapıyı otomatik olarak sınıf etiketlerine çevirir.
    DATASET_DIR = os.path.join(os.path.dirname(__file__), "dataset")

    # Resimleri 224x224 yapıyoruz, tensora çeviriyoruz ve normalize ediyoruz.
    # Normalize değerleri ImageNet'e göre seçilmiştir; transfer learning yapmasak bile genelde iyi çalışır.
    transform = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )

    # ImageFolder: klasör isimlerini sınıf olarak alır.
    # Örn: Negative=0, Positive=1 (alfabetik sıralamaya göre)
    base_dataset = datasets.ImageFolder(root=DATASET_DIR, transform=transform)
    class_names = base_dataset.classes
    print("Sınıf isimleri:", class_names)
    print("Toplam örnek sayısı:", len(base_dataset))

    # ================================
    # 3.1) Hızlı deneme modu (dataset'i küçültme)
    # ================================
    # Tam veri ile eğitmek için -1 ver (script argümanı olarak).
    SAMPLES_PER_CLASS = None if args.samples_per_class == -1 else args.samples_per_class
    full_dataset = base_dataset

    if SAMPLES_PER_CLASS is not None:
        rng = random.Random(SEED)
        indices_by_class = {class_idx: [] for class_idx in range(len(class_names))}

        for idx, (_, class_idx) in enumerate(base_dataset.samples):
            indices_by_class[class_idx].append(idx)

        selected_indices = []
        for class_idx, indices in indices_by_class.items():
            if len(indices) < SAMPLES_PER_CLASS:
                raise ValueError(
                    f"Sınıf {class_names[class_idx]} için yeterli örnek yok: "
                    f"istenen={SAMPLES_PER_CLASS}, mevcut={len(indices)}"
                )
            selected_indices.extend(rng.sample(indices, SAMPLES_PER_CLASS))

        rng.shuffle(selected_indices)
        full_dataset = Subset(base_dataset, selected_indices)
        print(f"Hızlı mod aktif: Her sınıftan {SAMPLES_PER_CLASS} örnek seçildi.")
        print("Yeni toplam örnek sayısı:", len(full_dataset))

    # ================================
    # 4) Train/Val/Test bölme
    # ================================
    train_ratio = 0.70
    val_ratio = 0.15

    total_size = len(full_dataset)
    train_size = int(total_size * train_ratio)
    val_size = int(total_size * val_ratio)
    test_size = total_size - train_size - val_size

    generator = torch.Generator().manual_seed(SEED)
    train_dataset, val_dataset, _ = random_split(
        full_dataset, [train_size, val_size, test_size], generator=generator
    )

    print(f"Train: {len(train_dataset)} | Val: {len(val_dataset)} | Test: {test_size}")

    # ================================
    # 5) DataLoader
    # ================================
    BATCH_SIZE = args.batch_size
    NUM_WORKERS = args.num_workers
    PIN_MEMORY = device.type == "cuda"

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=PIN_MEMORY,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=PIN_MEMORY,
    )

    # ================================
    # 6) Model
    # ================================
    model = SimpleCNN(num_classes=2).to(device)

    # ================================
    # 7) Kayıp fonksiyonu ve optimizer
    # ================================
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-3)

    # ================================
    # 8) Eğitim
    # ================================
    EPOCHS = args.epochs
    train_losses = []
    val_losses = []
    train_accuracies = []
    val_accuracies = []

    print("İlk batch okunuyor (kontrol)...", flush=True)
    t0 = time.time()
    images0, labels0 = next(iter(train_loader))
    print(
        f"İlk batch OK | images: {tuple(images0.shape)} | labels: {tuple(labels0.shape)} | süre: {time.time() - t0:.2f}s",
        flush=True,
    )

    for epoch in range(1, EPOCHS + 1):
        model.train()
        running_loss = 0.0
        running_acc = 0.0
        total_batches = 0

        log_every = max(1, len(train_loader) // 5)
        epoch_t0 = time.time()

        for batch_idx, (images, labels) in enumerate(train_loader, start=1):
            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            running_acc += accuracy_from_logits(outputs, labels)
            total_batches += 1

            if batch_idx % log_every == 0 or batch_idx == 1 or batch_idx == len(train_loader):
                print(
                    f"Epoch {epoch}/{EPOCHS} | Batch {batch_idx}/{len(train_loader)} | Loss: {loss.item():.4f}",
                    flush=True,
                )

        epoch_train_loss = running_loss / total_batches
        epoch_train_acc = running_acc / total_batches
        train_losses.append(epoch_train_loss)
        train_accuracies.append(epoch_train_acc)

        model.eval()
        running_loss = 0.0
        running_acc = 0.0
        total_batches = 0

        with torch.no_grad():
            for images, labels in val_loader:
                images = images.to(device)
                labels = labels.to(device)

                outputs = model(images)
                loss = criterion(outputs, labels)
                running_loss += loss.item()
                running_acc += accuracy_from_logits(outputs, labels)
                total_batches += 1

        epoch_val_loss = running_loss / total_batches
        epoch_val_acc = running_acc / total_batches
        val_losses.append(epoch_val_loss)
        val_accuracies.append(epoch_val_acc)

        print(
            f"Epoch [{epoch}/{EPOCHS}] "
            f"Train Loss: {epoch_train_loss:.4f} | Train Acc: {epoch_train_acc:.4f} || "
            f"Val Loss: {epoch_val_loss:.4f} | Val Acc: {epoch_val_acc:.4f}",
            flush=True,
        )

        print(f"Epoch süre: {time.time() - epoch_t0:.1f}s", flush=True)

    # ================================
    # 9) Eğitim grafikleri (Loss ve Accuracy)
    # ================================
    output_dir = os.path.join(os.path.dirname(__file__), "outputs")
    os.makedirs(output_dir, exist_ok=True)

    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.plot(train_losses, label="Train Loss")
    plt.plot(val_losses, label="Val Loss")
    plt.title("Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(train_accuracies, label="Train Accuracy")
    plt.plot(val_accuracies, label="Val Accuracy")
    plt.title("Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "loss_accuracy.png"), dpi=150)

    if args.show_plots:
        plt.show()
    else:
        plt.close()

    # ================================
    # 10) Modeli kaydetme (Checkpoint)
    # ================================
    checkpoint_path = os.path.join(output_dir, "model.pth")
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "class_names": class_names,
            "seed": SEED,
            "samples_per_class": args.samples_per_class,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
        },
        checkpoint_path,
    )
    print(f"Model kaydedildi: {checkpoint_path}", flush=True)


# ================================
# 6) Basit ama etkili CNN modeli
# ================================
# İstenen katmanlar: Conv2d, MaxPool, Dropout
class SimpleCNN(nn.Module):
    def __init__(self, num_classes: int = 2):
        super().__init__()

        # Feature extractor (evrişim blokları)
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),  # 224 -> 112

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),  # 112 -> 56

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),  # 56 -> 28

            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),  # 28 -> 14
        )

        # Classifier (tam bağlı katmanlar)
        # 224 -> 112 -> 56 -> 28 -> 14 olduğu için uzamsal boyut 14x14 kalır.
        self.classifier = nn.Sequential(
            nn.Dropout(p=0.5),
            nn.Linear(256 * 14 * 14, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.3),
            nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x


def accuracy_from_logits(logits: torch.Tensor, labels: torch.Tensor) -> float:
    # Logits -> tahmin edilen sınıf
    preds = torch.argmax(logits, dim=1)
    correct = (preds == labels).sum().item()
    return correct / labels.size(0)


if __name__ == "__main__":
    main()
