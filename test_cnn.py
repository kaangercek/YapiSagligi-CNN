import os
import random
import argparse

import matplotlib
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset, random_split
from torchvision import datasets, transforms

from sklearn.metrics import (
    confusion_matrix,
    ConfusionMatrixDisplay,
    classification_report,
    accuracy_score,
)


# ================================
# 1) Model tanımı (train ile aynı olmalı)
# ================================
class SimpleCNN(nn.Module):
    def __init__(self, num_classes: int = 2):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),

            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),
        )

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


def parse_args():
    parser = argparse.ArgumentParser(description="Surface Crack Detection - SimpleCNN (PyTorch) - TEST")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=os.path.join(os.path.dirname(__file__), "outputs", "model.pth"),
        help="Kaydedilen model checkpoint yolu (varsayılan: outputs/model.pth)",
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
    args = parse_args()

    # ================================
    # 2) Matplotlib ayarı (GUI bloklamasın)
    # ================================
    if not args.show_plots:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # ================================
    # 3) Cihaz seçimi
    # ================================
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Kullanılan cihaz: {device}")

    # ================================
    # 4) Checkpoint yükleme
    # ================================
    if not os.path.exists(args.checkpoint):
        raise FileNotFoundError(
            "Checkpoint dosyası bulunamadı: "
            f"{args.checkpoint}\n\n"
            "Önce modeli eğitip kaydetmelisin. Örnek:\n"
            "  python train_cnn.py --samples-per-class 500\n\n"
            "Sonra test çalıştır:\n"
            "  python test_cnn.py\n"
        )

    checkpoint = torch.load(args.checkpoint, map_location=device)

    class_names = checkpoint.get("class_names", ["Negative", "Positive"])
    seed = int(checkpoint.get("seed", 42))
    samples_per_class = checkpoint.get("samples_per_class", 500)

    # Seed: test split'in train ile aynı olması için
    random.seed(seed)
    torch.manual_seed(seed)

    print(f"Checkpoint: {args.checkpoint}")
    print(f"Sınıf isimleri: {class_names}")
    print(f"Seed: {seed} | samples_per_class: {samples_per_class}")

    # ================================
    # 5) Veri hazırlama (train ile aynı transform + aynı split mantığı)
    # ================================
    dataset_dir = os.path.join(os.path.dirname(__file__), "dataset")

    transform = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )

    base_dataset = datasets.ImageFolder(root=dataset_dir, transform=transform)
    print("Toplam örnek sayısı:", len(base_dataset))

    # Hızlı mod kullanıldıysa test tarafında da aynı örnekleri seçebilmek için aynı sampling'i tekrar uyguluyoruz.
    # Tam veri ile eğitim yapıldıysa samples_per_class genelde -1 olur.
    if samples_per_class == -1:
        samples_per_class = None

    full_dataset = base_dataset
    if samples_per_class is not None:
        rng = random.Random(seed)
        indices_by_class = {class_idx: [] for class_idx in range(len(class_names))}

        for idx, (_, class_idx) in enumerate(base_dataset.samples):
            indices_by_class[class_idx].append(idx)

        selected_indices = []
        for class_idx, indices in indices_by_class.items():
            selected_indices.extend(rng.sample(indices, int(samples_per_class)))

        rng.shuffle(selected_indices)
        full_dataset = Subset(base_dataset, selected_indices)
        print(f"Hızlı mod aktif: Her sınıftan {samples_per_class} örnek seçildi.")
        print("Yeni toplam örnek sayısı:", len(full_dataset))

    # Train/Val/Test split (train ile aynı oranlar)
    train_ratio = 0.70
    val_ratio = 0.15

    total_size = len(full_dataset)
    train_size = int(total_size * train_ratio)
    val_size = int(total_size * val_ratio)
    test_size = total_size - train_size - val_size

    generator = torch.Generator().manual_seed(seed)
    _, _, test_dataset = random_split(full_dataset, [train_size, val_size, test_size], generator=generator)

    print(f"Test: {len(test_dataset)}")

    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
    )

    # ================================
    # 6) Modeli kur ve ağırlıkları yükle
    # ================================
    model = SimpleCNN(num_classes=len(class_names)).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    # ================================
    # 7) Test değerlendirmesi
    # ================================
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            preds = torch.argmax(outputs, dim=1)

            all_preds.extend(preds.cpu().numpy().tolist())
            all_labels.extend(labels.cpu().numpy().tolist())

    test_acc = accuracy_score(all_labels, all_preds)
    print(f"Test Accuracy: {test_acc:.4f}")

    report = classification_report(all_labels, all_preds, target_names=class_names, digits=4)
    print("\nTest Classification Report:\n")
    print(report)

    cm = confusion_matrix(all_labels, all_preds)

    # ================================
    # 8) Çıktıları kaydet
    # ================================
    output_dir = os.path.join(os.path.dirname(__file__), "outputs")
    os.makedirs(output_dir, exist_ok=True)

    with open(os.path.join(output_dir, "test_report.txt"), "w", encoding="utf-8") as f:
        f.write(f"Test Accuracy: {test_acc:.4f}\n\n")
        f.write("Test Classification Report:\n")
        f.write(report)

    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
    plt.figure(figsize=(6, 6))
    disp.plot(cmap=plt.cm.Blues, values_format="d")
    plt.title("Confusion Matrix (Test)")
    plt.savefig(os.path.join(output_dir, "confusion_matrix.png"), dpi=150)

    if args.show_plots:
        plt.show()
    else:
        plt.close()


if __name__ == "__main__":
    main()
