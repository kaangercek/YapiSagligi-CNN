import os
from datetime import datetime

from flask import Flask, render_template, request, send_from_directory
from werkzeug.utils import secure_filename

import torch
import torch.nn as nn
from PIL import Image
from torchvision import transforms


# ================================
# Flask Uygulaması
# ================================
# Bu dosya, eğitilmiş modeli (outputs/model.pth) kullanarak tek bir görsel üzerinde tahmin yapar.
# Arayüz: HTML + Bootstrap
app = Flask(__name__)


# ================================
# Ayarlar
# ================================
BASE_DIR = os.path.dirname(__file__)
OUTPUTS_DIR = os.path.join(BASE_DIR, "outputs")
UPLOADS_DIR = os.path.join(BASE_DIR, "uploads")

# Yüklenen dosyaları saklayacağımız klasörü oluşturuyoruz.
os.makedirs(UPLOADS_DIR, exist_ok=True)

# Varsayılan checkpoint yolu
DEFAULT_CHECKPOINT_PATH = os.path.join(OUTPUTS_DIR, "model.pth")

# Güvenlik için kabul edilen uzantılar
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg"}

# Modelin klasör isimleri Negative/Positive olsa bile, kullanıcı arayüzünde daha anlaşılır Türkçe etiketler gösteriyoruz.
LABEL_DISPLAY_MAP = {
    "Negative": "Çatlak Yok",
    "Positive": "Çatlak Var",
}


# ================================
# Model tanımı (train/test ile aynı olmalı)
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


# ================================
# Preprocess (224x224)
# ================================
# Eğitimde kullandığımız normalize değerleriyle aynı tutuldu.
transform = transforms.Compose(
    [
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ]
)


def allowed_file(filename: str) -> bool:
    # Dosya uzantısı kontrolü yaparak sadece görsel yüklenmesini sağlıyoruz.
    if "." not in filename:
        return False
    ext = filename.rsplit(".", 1)[1].lower()
    return ext in ALLOWED_EXTENSIONS


def load_model(checkpoint_path: str):
    # Modeli bir kere yükleyip uygulama boyunca bellekte tutacağız.
    # CPU ile çalışacak şekilde map_location verdik.
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(
            f"Model checkpoint bulunamadı: {checkpoint_path}\n"
            "Önce modeli eğitip kaydetmelisin:\n"
            "  python train_cnn.py --samples-per-class 500\n"
        )

    checkpoint = torch.load(checkpoint_path, map_location=device)
    class_names = checkpoint.get("class_names", ["Negative", "Positive"])

    model = SimpleCNN(num_classes=len(class_names)).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    return model, class_names, device


# Uygulama ayağa kalkınca modeli yükleyelim.
MODEL, CLASS_NAMES, DEVICE = load_model(DEFAULT_CHECKPOINT_PATH)


@app.get("/")
def index():
    # Ana sayfa (upload formu)
    return render_template("index.html", result=None)


@app.post("/predict")
def predict():
    # Kullanıcının upload ettiği dosyayı alıyoruz.
    if "file" not in request.files:
        return render_template("index.html", result={"error": "Dosya bulunamadı."})

    file = request.files["file"]

    if file.filename == "":
        return render_template("index.html", result={"error": "Lütfen bir dosya seç."})

    if not allowed_file(file.filename):
        return render_template(
            "index.html",
            result={"error": "Sadece .png, .jpg, .jpeg uzantılı görseller kabul edilir."},
        )

    # Dosya adını güvenli hale getiriyoruz.
    safe_name = secure_filename(file.filename)

    # Aynı isimli dosyalar çakışmasın diye timestamp ekliyoruz.
    ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    saved_filename = f"{ts}_{safe_name}"

    save_path = os.path.join(UPLOADS_DIR, saved_filename)
    file.save(save_path)

    # Görseli PIL ile okuyup RGB'ye çeviriyoruz.
    image = Image.open(save_path).convert("RGB")

    # Preprocess + batch dimension
    x = transform(image).unsqueeze(0).to(DEVICE)

    # Tahmin
    with torch.no_grad():
        logits = MODEL(x)
        probs = torch.softmax(logits, dim=1).squeeze(0)

    pred_idx = int(torch.argmax(probs).item())
    pred_label_raw = CLASS_NAMES[pred_idx]
    pred_label = LABEL_DISPLAY_MAP.get(pred_label_raw, pred_label_raw)
    pred_prob = float(probs[pred_idx].item())

    # Diğer sınıfın olasılığını da göstermek kullanıcı için faydalı
    other_idx = 1 - pred_idx if len(CLASS_NAMES) == 2 else None
    other_label_raw = CLASS_NAMES[other_idx] if other_idx is not None else None
    other_label = LABEL_DISPLAY_MAP.get(other_label_raw, other_label_raw) if other_label_raw is not None else None
    other_prob = float(probs[other_idx].item()) if other_idx is not None else None

    # HTML tarafında göstermek için sonucu hazırlıyoruz.
    result = {
        "filename": saved_filename,
        "pred_label": pred_label,
        "pred_prob": pred_prob,
        "other_label": other_label,
        "other_prob": other_prob,
    }

    return render_template("index.html", result=result)


@app.get("/uploads/<path:filename>")
def uploaded_file(filename: str):
    # Yüklenen görselleri tarayıcıda gösterebilmek için servis ediyoruz.
    return send_from_directory(UPLOADS_DIR, filename)


if __name__ == "__main__":
    # Debug=True geliştirme sırasında kolaylık sağlar.
    # Production'da WSGI (gunicorn/waitress) kullanılır.
    app.run(host="127.0.0.1", port=5000, debug=True)
