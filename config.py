import os

# Veri seti yolu
DATA_DIR = r"C:\Users\talha\Desktop\prokect\ember_2017_2"

# Eğitim dosyaları
TRAIN_FILES = [
    "train_features_0.jsonl",
    "train_features_1.jsonl",
    "train_features_2.jsonl",
    "train_features_3.jsonl",
    "train_features_4.jsonl",
    "train_features_5.jsonl"
]

# --- AYARLAR ---
# Her dosyadan alınacak örnek sayısı (ARTIRILDI)
# 6 dosya * 50.000 = 300.000 Toplam Veri
SAMPLES_PER_FILE = 50000 

TOTAL_SAMPLES = len(TRAIN_FILES) * SAMPLES_PER_FILE

# Model ismi artık dinamik (örn: rf_model_300000.pkl)
MODEL_PATH = f"rf_model_{TOTAL_SAMPLES}.pkl"

# Çıktı klasörü
OUTPUT_DIR = "outputs"
if not os.path.exists(OUTPUT_DIR):
    os.makedirs(OUTPUT_DIR)