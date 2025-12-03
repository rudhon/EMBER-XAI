import json
import os
import numpy as np
from tqdm import tqdm
import config

def simple_vectorizer(record):
    """
    EMBER JSON kaydını sayısal vektöre dönüştürür.
    Senin paylaştığın veri örneğine göre optimize edilmiştir.
    Karmaşık Hashing (Import isimleri vb.) yerine istatistiksel verilere odaklanır.
    """
    features = []
    
    # 1. Byte Histogram (256 sayı) - Dosyanın bayt dağılımı
    features.extend(record.get("histogram", [0]*256))
    
    # 2. Byte Entropy (256 sayı) - Karmaşıklık dağılımı
    features.extend(record.get("byteentropy", [0]*256))
    
    # 3. Genel Dosya Bilgileri (General)
    # Senin verinde 'file_size' yerine 'size' yazıyor, düzelttik.
    general = record.get("general", {})
    features.append(general.get("size", 0))          
    features.append(general.get("vsize", 0))         
    features.append(general.get("has_debug", 0))     
    features.append(general.get("exports", 0))       
    features.append(general.get("imports", 0))       
    features.append(general.get("has_relocations", 0))
    features.append(general.get("has_resources", 0))
    features.append(general.get("has_signature", 0)) 
    features.append(general.get("has_tls", 0))
    features.append(general.get("symbols", 0))

    # 4. String (Yazı) İstatistikleri
    strings_info = record.get("strings", {})
    features.append(strings_info.get("numstrings", 0)) 
    features.append(strings_info.get("avlength", 0))   
    
    return np.array(features, dtype=np.float32)

def load_data_from_files(file_list, samples_per_file):
    """
    Belirtilen dosya listesinden verileri okur ve birleştirir.
    """
    X_all = []
    y_all = []
    
    print(f"--- Veri Yükleme Başlıyor: Hedef {len(file_list) * samples_per_file} Örnek ---")
    
    for filename in file_list:
        file_path = os.path.join(config.DATA_DIR, filename)
        
        # Dosya var mı kontrol et
        if not os.path.exists(file_path):
            print(f"UYARI: Dosya bulunamadı, atlanıyor: {filename}")
            continue
            
        print(f"-> Okunuyor: {filename}")
        
        current_X = []
        current_y = []
        count = 0
        
        try:
            with open(file_path, "r") as f:
                # TQDM ile ilerleme çubuğu göster
                for line in tqdm(f, total=samples_per_file, desc=f"İşleniyor ({filename})"):
                    if count >= samples_per_file:
                        break
                    
                    try:
                        record = json.loads(line)
                        label = record.get("label")
                        
                        # Label kontrolü: 
                        # -1 (Unlabeled) -> Eğitimde kullanılmaz, atla.
                        if label == -1 or label is None:
                            continue
                            
                        # Vektörleştirme
                        vector = simple_vectorizer(record)
                        
                        current_X.append(vector)
                        current_y.append(label)
                        count += 1
                        
                    except Exception as e:
                        continue # Hatalı satırı atla
                        
        except Exception as e:
            print(f"Dosya açma hatası ({filename}): {e}")
            continue
        
        X_all.extend(current_X)
        y_all.extend(current_y)
        
    print(f"\nToplam Yüklenen Veri Sayısı: {len(X_all)}")
    return np.array(X_all), np.array(y_all)

def get_feature_names():
    """Grafikler için sütun isimleri"""
    names = [f"hist_{i}" for i in range(256)] + \
            [f"entropy_{i}" for i in range(256)] + \
            ["size", "vsize", "has_debug", "exports", "imports", 
             "has_relocations", "has_resources", "has_signature", "has_tls", 
             "symbols", "numstrings", "avlength"]
    return names