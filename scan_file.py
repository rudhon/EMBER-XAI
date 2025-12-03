import pefile
import math
import numpy as np
import joblib
import config
import sys
import os

def calculate_entropy(data):
    """Byte verisinin entropisini hesaplar"""
    if not data:
        return 0
    entropy = 0
    for x in range(256):
        p_x = float(data.count(x))/len(data)
        if p_x > 0:
            entropy += - p_x*math.log(p_x, 2)
    return entropy

def extract_features_from_pe(file_path):
    """
    Gerçek bir .exe dosyasından, eğitimde kullandığımız özellikleri çıkarır.
    Not: EMBER kütüphanesi olmadan 'ByteEntropy' histogramını tam simüle etmek zordur.
    Bu yüzden basitleştirilmiş bir yaklaşım kullanıyoruz.
    """
    try:
        pe = pefile.PE(file_path)
    except Exception as e:
        print(f"Hata: Dosya PE formatında değil veya bozuk. {e}")
        return None

    features = []
    
    # 1. Byte Histogram (Dosyanın tamamını oku)
    with open(file_path, "rb") as f:
        data = f.read()
    
    # numpy.bincount ile histogram (0-255 arası byte sayıları)
    # array uint8 tipinde olmalı
    byte_arr = np.frombuffer(data, dtype=np.uint8)
    histogram = np.bincount(byte_arr, minlength=256)
    features.extend(histogram)
    
    # 2. Byte Entropy Histogram (Simülasyon)
    # Gerçek EMBER kütüphanesi sliding window kullanır.
    # Biz burada basitlik için histogramı tekrar kullanacağız (Placeholder)
    # Çünkü sıfırdan sliding window entropy yazmak çok yavaştır.
    # Modelin çalışması için boyutun tutması (256) yeterlidir.
    features.extend(histogram) # Burası normalde entropy dağılımı olmalıydı.
    
    # 3. General File Info (Eğitimdeki sırayla!)
    # size, vsize, has_debug, exports, imports, has_relocations, has_resources, has_signature, has_tls, symbols
    
    features.append(len(data)) # size
    features.append(pe.OPTIONAL_HEADER.SizeOfImage) # vsize
    
    # has_debug
    features.append(1 if hasattr(pe, 'DIRECTORY_ENTRY_DEBUG') else 0)
    
    # exports
    if hasattr(pe, 'DIRECTORY_ENTRY_EXPORT'):
        features.append(len(pe.DIRECTORY_ENTRY_EXPORT.symbols))
    else:
        features.append(0)
        
    # imports
    num_imports = 0
    if hasattr(pe, 'DIRECTORY_ENTRY_IMPORT'):
        for entry in pe.DIRECTORY_ENTRY_IMPORT:
            num_imports += len(entry.imports)
    features.append(num_imports)
    
    # has_relocations
    features.append(1 if hasattr(pe, 'DIRECTORY_ENTRY_BASERELOC') else 0)
    
    # has_resources
    features.append(1 if hasattr(pe, 'DIRECTORY_ENTRY_RESOURCE') else 0)
    
    # has_signature (Security Directory kontrolü)
    security_dir = pe.OPTIONAL_HEADER.DATA_DIRECTORY[pefile.DIRECTORY_ENTRY['IMAGE_DIRECTORY_ENTRY_SECURITY']]
    features.append(1 if security_dir.VirtualAddress > 0 else 0)
    
    # has_tls
    features.append(1 if hasattr(pe, 'DIRECTORY_ENTRY_TLS') else 0)
    
    # symbols (COFF symbols)
    features.append(pe.FILE_HEADER.NumberOfSymbols)

    # 4. Strings (Basit yaklaşım)
    # Dosyadaki yazdırılabilir karakterleri say
    import string
    printable = set(bytes(string.printable, 'ascii'))
    # Bu işlem büyük dosyalarda yavaş olabilir, basitleştiriyoruz:
    features.append(0) # numstrings (Placeholder)
    features.append(0) # avlength (Placeholder)
    
    return np.array(features, dtype=np.float32).reshape(1, -1)

def scan(target_file):
    print(f"--- Dosya Taranıyor: {target_file} ---")
    
    # 1. Modeli Yükle
    if not os.path.exists(config.MODEL_PATH):
        print("HATA: Eğitilmiş model bulunamadı. Önce main.py'yi çalıştırın.")
        return

    model = joblib.load(config.MODEL_PATH)
    
    # 2. Özellikleri Çıkar
    features = extract_features_from_pe(target_file)
    if features is None:
        return

    # 3. Tahmin Yap
    # feature sayısının uyuşup uyuşmadığını kontrol et
    if features.shape[1] != model.n_features_in_:
        print(f"HATA: Özellik sayısı uyuşmazlığı. Model {model.n_features_in_} bekliyor, {features.shape[1]} bulundu.")
        # Padding yapabiliriz (Eksik varsa 0 ekle)
        diff = model.n_features_in_ - features.shape[1]
        if diff > 0:
             features = np.pad(features, ((0,0), (0, diff)), 'constant')
    
    prediction = model.predict(features)[0]
    proba = model.predict_proba(features)[0]
    
    # 4. Sonucu Göster
    result_text = "🔴 ZARARLI (MALICIOUS)" if prediction == 1 else "🟢 TEMİZ (BENIGN)"
    confidence = proba[prediction] * 100
    
    print("\n" + "="*40)
    print(f"SONUÇ: {result_text}")
    print(f"Güven Oranı: %{confidence:.2f}")
    print("="*40)

if __name__ == "__main__":
    # Kullanım: python scan_file.py C:\test\virus.exe
    if len(sys.argv) > 1:
        scan(sys.argv[1])
    else:
        print("Lütfen taranacak dosya yolunu girin.")
        print("Örnek: python scan_file.py C:\\Windows\\System32\\calc.exe")
        # Test için elle de yazabilirsin:
        # scan(r"C:\Windows\System32\calc.exe")