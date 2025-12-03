import config
import utils
import train_model
import explain_model
import create_dashboard
import numpy as np
import os
import joblib
import webbrowser
import json
from sklearn.metrics import accuracy_score

def main():
    print(f"### EMBER Zararlı Yazılım Tespiti (Hedef: {config.TOTAL_SAMPLES} Veri) ###")
    
    FORCE_RETRAIN = True 
    model = None
    X_test = None
    y_test = None

    # 1. Model Kontrolü
    print(f"[KONTROL] Model aranıyor: {config.MODEL_PATH}")
    
    if os.path.exists(config.MODEL_PATH) and not FORCE_RETRAIN:
        print(f"\n[BİLGİ] Hazır model bulundu, yükleniyor...")
        try:
            model = joblib.load(config.MODEL_PATH)
            print("✅ Model başarıyla yüklendi.")
            
            # Analiz için test verisi (Sadece bir kısmını yükleyelim, RAM tasarrufu)
            print("Analiz için test verisi hazırlanıyor...")
            # Test için 300k verinin hepsini yüklemeye gerek yok, 20k yeterli
            X, y = utils.load_data_from_files(config.TRAIN_FILES, 4000) 
            from sklearn.model_selection import train_test_split
            _, X_test, _, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
            
        except Exception as e:
            print(f"HATA: Model bozuk veya yüklenemedi ({e}). Yeniden eğitilecek.")
            FORCE_RETRAIN = True
    
    # 2. Model Yoksa Eğit
    if not os.path.exists(config.MODEL_PATH) or FORCE_RETRAIN:
        print(f"\n[BİLGİ] {config.TOTAL_SAMPLES} adet veri ile eğitim başlıyor...")
        # Burada config'deki tam sayıyı kullanıyoruz (300.000)
        X, y = utils.load_data_from_files(config.TRAIN_FILES, config.SAMPLES_PER_FILE)
        
        if len(X) == 0: return
        
        print(f"Veri Boyutu: {X.shape}")
        model, X_test, y_test = train_model.train_rf_model(X, y)

    # --- METRİKLER ---
    print("Performans ölçülüyor...")
    preds = model.predict(X_test)
    acc = accuracy_score(y_test, preds)
    
    metrics_data = {"accuracy": acc, "model_name": config.MODEL_PATH}
    with open(os.path.join(config.OUTPUT_DIR, "metrics.json"), "w") as f:
        json.dump(metrics_data, f)
    print(f"📊 Başarı Oranı: %{acc*100:.2f}")

    # --- ANALİZLER ---
    feature_names = utils.get_feature_names()

    # A) SHAP (Sabit 1000-2000 arası idealdir)
    print("\n1. SHAP Analizi (2000 örnek ile)...")
    shap_sample_size = 2000
    if len(X_test) > shap_sample_size:
        indices = np.random.choice(X_test.shape[0], shap_sample_size, replace=False)
        X_shap = X_test[indices]
    else:
        X_shap = X_test
    explain_model.run_shap_analysis(model, X_shap, feature_names)
    
    # B) LIME
    print("\n2. LIME Analizi...")
    # Farklı senaryoları bul
    tp = np.where((y_test == 1) & (preds == 1))[0]
    fp = np.where((y_test == 0) & (preds == 1))[0]
    tn = np.where((y_test == 0) & (preds == 0))[0]

    analyze_list = []
    if len(tp) > 0: analyze_list.append(tp[0]) 
    if len(fp) > 0: analyze_list.append(fp[0]) # Hata varsa mutlaka incele
    if len(tn) > 0: analyze_list.append(tn[0]) 
    
    print(f"Toplam {len(analyze_list)} dosya LIME ile incelenecek.")
    
    for idx in analyze_list:
        explain_model.run_lime_analysis(model, X_test[:500], X_test[idx], feature_names, idx)
    
    # --- RAPOR ---
    print("\n3. Rapor oluşturuluyor...")
    report_path = create_dashboard.create_html_report()
    webbrowser.open('file://' + os.path.abspath(report_path))

if __name__ == "__main__":
    main()