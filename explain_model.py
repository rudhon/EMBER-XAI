import shap
import lime
import lime.lime_tabular
import matplotlib.pyplot as plt
import os
import numpy as np
import config

def run_shap_analysis(model, X_sample, feature_names):
    print("\n--- SHAP Analizi Başlıyor ---")
    
    # TreeExplainer oluştur
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_sample)
    
    # SHAP Çıktı Formatını Kontrol Et ve Düzelt
    # Hata buradaki format uyuşmazlığından çıkıyordu.
    vals = None
    
    if isinstance(shap_values, list):
        # Durum 1: Eski stil, [Class0, Class1] listesi döner
        print("SHAP Biçimi: Liste (List)")
        vals = shap_values[1] # Malicious sınıfını al
    elif isinstance(shap_values, np.ndarray) and len(shap_values.shape) == 3:
        # Durum 2: Yeni stil, (Örnek, Özellik, Sınıf) 3D array döner
        print("SHAP Biçimi: 3D Array")
        vals = shap_values[:, :, 1] # Tüm örnekler, Tüm özellikler, Malicious sınıfı
    else:
        # Durum 3: Tekil çıktı
        print("SHAP Biçimi: Standart")
        vals = shap_values

    # Grafik Çizimi
    print("Grafik oluşturuluyor...")
    plt.figure()
    shap.summary_plot(vals, X_sample, feature_names=feature_names, show=False)
    
    output_path = os.path.join(config.OUTPUT_DIR, "shap_summary_plot.png")
    plt.savefig(output_path, bbox_inches='tight')
    plt.close()
    print(f"-> SHAP Summary Plot kaydedildi: {output_path}")


# explain_model.py içindeki run_lime_analysis fonksiyonunu bununla değiştir:

def run_lime_analysis(model, X_train, X_sample_instance, feature_names, sample_index):
    print(f"\n--- LIME Analizi Başlıyor (Örnek İndeksi: {sample_index}) ---")
    
    explainer = lime.lime_tabular.LimeTabularExplainer(
        training_data=np.array(X_train),
        feature_names=feature_names,
        class_names=['Benign', 'Malicious'],
        mode='classification'
    )
    
    # Açıklama üret
    exp = explainer.explain_instance(
        data_row=X_sample_instance, 
        predict_fn=model.predict_proba,
        num_features=15  # En önemli 15 özelliği göster (Daha detaylı)
    )
    
    # Dosya ismine indeksi ekle ki karışmasın
    filename = f"lime_explanation_{sample_index}.html"
    output_path = os.path.join(config.OUTPUT_DIR, filename)
    
    exp.save_to_file(output_path)
    print(f"-> LIME raporu kaydedildi: {output_path}")