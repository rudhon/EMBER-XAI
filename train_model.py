import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_curve, auc
import config
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

def train_rf_model(X, y):
    print("\n--- Model Eğitimi Başlıyor ---")
    
    # Veriyi bölme (%80 Eğitim, %20 Test)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    print(f"Eğitim Seti Boyutu: {X_train.shape}")
    print(f"Test Seti Boyutu:   {X_test.shape}")
    
    # Random Forest Modeli
    clf = RandomForestClassifier(n_estimators=100, max_depth=15, n_jobs=-1, random_state=42)
    clf.fit(X_train, y_train)
    
    # --- TAHMİNLER VE METRİKLER ---
    print("Tahmin yapılıyor...")
    y_pred = clf.predict(X_test)
    y_prob = clf.predict_proba(X_test)[:, 1] # Virüs olma ihtimalleri (0.0 - 1.0 arası)
    
    acc = accuracy_score(y_test, y_pred)
    print(f"\n>>> Model Doğruluğu (Accuracy): {acc:.4f} <<<")
    print("\nSınıflandırma Raporu:")
    print(classification_report(y_test, y_pred, target_names=["Benign", "Malicious"]))
    
    # 1. Confusion Matrix Kaydet
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=["Benign", "Malicious"], yticklabels=["Benign", "Malicious"])
    plt.title('Confusion Matrix')
    plt.ylabel('Gerçek Değer')
    plt.xlabel('Tahmin Edilen')
    plt.savefig(f"{config.OUTPUT_DIR}/confusion_matrix.png")
    plt.close()
    
    # 2. ROC Curve ve AUC Kaydet (YENİ!)
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    roc_auc = auc(fpr, tpr)
    
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.4f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--') # Rastgele tahmin çizgisi
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate (Yanlış Alarm)')
    plt.ylabel('True Positive Rate (Doğru Tespit)')
    plt.title('ROC Eğrisi (Model Başarımı)')
    plt.legend(loc="lower right")
    plt.grid(alpha=0.3)
    plt.savefig(f"{config.OUTPUT_DIR}/roc_curve.png")
    plt.close()
    print(f"-> ROC Eğrisi kaydedildi (AUC: {roc_auc:.4f})")
    
    # Modeli kaydet
    joblib.dump(clf, config.MODEL_PATH)
    print(f"Model şuraya kaydedildi: {config.MODEL_PATH}")
    
    return clf, X_test, y_test