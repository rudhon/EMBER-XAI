import os
import glob
import json
import webbrowser

def create_html_report():
    output_dir = "outputs"
    report_path = os.path.join(output_dir, "final_analysis_report.html")
    metrics_path = os.path.join(output_dir, "metrics.json")
    
    # Metrikleri Oku
    accuracy = "Hesaplanmadı"
    if os.path.exists(metrics_path):
        with open(metrics_path, "r") as f:
            metrics = json.load(f)
            accuracy = metrics.get("accuracy", 0)
            if isinstance(accuracy, float): accuracy = f"%{accuracy * 100:.2f}"

    # Dosyalar
    cm_img = "confusion_matrix.png"
    shap_img = "shap_summary_plot.png"
    roc_img = "roc_curve.png"  # YENİ DOSYA
    
    # LIME Dosyalarını Bul
    lime_files = glob.glob(os.path.join(output_dir, "lime_explanation_*.html"))
    lime_files.sort()
    
    lime_html_blocks = ""
    if not lime_files:
        lime_html_blocks = "<div class='card full-width'><p>⚠️ Henüz LIME analizi yok.</p></div>"
    else:
        for file_path in lime_files:
            filename = os.path.basename(file_path)
            sample_id = filename.replace("lime_explanation_", "").replace(".html", "")
            lime_html_blocks += f"""
            <div class="card full-width" style="margin-bottom: 30px;">
                <div class="lime-header">
                    <h3>🔍 Örnek Dosya #{sample_id}</h3>
                    <a href="{filename}" target="_blank" style="color:#3498db;">Ayrı Pencerede Aç</a>
                </div>
                <iframe src="{filename}" loading="lazy"></iframe>
            </div>
            """

    # HTML Şablonu
    html_content = f"""
    <!DOCTYPE html>
    <html>
    <head>
        <title>Malware Analiz Paneli</title>
        <style>
            body {{ font-family: 'Segoe UI', sans-serif; background-color: #f4f6f9; padding: 20px; }}
            .container {{ display: flex; flex-wrap: wrap; justify-content: center; gap: 20px; max-width: 1200px; margin: 0 auto; }}
            .card {{ background: white; padding: 20px; border-radius: 10px; box-shadow: 0 2px 10px rgba(0,0,0,0.05); width: 45%; }}
            .full-width {{ width: 100%; }}
            img {{ max-width: 100%; height: auto; border: 1px solid #eee; }}
            iframe {{ width: 100%; height: 500px; border: none; }}
            h2 {{ color: #2c3e50; border-bottom: 2px solid #3498db; padding-bottom: 10px; }}
            .score-card {{ background: #27ae60; color: white; padding: 15px; border-radius: 10px; text-align: center; width: 100%; font-size: 2em; font-weight: bold; margin-bottom: 20px; }}
            .lime-header {{ display: flex; justify-content: space-between; margin-bottom: 10px; }}
        </style>
    </head>
    <body>
        <h1 style="text-align:center; color:#34495e;">🛡️ Malware Analiz Raporu</h1>
        
        <div class="container">
            <div class="score-card">Doğruluk: {accuracy}</div>

            <div class="card">
                <h2>1. Hata Matrisi (Confusion Matrix)</h2>
                <p>Nerede hata yapıyoruz? (Koyu renkli köşegenler doğru tahminlerdir)</p>
                <img src="{cm_img}">
            </div>

            <div class="card">
                <h2>2. Başarım Eğrisi (ROC Curve) - YENİ</h2>
                <p>Eğri sol üst köşeye ne kadar yakınsa, model o kadar mükemmeldir. (AUC > 0.95 harikadır)</p>
                <img src="{roc_img}">
            </div>

            <div class="card full-width">
                <h2>3. Özellik Önemi (SHAP)</h2>
                <p>Model hangi özelliklere bakarak karar veriyor?</p>
                <img src="{shap_img}">
            </div>

            <div class="full-width"><h2>4. Detaylı Vaka Analizleri (LIME)</h2></div>
            {lime_html_blocks}
        </div>
    </body>
    </html>
    """
    
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(html_content)
    return report_path

if __name__ == "__main__":
    path = create_html_report()
    webbrowser.open('file://' + os.path.abspath(path))