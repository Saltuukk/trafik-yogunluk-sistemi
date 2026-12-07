# Tek Şerit Trafik Akışı, Araç Sayımı ve Karar Destek Sistemi

Bu proje, Python, **YOLOv8**, **OpenCV**, **Pandas** ve **Streamlit** kullanılarak geliştirilmiş bir trafik yoğunluk analizi ve YBS karar destek uygulamasıdır. Sistem, seçilen tek bir şeride (ROI) odaklanarak karşı şeritten gelen araçları sayıma dahil etmez, araçları takip eder ve yoğunluk eşiğine göre karar destek önerileri üretir.

## Özellikler
- **Şerit Bazlı ROI Seçimi:** Kullanıcının belirlediği koordinat kutusu (`data/serit_roi.json`) ve aracın alt-orta nokta (`cx, y2`) kontrolü ile yalnızca hedef şeritteki araçlar sayılır.
- **Araç Tespiti ve Tekil Takip:** YOLOv8 (`yolov8n.pt`) ve ByteTrack (`model.track(..., persist=True)`) ile otomobil, motosiklet, otobüs ve kamyon sınıfları algılanır ve takip edilir.
- **Karar Destek ve Loglama:** Belirlenen yoğunluk eşiğine göre normal/yüksek yoğunluk durumu ve trafik yönlendirme önerisi üretilir; sonuçlar `data/trafik_log.csv` dosyasına kaydedilir.
- **Streamlit Arayüzü (`panel.py`):** Yoğunluk ve güven eşiklerini ayarlama, video analizini başlatma, zaman serisi/araç türü grafiklerini ve son log kayıtlarını görüntüleme imkânı sunar.

## Klasör Yapısı
```text
trafik-yoğunluk-sistemi/
├── data/
│   ├── test_trafik.mp4
│   ├── serit_roi.json
│   └── trafik_log.csv
├── panel.py
├── trafik_analizi.ipynb
├── .gitignore
└── README.md