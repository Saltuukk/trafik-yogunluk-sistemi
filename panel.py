import os

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

from datetime import datetime
import json
import cv2
import pandas as pd
import streamlit as st
from ultralytics import YOLO

VIDEO_YOLU = "data/test_trafik.mp4"
ROI_DOSYASI = "data/serit_roi.json"
LOG_DOSYASI = "data/trafik_log.csv"
ARAC_SINIFLARI = [2, 3, 5, 7]

st.set_page_config(
    page_title="Trafik Akış ve Yoğunluk Karar Destek Paneli",
    layout="wide",
)


def arac_turu_turkce(cls_id):
  harita = {2: "Otomobil", 3: "Motosiklet", 5: "Otobus", 7: "Kamyon"}
  return harita.get(cls_id, "Arac")


def nokta_kutuda_mi(px, py, box):
  if box is None:
    return True
  x1, y1, x2, y2 = box
  return (x1 <= px <= x2) and (y1 <= py <= y2)


def karar_destek_metaji(anlik_arac, esik):
  if anlik_arac == 0:
    return "Seçili şeritte şu an aktif araç yok."
  if anlik_arac >= esik:
    return (
        f"YÜKSEK ŞERİT YOĞUNLUĞU ({anlik_arac} anlık araç ≥ eşik {esik}) → "
        "Sinyal faz süresinin artırılması ve alternatif güzergâh yönlendirmesi"
        " önerilir."
    )
  return f"Normal şerit akışı ({anlik_arac} anlık araç < eşik {esik})."


def serit_roi_yukle():
  if os.path.exists(ROI_DOSYASI):
    with open(ROI_DOSYASI, "r", encoding="utf-8") as f:
      return json.load(f).get("serit_kutusu")
  return None


@st.cache_resource
def modeli_yukle():
  return YOLO("yolov8n.pt")


def video_analizi_calistir(
    video_yolu, conf_esigi, esik, atla_kare, kayit_araligi, serit_kutusu
):
  cap = cv2.VideoCapture(video_yolu)
  if not cap.isOpened():
    return None, f"Video açılamadı: {video_yolu}"

  model = modeli_yukle()
  kayitlar = []
  sayilan_idler = set()
  benzersiz_sayac = {"Otomobil": 0, "Motosiklet": 0, "Otobus": 0, "Kamyon": 0}
  kare_sayaci = 0

  onizleme = st.empty()
  durum_metni = st.empty()

  while True:
    ret, frame = cap.read()
    if not ret:
      break

    kare_sayaci += 1
    if atla_kare > 1 and (kare_sayaci % atla_kare != 0):
      continue

    sonuc = model.track(
        frame,
        classes=ARAC_SINIFLARI,
        conf=conf_esigi,
        persist=True,
        tracker="bytetrack.yaml",
        verbose=False,
    )[0]

    anlik_sayac = {"Otomobil": 0, "Motosiklet": 0, "Otobus": 0, "Kamyon": 0}
    anlik_toplam = 0

    if sonuc.boxes is not None:
      for box in sonuc.boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        alt_x = (x1 + x2) / 2
        alt_y = y2
        cls_id = int(box.cls[0])
        conf = float(box.conf[0])
        tur = arac_turu_turkce(cls_id)
        track_id = int(box.id[0]) if box.id is not None else None

        if nokta_kutuda_mi(alt_x, alt_y, serit_kutusu):
          anlik_toplam += 1
          if tur in anlik_sayac:
            anlik_sayac[tur] += 1

          if track_id is not None and track_id not in sayilan_idler:
            sayilan_idler.add(track_id)
            if tur in benzersiz_sayac:
              benzersiz_sayac[tur] += 1

          etiket = (
              f"#{track_id} {tur} {conf:.2f}"
              if track_id is not None
              else f"{tur} {conf:.2f}"
          )
          cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 220, 0), 2)
          cv2.circle(frame, (int(alt_x), int(alt_y)), 5, (0, 255, 255), -1)
          cv2.putText(
              frame,
              etiket,
              (x1, max(18, y1 - 6)),
              cv2.FONT_HERSHEY_SIMPLEX,
              0.5,
              (0, 255, 0),
              2,
          )
        else:
          cv2.rectangle(frame, (x1, y1), (x2, y2), (120, 120, 120), 1)

    if serit_kutusu is not None:
      sx1, sy1, sx2, sy2 = serit_kutusu
      cv2.rectangle(frame, (sx1, sy1), (sx2, sy2), (255, 0, 255), 2)

    if kare_sayaci % kayit_araligi == 0:
      kayitlar.append({
          "zaman": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
          "kare": kare_sayaci,
          "anlik_arac": anlik_toplam,
          "benzersiz_toplam": sum(benzersiz_sayac.values()),
          "otomobil": benzersiz_sayac["Otomobil"],
          "motosiklet": benzersiz_sayac["Motosiklet"],
          "otobus": benzersiz_sayac["Otobus"],
          "kamyon": benzersiz_sayac["Kamyon"],
          "yogunluk_durumu": "Yuksek" if anlik_toplam >= esik else "Normal",
          "karar_destek": karar_destek_metaji(anlik_toplam, esik),
      })

    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    onizleme.image(
        rgb_frame,
        caption=(
            f"Kare: {kare_sayaci} | Anlık Şerit: {anlik_toplam} | Tekil Geçen"
            f" Araç: {sum(benzersiz_sayac.values())}"
        ),
        width="stretch",
    )
    durum_metni.info(karar_destek_metaji(anlik_toplam, esik))

  cap.release()

  if kayitlar:
    df_yeni = pd.DataFrame(kayitlar)
    os.makedirs("data", exist_ok=True)
    if os.path.exists(LOG_DOSYASI):
      eski_df = pd.read_csv(LOG_DOSYASI)
      if list(eski_df.columns) != list(df_yeni.columns):
        df_yeni.to_csv(LOG_DOSYASI, index=False, encoding="utf-8-sig")
      else:
        df_yeni.to_csv(
            LOG_DOSYASI,
            mode="a",
            header=False,
            index=False,
            encoding="utf-8-sig",
        )
    else:
      df_yeni.to_csv(LOG_DOSYASI, index=False, encoding="utf-8-sig")
    return df_yeni, f"{len(df_yeni)} yeni log satırı eklendi."

  return pd.DataFrame(), "Video işlendi ancak yeni kayıt üretilmedi."


st.title("🚦 Tek Şerit Trafik Akışı, Araç Sayımı ve Karar Destek Paneli")
st.caption("YOLOv8 Track + OpenCV + Pandas + Streamlit ile YBS karar destek arayüzü")

serit_kutusu = serit_roi_yukle()

with st.sidebar:
  st.header("Analiz ve Eşikler")
  yogunluk_esigi = st.slider(
      "Anlık Yoğunluk Eşiği (Araç)", min_value=1, max_value=20, value=6
  )
  conf_esigi = st.slider(
      "YOLOv8 Güven Eşiği (conf)",
      min_value=0.15,
      max_value=0.85,
      value=0.30,
      step=0.05,
  )
  atla_kare = st.selectbox("Kare Atlama (Hız)", options=[1, 2, 3], index=1)
  kayit_araligi = st.selectbox(
      "Log Kayıt Aralığı (Kare)", options=[5, 10, 20], index=1
  )

  st.divider()
  if serit_kutusu:
    st.success(f"Aktif Şerit ROI: {serit_kutusu}")
  else:
    st.warning("`data/serit_roi.json` bulunamadı; tüm kare sayılır.")

  analizi_baslat = st.button("▶️ Videoyu Analiz Et ve Logla", type="primary")

if analizi_baslat:
  if not os.path.exists(VIDEO_YOLU):
    st.error(f"Video bulunamadı: `{VIDEO_YOLU}`")
  else:
    with st.spinner("Video işleniyor, lütfen bekle..."):
      _, mesaj = video_analizi_calistir(
          VIDEO_YOLU,
          conf_esigi,
          yogunluk_esigi,
          atla_kare,
          kayit_araligi,
          serit_kutusu,
      )
    st.success(mesaj)

st.divider()

if not os.path.exists(LOG_DOSYASI):
  st.info(
      "Henüz `data/trafik_log.csv` oluşmamış. Sol menüden analizi"
      " başlatabilirsin."
  )
else:
  df = pd.read_csv(LOG_DOSYASI)
  if "anlik_arac" not in df.columns:
    st.warning(
        "Eski formatta log dosyası bulundu. Yeni takip sütunları için soldan"
        " analizi yeniden çalıştırabilir veya `data/trafik_log.csv` dosyasını"
        " silebilirsin."
    )
  else:
    df["dinamik_durum"] = df["anlik_arac"].apply(
        lambda x: "Yuksek" if x >= yogunluk_esigi else "Normal"
    )

    yuksek_adet = (df["dinamik_durum"] == "Yuksek").sum()
    yuksek_oran = (yuksek_adet / len(df)) * 100 if len(df) > 0 else 0
    son_benzersiz = int(df["benzersiz_toplam"].iloc[-1])

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Tekil Geçen Araç", son_benzersiz)
    c2.metric("Ort. Anlık Şerit Aracı", f"{df['anlik_arac'].mean():.2f}")
    c3.metric("Maks. Anlık Şerit Aracı", int(df["anlik_arac"].max()))
    c4.metric("Yüksek Yoğunluk Oranı", f"%{yuksek_oran:.1f}")

    st.subheader("📋 Karar Destek Değerlendirmesi")
    son_anlik = int(df["anlik_arac"].iloc[-1])
    agir_vasita_toplam = int(df["otobus"].iloc[-1] + df["kamyon"].iloc[-1])
    otomobil_toplam = int(df["otomobil"].iloc[-1])

    if yuksek_oran >= 40 or son_anlik >= yogunluk_esigi:
      st.error(karar_destek_metaji(son_anlik, yogunluk_esigi))
    elif agir_vasita_toplam > otomobil_toplam * 0.25:
      st.warning(
          f"Tekil ağır vasıta (Otobüs + Kamyon: {agir_vasita_toplam}) payı"
          " dikkat çekici. Şerit kapasitesi ve kavşak dönüş süreleri için"
          " planlama önerilir."
      )
    else:
      st.success(karar_destek_metaji(son_anlik, yogunluk_esigi))

    col_left, col_right = st.columns(2)

    with col_left:
      st.subheader("📈 Anlık Yoğunluk ve Tekil Araç Seyri")
      st.line_chart(df[["anlik_arac", "benzersiz_toplam"]])

    with col_right:
      st.subheader("🚗 Son Durum Tekil Araç Türü Dağılımı")
      son_satir = df.iloc[-1]
      tur_df = pd.DataFrame(
          {
              "Adet": [
                  int(son_satir["otomobil"]),
                  int(son_satir["motosiklet"]),
                  int(son_satir["otobus"]),
                  int(son_satir["kamyon"]),
              ]
          },
          index=["Otomobil", "Motosiklet", "Otobüs", "Kamyon"],
      )
      st.bar_chart(tur_df)

    st.subheader("🗂️ Son Log Kayıtları")
    st.dataframe(df.tail(15), width="stretch")