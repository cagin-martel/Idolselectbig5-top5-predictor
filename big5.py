import os
import urllib.request
import warnings
import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

warnings.filterwarnings("ignore")

# =============================================================================
# 1. KONFİGÜRASYON VE MODEL DOSYALARI (MediaPipe 0.10.35 / Tasks API)
# =============================================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
FOTO_KLASORU = os.path.join(BASE_DIR, "fotograflar")
MODEL_KLASORU = os.path.join(BASE_DIR, "modeller")
CIKTI_GORSEL_KLASORU = os.path.join(BASE_DIR, "analiz_ciktilari")
CIKTI_CSV = os.path.join(BASE_DIR, "big5_detayli_sonuclar.csv")
CIKTI_GRAFIK = os.path.join(BASE_DIR, "big5_analiz_paneli.png")

MODEL_URLLERI = {
    "face_landmarker.task": (
        "https://storage.googleapis.com/mediapipe-models/"
        "face_landmarker/face_landmarker/float16/latest/face_landmarker.task"
    ),
    "pose_landmarker_full.task": (
        "https://storage.googleapis.com/mediapipe-models/"
        "pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task"
    ),
}

# Pozitif (+) istenen özellikler, Negatif (-) istenmeyen özellikler
AGIRLIKLAR = {
    # Görüntü İşlemeden Otomatik Çıkan Özellikler
    "yuz_simetri": 2.2,
    "jawline_skoru": 1.6,
    "yuz_orani_skoru": 1.2,
    "fit_vucut_skoru": 1.6,
    "kol_definisyon": 0.9,
    "sarisin_mi": 0.3,
    "acik_goz_mu": 0.3,

    # Manuel / Anket Puanları (1 - 10 Arası)
    "ses_skoru": 2.2,
    "dans_skoru": 2.2,
    "iletisim_skoru": 3.0,
    "zeka_mizah_skoru": 3.0,
    "giyim_skoru": 2.0,
    "karakter_uyum": 2.6,

    # İstenmeyen Özellikler (Puanı yükseldikçe ceza yazar)
    "ego_kabalik": -3.2,
    "dijital_ayakizi": -2.2,
    "dovme_yogunlugu": -1.0,
}

GORSEL_SUTUNLAR = [
    "yuz_simetri", "jawline_skoru", "yuz_orani_skoru",
    "fit_vucut_skoru", "kol_definisyon", "sarisin_mi", "acik_goz_mu"
]

YETENEK_KARAKTER_SUTUNLAR = [
    "ses_skoru", "dans_skoru", "iletisim_skoru",
    "zeka_mizah_skoru", "giyim_skoru", "karakter_uyum"
]


# =============================================================================
# 2. YARIŞMACI TABLOSU (FOTOĞRAF İSİMLERİ 1.jpg - 10.jpg)
# =============================================================================
def aday_tablosu_olustur():
    veri = [
        # id, foto, isim, ses, dans, iletisim, zeka_mizah, giyim, karakter, ego, dijital, dovme
        [1,  "1.jpg",  "Kıvanç Öztürk",      7, 7, 7, 7, 7, 7, 3, 2, 1],
        [2,  "2.jpg",  "Arda Özal",  9, 8, 8, 8, 8, 8, 2, 2, 0],
        [3,  "3.jpg",  "Baran Güven",  8, 9, 8, 8, 8, 7, 3, 2, 7],
        [4,  "4.jpg",  "Efe Adabaş",      7, 7, 7, 7, 8, 7, 2, 2, 0],
        [5,  "5.jpg",  "Berkay Kendigül",      7, 7, 7, 7, 8, 7, 2, 2, 0],
        [6,  "6.jpg",  "Arda Çatak",      7, 8, 7, 7, 7, 7, 3, 2, 0],
        [7,  "7.jpg",  "Emir Kolçe", 8, 9, 8, 9, 8, 8, 2, 2, 0],
        [8,  "8.jpg",  "Taha Yıldız", 8, 9, 8, 8, 8, 8, 3, 2, 0],
        [9,  "9.jpg",  "Demir Demircioğlu", 8, 7, 8, 8, 8, 8, 2, 2, 0],
        [10, "10.jpg", "Poyraz Mert",  8, 8, 8, 7, 8, 8, 2, 2, 0],
    ]
    sutun_adlari = [
        "katilimci_id", "foto", "isim",
        "ses_skoru", "dans_skoru", "iletisim_skoru", "zeka_mizah_skoru",
        "giyim_skoru", "karakter_uyum", "ego_kabalik", "dijital_ayakizi", "dovme_yogunlugu"
    ]
    return pd.DataFrame(veri, columns=sutun_adlari)


# =============================================================================
# 3. MEDIAPIPE TASKS MODELLERİNİ OTOMATİK İNDİRME VE YÜKLEME
# =============================================================================
def model_verisi_hazirla(dosya_adi):
    """Model dosyası yoksa indirir, varsa doğrudan byte olarak okuyup döndürür."""
    os.makedirs(MODEL_KLASORU, exist_ok=True)
    yerel_yol = os.path.join(MODEL_KLASORU, dosya_adi)
    if not os.path.exists(yerel_yol):
        print(f"Model indiriliyor ({dosya_adi})... Bu işlem sadece ilk seferde yapılır.")
        urllib.request.urlretrieve(MODEL_URLLERI[dosya_adi], yerel_yol)
        print(f"İndirildi: {yerel_yol}")
    with open(yerel_yol, "rb") as f:
        return f.read()


def dedektorleri_olustur():
    face_bytes = model_verisi_hazirla("face_landmarker.task")
    pose_bytes = model_verisi_hazirla("pose_landmarker_full.task")

    face_options = mp_vision.FaceLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_buffer=face_bytes),
        running_mode=mp_vision.RunningMode.IMAGE,
        num_faces=1,
    )
    pose_options = mp_vision.PoseLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_buffer=pose_bytes),
        running_mode=mp_vision.RunningMode.IMAGE,
        num_poses=1,
    )

    face_detector = mp_vision.FaceLandmarker.create_from_options(face_options)
    pose_detector = mp_vision.PoseLandmarker.create_from_options(pose_options)
    return face_detector, pose_detector


# =============================================================================
# 4. GÖRÜNTÜ ÖN İŞLEME VE FİZİKSEL ÖZELLİK ÇIKARIMI (OpenCV + MediaPipe Tasks)
# =============================================================================
def aci_hesapla(a, b, c):
    ba = np.array(a) - np.array(b)
    bc = np.array(c) - np.array(b)
    cos_val = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-6)
    return float(np.degrees(np.arccos(np.clip(cos_val, -1.0, 1.0))))


def can_egrisi_skoru(deger, ideal, tolerans):
    return round(float(np.exp(-((deger - ideal) ** 2) / (2 * (tolerans ** 2)))) * 10.0, 2)


def isik_dengele_clahe(img_bgr):
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l_yeni = clahe.apply(l)
    return cv2.cvtColor(cv2.merge((l_yeni, a, b)), cv2.COLOR_LAB2BGR)


def bolge_kes(img, x1, y1, x2, y2):
    h, w = img.shape[:2]
    x1, x2 = max(0, int(min(x1, x2))), min(w, int(max(x1, x2)))
    y1, y2 = max(0, int(min(y1, y2))), min(h, int(max(y1, y2)))
    if x2 - x1 < 4 or y2 - y1 < 4:
        return None
    return img[y1:y2, x1:x2]


def foto_analiz_et(foto_yolu, katilimci_id, isim, face_detector, pose_detector, debug_kaydet=True):
    sonuc = {col: np.nan for col in GORSEL_SUTUNLAR}
    sonuc["foto_durum"] = "Fotoğraf Yok"

    if not foto_yolu or not os.path.exists(foto_yolu):
        return sonuc

    orijinal = cv2.imdecode(np.fromfile(foto_yolu, dtype=np.uint8), cv2.IMREAD_COLOR)
    if orijinal is None:
        sonuc["foto_durum"] = "Okunamadı"
        return sonuc

    h0, w0 = orijinal.shape[:2]
    if w0 > 900:
        olcek = 900.0 / w0
        orijinal = cv2.resize(orijinal, (900, int(h0 * olcek)))

    h, w = orijinal.shape[:2]
    iyilestirilmis = isik_dengele_clahe(orijinal)
    rgb = np.ascontiguousarray(cv2.cvtColor(iyilestirilmis, cv2.COLOR_BGR2RGB))
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    debug_img = orijinal.copy()

    yuz_bulundu = False
    vucut_bulundu = False

    # A) YÜZ, JAWLINE, ALTIN ORAN, SAÇ VE GÖZ RENGİ
    face_res = face_detector.detect(mp_image)
    if face_res.face_landmarks:
        yuz_bulundu = True
        lm = face_res.face_landmarks[0]
        pt = lambda idx: (lm[idx].x * w, lm[idx].y * h)

        # Yüz simetrisi
        burun = np.array(pt(1))
        simetri_ciftleri = [(33, 263), (133, 362), (234, 454), (172, 397), (61, 291)]
        sapmalar = []
        for sol_i, sag_i in simetri_ciftleri:
            d_sol = np.linalg.norm(np.array(pt(sol_i)) - burun)
            d_sag = np.linalg.norm(np.array(pt(sag_i)) - burun)
            sapmalar.append(abs(d_sol - d_sag) / (d_sol + d_sag + 1e-6))
        sonuc["yuz_simetri"] = round(float(np.clip(1.0 - np.mean(sapmalar) * 2.5, 0.0, 1.0) * 10.0), 2)

        # Çift taraflı Jawline açısı
        sol_jaw = aci_hesapla(pt(234), pt(172), pt(152))
        sag_jaw = aci_hesapla(pt(454), pt(397), pt(152))
        sonuc["jawline_skoru"] = can_egrisi_skoru((sol_jaw + sag_jaw) / 2.0, ideal=128.0, tolerans=18.0)

        # Yüz uzunluk/genişlik oranı
        yuz_yukseklik = np.linalg.norm(np.array(pt(10)) - np.array(pt(152)))
        yuz_genislik = np.linalg.norm(np.array(pt(234)) - np.array(pt(454)))
        if yuz_genislik > 10:
            sonuc["yuz_orani_skoru"] = can_egrisi_skoru(yuz_yukseklik / yuz_genislik, ideal=1.38, tolerans=0.22)

        # Saç rengi (alın üstü ROI -> HSV)
        ax, ay = pt(10)
        sac_roi = bolge_kes(orijinal, ax - w * 0.06, ay - h * 0.09, ax + w * 0.06, ay - h * 0.015)
        if sac_roi is not None:
            hsv_sac = cv2.cvtColor(sac_roi, cv2.COLOR_BGR2HSV)
            h_ort, s_ort, v_ort = hsv_sac[:, :, 0].mean(), hsv_sac[:, :, 1].mean(), hsv_sac[:, :, 2].mean()
            sonuc["sarisin_mi"] = 1.0 if (12 <= h_ort <= 38 and s_ort >= 30 and v_ort >= 95) else 0.0

        # Göz rengi (sol/sağ iris: 468, 473)
        if len(lm) > 473:
            iris_h, iris_v = [], []
            for iris_idx in (468, 473):
                ix, iy = pt(iris_idx)
                r = max(3, int(yuz_genislik * 0.025))
                goz_roi = bolge_kes(orijinal, ix - r, iy - r, ix + r, iy + r)
                if goz_roi is not None:
                    hsv_goz = cv2.cvtColor(goz_roi, cv2.COLOR_BGR2HSV)
                    iris_h.append(hsv_goz[:, :, 0].mean())
                    iris_v.append(hsv_goz[:, :, 2].mean())
            if iris_v:
                sonuc["acik_goz_mu"] = (
                    1.0 if ((35 <= np.mean(iris_h) <= 130 and np.mean(iris_v) >= 65) or np.mean(iris_v) >= 115) else 0.0
                )

        # Debug çizimi
        jaw_hatti = [234, 172, 152, 397, 454]
        for j in range(len(jaw_hatti) - 1):
            cv2.line(debug_img, tuple(map(int, pt(jaw_hatti[j]))), tuple(map(int, pt(jaw_hatti[j + 1]))), (0, 255, 0), 2)
        for nokta_idx in [1, 10, 152] + ([468, 473] if len(lm) > 473 else []):
            cv2.circle(debug_img, tuple(map(int, pt(nokta_idx))), 3, (0, 200, 255), -1)

    # B) VÜCUT ORANI VE KOL / GÖVDE DEFİNİSYONU
    pose_res = pose_detector.detect(mp_image)
    if pose_res.pose_landmarks:
        plm = pose_res.pose_landmarks[0]
        p_pt = lambda idx: np.array([plm[idx].x * w, plm[idx].y * h])
        vis = lambda idx: (plm[idx].visibility if plm[idx].visibility is not None else 0.0)

        omuz_gorunur = vis(11) > 0.55 and vis(12) > 0.55
        bel_gorunur = vis(23) > 0.50 and vis(24) > 0.50

        if omuz_gorunur and bel_gorunur:
            vucut_bulundu = True
            omuz_sol, omuz_sag = p_pt(11), p_pt(12)
            bel_sol, bel_sag = p_pt(23), p_pt(24)

            omuz_gen = np.linalg.norm(omuz_sol - omuz_sag)
            bel_gen = np.linalg.norm(bel_sol - bel_sag)

            if bel_gen > 12:
                oran_skoru = can_egrisi_skoru(omuz_gen / bel_gen, ideal=1.45, tolerans=0.32)
                govde_roi = bolge_kes(
                    iyilestirilmis,
                    min(omuz_sol[0], omuz_sag[0]), min(omuz_sol[1], omuz_sag[1]),
                    max(omuz_sol[0], omuz_sag[0]), max(bel_sol[1], bel_sag[1])
                )
                if govde_roi is not None:
                    gri = cv2.cvtColor(govde_roi, cv2.COLOR_BGR2GRAY)
                    definisyon = float(np.clip(np.std(cv2.Laplacian(gri, cv2.CV_64F)) / 38.0, 0.0, 1.0) * 10.0)
                else:
                    definisyon = 5.0

                sonuc["fit_vucut_skoru"] = round(0.70 * oran_skoru + 0.30 * definisyon, 2)
                cv2.line(debug_img, tuple(omuz_sol.astype(int)), tuple(omuz_sag.astype(int)), (255, 100, 0), 2)
                cv2.line(debug_img, tuple(bel_sol.astype(int)), tuple(bel_sag.astype(int)), (255, 100, 0), 2)

        # Kol kası / biceps bölgesi kontrastı
        kol_skorlari = []
        for o_idx, d_idx in [(11, 13), (12, 14)]:
            if vis(o_idx) > 0.55 and vis(d_idx) > 0.55:
                o_p, d_p = p_pt(o_idx), p_pt(d_idx)
                orta = (o_p + d_p) / 2.0
                yaricap = max(8, np.linalg.norm(o_p - d_p) * 0.25)
                kol_roi = bolge_kes(
                    iyilestirilmis,
                    orta[0] - yaricap, orta[1] - yaricap,
                    orta[0] + yaricap, orta[1] + yaricap
                )
                if kol_roi is not None:
                    gri_kol = cv2.cvtColor(kol_roi, cv2.COLOR_BGR2GRAY)
                    sx = cv2.Sobel(gri_kol, cv2.CV_64F, 1, 0, ksize=3)
                    sy = cv2.Sobel(gri_kol, cv2.CV_64F, 0, 1, ksize=3)
                    grad_ort = np.mean(np.sqrt(sx ** 2 + sy ** 2))
                    kol_skorlari.append(float(np.clip(grad_ort / 35.0, 0.0, 1.0) * 10.0))
        if kol_skorlari:
            sonuc["kol_definisyon"] = round(float(np.mean(kol_skorlari)), 2)

    if yuz_bulundu and vucut_bulundu:
        sonuc["foto_durum"] = "Yüz + Vücut OK"
    elif yuz_bulundu:
        sonuc["foto_durum"] = "Sadece Yüz OK"
    elif vucut_bulundu:
        sonuc["foto_durum"] = "Sadece Vücut OK"
    else:
        sonuc["foto_durum"] = "Algılanamadı"

    if debug_kaydet:
        os.makedirs(CIKTI_GORSEL_KLASORU, exist_ok=True)
        bilgi = f"ID:{katilimci_id} | Yuz:{sonuc['yuz_simetri']} Jaw:{sonuc['jawline_skoru']} Fit:{sonuc['fit_vucut_skoru']}"
        cv2.rectangle(debug_img, (0, 0), (w, 34), (20, 20, 20), -1)
        cv2.putText(debug_img, bilgi, (10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
        kayit_yolu = os.path.join(CIKTI_GORSEL_KLASORU, f"{katilimci_id}_{isim.replace(' ', '_')}.jpg")
        ok, buf = cv2.imencode(".jpg", debug_img)
        if ok:
            buf.tofile(kayit_yolu)

    return sonuc


# =============================================================================
# 5. MAKİNE ÖĞRENMESİ EĞİTİMİ VE KARŞILAŞTIRMASI (Random Forest + Logistic Reg.)
# =============================================================================
def egitim_verisi_uret(sutunlar, ornek_sayisi=600, seed=42):
    rng = np.random.default_rng(seed)
    veri = {}
    for col in sutunlar:
        if col == "sarisin_mi":
            veri[col] = rng.choice([0.0, 1.0], size=ornek_sayisi, p=[0.78, 0.22])
        elif col == "acik_goz_mu":
            veri[col] = rng.choice([0.0, 1.0], size=ornek_sayisi, p=[0.75, 0.25])
        else:
            veri[col] = np.clip(rng.normal(loc=6.0, scale=2.1, size=ornek_sayisi), 1.0, 10.0)

    df_sentetik = pd.DataFrame(veri)
    gizli_skor = np.zeros(ornek_sayisi)
    for col, agirlik in AGIRLIKLAR.items():
        carpan = 10.0 if col in ("sarisin_mi", "acik_goz_mu") else 1.0
        gizli_skor += (df_sentetik[col].values * carpan) * agirlik

    gizli_skor += rng.normal(0.0, 16.0, size=ornek_sayisi)
    esik_deger = np.percentile(gizli_skor, 55)
    y = (gizli_skor >= esik_deger).astype(int)
    return df_sentetik, y


def modelleri_egit_ve_degerlendir(X_df, y):
    X_tr, X_te, y_tr, y_te = train_test_split(
        X_df.values, y, test_size=0.20, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_tr_sc = scaler.fit_transform(X_tr)
    X_te_sc = scaler.transform(X_te)

    rf_model = RandomForestClassifier(n_estimators=150, max_depth=6, min_samples_leaf=4, random_state=42)
    rf_model.fit(X_tr_sc, y_tr)
    rf_cv = cross_val_score(rf_model, X_tr_sc, y_tr, cv=5).mean()
    rf_acc = accuracy_score(y_te, rf_model.predict(X_te_sc))

    lr_model = LogisticRegression(C=1.0, max_iter=1000, random_state=42)
    lr_model.fit(X_tr_sc, y_tr)
    lr_cv = cross_val_score(lr_model, X_tr_sc, y_tr, cv=5).mean()
    lr_acc = accuracy_score(y_te, lr_model.predict(X_te_sc))

    print("=" * 65)
    print("MAKİNE ÖĞRENMESİ MODEL PERFORMANS KARŞILAŞTIRMASI")
    print("=" * 65)
    print(f"Random Forest       -> Test Doğruluğu: %{rf_acc * 100:.1f} | 5-Fold CV: %{rf_cv * 100:.1f}")
    print(f"Lojistik Regresyon  -> Test Doğruluğu: %{lr_acc * 100:.1f} | 5-Fold CV: %{lr_cv * 100:.1f}")
    print("\nRandom Forest Sınıflandırma Raporu:")
    print(classification_report(y_te, rf_model.predict(X_te_sc), target_names=["Elendi (0)", "İlk 5 (1)"]))

    cm = confusion_matrix(y_te, rf_model.predict(X_te_sc))
    return scaler, rf_model, lr_model, cm


# =============================================================================
# 6. GÖRSELLEŞTİRME PANELİ (4 PANELLİ DASHBOARD)
# =============================================================================
def dashboard_ciz(df_sirali, rf_model, sutunlar, cm):
    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(2, 2, figsize=(16, 11))
    fig.suptitle("Big5 Türkiye - Görüntü İşleme & Makine Öğrenmesi İlk 5 Analiz Paneli", fontsize=15, fontweight="bold")

    renkler = {
        row["isim"]: ("#27ae60" if row["sira"] <= 5 else "#95a5a6")
        for _, row in df_sirali.iterrows()
    }
    ax1 = sns.barplot(
        data=df_sirali, x="nihai_olasilik", y="isim",
        hue="isim", palette=renkler, legend=False, ax=axes[0, 0]
    )
    for p in ax1.patches:
        val = p.get_width()
        ax1.text(val + 1.0, p.get_y() + p.get_height() / 2, f"%{val:.1f}", va="center", fontsize=9)
    ax1.set_title("1. Adayların İlk 5'e Kalma Olasılığı (Yeşil: İlk 5)")
    ax1.set_xlabel("Tahmin Olasılığı (%)")
    ax1.set_ylabel("Yarışmacı")
    ax1.set_xlim(0, 115)

    onem_df = pd.DataFrame({
        "ozellik": sutunlar,
        "onem": rf_model.feature_importances_ * 100
    }).sort_values(by="onem", ascending=False)
    sns.barplot(data=onem_df, x="onem", y="ozellik", color="#2980b9", ax=axes[0, 1])
    axes[0, 1].set_title("2. Modelin Kararında En Etkili Özellikler (%)")
    axes[0, 1].set_xlabel("Karara Etki (%)")
    axes[0, 1].set_ylabel("Özellik")

    sns.scatterplot(
        data=df_sirali, x="gorsel_ortalama", y="yetenek_ortalama",
        hue="durum", palette={"İLK 5": "#27ae60", "ELENDİ": "#7f8c8d"},
        s=140, ax=axes[1, 0]
    )
    for _, row in df_sirali.iterrows():
        axes[1, 0].text(row["gorsel_ortalama"] + 0.08, row["yetenek_ortalama"] + 0.08, row["isim"], fontsize=8.5)
    axes[1, 0].set_title("3. Fiziksel Görünüm vs. Yetenek & Karakter Dengesi")
    axes[1, 0].set_xlabel("Görüntü İşleme Ortalama Skoru (0-10)")
    axes[1, 0].set_ylabel("Ses / Dans / İletişim / Karakter Ortalaması (0-10)")
    axes[1, 0].legend(title="Tahmin")

    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues", cbar=False,
        xticklabels=["Tahmin: Elendi", "Tahmin: İlk 5"],
        yticklabels=["Gerçek: Elendi", "Gerçek: İlk 5"],
        ax=axes[1, 1]
    )
    axes[1, 1].set_title("4. Random Forest Test Hata Matrisi (Confusion Matrix)")

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(CIKTI_GRAFIK, dpi=150)
    print(f"\nGrafik kaydedildi: {CIKTI_GRAFIK}")
    plt.show()


# =============================================================================
# 7. ANA PROGRAM AKIŞI
# =============================================================================
def main():
    df = aday_tablosu_olustur()
    df = df.drop_duplicates(subset=["katilimci_id"]).reset_index(drop=True)

    face_detector, pose_detector = dedektorleri_olustur()

    print(f"\nFotoğraf klasörü taranıyor: {FOTO_KLASORU}\n")
    gorsel_satirlar = []

    try:
        for _, row in df.iterrows():
            cid = int(row["katilimci_id"])
            isim = row["isim"]
            foto_adi = row["foto"]
            foto_yolu = os.path.join(FOTO_KLASORU, foto_adi)

            ozellik = foto_analiz_et(foto_yolu, cid, isim, face_detector, pose_detector, debug_kaydet=True)
            ozellik["katilimci_id"] = cid
            gorsel_satirlar.append(ozellik)
            print(f"  [{foto_adi:<6}] {isim:<14} -> {ozellik['foto_durum']:<16} | "
                  f"Simetri:{ozellik['yuz_simetri']} | Jaw:{ozellik['jawline_skoru']} | "
                  f"Fit:{ozellik['fit_vucut_skoru']} | Kol:{ozellik['kol_definisyon']}")
    finally:
        face_detector.close()
        pose_detector.close()

    df = pd.merge(df, pd.DataFrame(gorsel_satirlar), on="katilimci_id", how="left")

    ozellik_sutunlari = list(AGIRLIKLAR.keys())
    for col in ozellik_sutunlari:
        if df[col].isna().all():
            df[col] = 0.0 if col in ("sarisin_mi", "acik_goz_mu") else 5.0
        else:
            df[col] = df[col].fillna(df[col].median())

    df["gorsel_ortalama"] = df[
        ["yuz_simetri", "jawline_skoru", "yuz_orani_skoru", "fit_vucut_skoru", "kol_definisyon"]
    ].mean(axis=1).round(2)
    df["yetenek_ortalama"] = df[YETENEK_KARAKTER_SUTUNLAR].mean(axis=1).round(2)

    print()
    X_egitim, y_egitim = egitim_verisi_uret(ozellik_sutunlari, ornek_sayisi=600)
    scaler, rf_model, lr_model, cm = modelleri_egit_ve_degerlendir(X_egitim, y_egitim)

    X_adaylar_sc = scaler.transform(df[ozellik_sutunlari].values)
    df["rf_olasilik"] = np.round(rf_model.predict_proba(X_adaylar_sc)[:, 1] * 100, 2)
    df["lr_olasilik"] = np.round(lr_model.predict_proba(X_adaylar_sc)[:, 1] * 100, 2)
    df["nihai_olasilik"] = np.round(0.50 * df["rf_olasilik"] + 0.50 * df["lr_olasilik"], 2)

    df_sirali = df.sort_values(by="nihai_olasilik", ascending=False).reset_index(drop=True)
    df_sirali["sira"] = df_sirali.index + 1
    df_sirali["durum"] = np.where(df_sirali["sira"] <= 5, "İLK 5", "ELENDİ")

    df_sirali.to_csv(CIKTI_CSV, index=False, encoding="utf-8-sig")

    print("=" * 65)
    print("BIG 5 TÜRKİYE - NİHAİ MAKİNE ÖĞRENMESİ SIRALAMASI")
    print("=" * 65)
    gosterilecek = [
        "sira", "foto", "isim", "gorsel_ortalama", "yetenek_ortalama",
        "rf_olasilik", "lr_olasilik", "nihai_olasilik", "durum"
    ]
    print(df_sirali[gosterilecek].to_string(index=False))
    print(f"\nDetaylı tablo kaydedildi: {CIKTI_CSV}")
    print(f"İşaretli kontrol fotoğrafları: {CIKTI_GORSEL_KLASORU}")

    dashboard_ciz(df_sirali, rf_model, ozellik_sutunlari, cm)


if __name__ == "__main__":
    main()

#Made by: Ömer Çağın Köse/ Supporters: Ela Boz, Nehir Yüzbaş, 