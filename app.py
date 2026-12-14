"""Aplikasi deteksi retak permukaan: foto -> mask -> luas % -> prioritas -> GPS -> peta."""

import html
import io
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps, UnidentifiedImageError
from streamlit_folium import st_folium
from ultralytics import YOLO

from src.exif_utils import baca_gps
from src.peta import WARNA_PRIORITAS, buat_peta

# --- Konstanta (samakan dengan evaluasi Adrian) ---
# Path dihitung dari lokasi app.py, jadi aplikasi tetap jalan dari folder mana pun
MODEL_SEG = str(Path(__file__).parent / "models" / "best_seg.pt")
MODEL_DET = str(Path(__file__).parent / "models" / "best_det.pt")
CONF = 0.25

# Batas prioritas (% luas retak), FINAL dari Adrian: persentil 33,33 dan 66,67
# luas label di 3.717 gambar train (notebooks/Ambang Prioritas.ipynb, README).
# Aturan buatan tim, bukan standar teknik sipil.
BATAS_RENDAH = 1.383  # luas < 1,383%                 -> rendah
BATAS_TINGGI = 2.335  # 1,383% sampai < 2,335% -> sedang ; >= 2,335% -> tinggi

LEBAR_TAMPIL = 1280   # foto HP diperkecil hanya untuk ditampilkan (luas tetap dari resolusi asli)
WARNA_TANPA_RETAK = "#94A3B8"   # abu-abu untuk "tidak ada retak"
LOGO = str(Path(__file__).parent / "assets" / "logo.svg")            # logo lebar (sidebar)
LOGO_IKON = str(Path(__file__).parent / "assets" / "logo_ikon.svg")  # ikon (tab browser, sidebar tertutup)


# --- Hitung luas retak (fungsi yang sama dengan notebook Adrian) ---
def area_pct(polygons, h, w):
    mask = np.zeros((h, w), np.uint8)
    for poly in polygons:
        if len(poly) >= 3:
            cv2.fillPoly(mask, [np.round(poly).astype(np.int32)], 1)
    return 100 * mask.mean()


# --- Tentukan prioritas dari luas ---
def tentukan_prioritas(luas):
    # Dibandingkan dengan luas asli (tidak dibulatkan), sama seperti cara Adrian
    # menguji ambang di README, supaya hasil aplikasi = hasil evaluasi.
    if luas == 0:
        return None         # tidak ada retak terdeteksi
    if luas < BATAS_RENDAH:
        return "rendah"
    if luas < BATAS_TINGGI:
        return "sedang"
    return "tinggi"


def kotak_ke_poligon(xyxy):
    """Ubah kotak [x1, y1, x2, y2] menjadi poligon 4 titik, supaya bisa dihitung area_pct."""
    x1, y1, x2, y2 = xyxy
    return np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]])


def baca_foto(data):
    """Bytes file -> array RGB, sudah diputar sesuai EXIF (foto HP sering tersimpan miring)."""
    return np.array(ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB"))


def badge(prioritas, besar=False):
    """Label prioritas berwarna (HTML), warnanya sama dengan titik di peta."""
    teks = prioritas.capitalize() if prioritas else "Tidak ada retak"
    warna = WARNA_PRIORITAS.get(prioritas, WARNA_TANPA_RETAK)
    ukuran = "1.1rem" if besar else "0.85rem"
    return (
        f'<span style="background:{warna};color:#1E293B;font-weight:600;font-size:{ukuran};'
        f'padding:0.2em 0.75em;border-radius:999px;white-space:nowrap">{teks}</span>'
    )


def pudar(warna_hex, kadar=0.3):
    """Campur warna dengan putih: kadar 0,3 = 30% warna asli, sisanya putih."""
    r, g, b = (int(warna_hex[i:i + 2], 16) for i in (1, 3, 5))
    r, g, b = (round(255 - (255 - c) * kadar) for c in (r, g, b))
    return f"#{r:02X}{g:02X}{b:02X}"


def warnai_prioritas(nilai):
    """Warna latar sel kolom Prioritas di tabel: versi pudar, supaya angka tetap menonjol."""
    warna = WARNA_PRIORITAS.get(str(nilai).lower())
    return f"background-color:{pudar(warna)};color:#1E293B;font-weight:600" if warna else ""


def koma(angka, desimal=2):
    """Format angka gaya Indonesia: 1.22 -> '1,22' (sama dengan slide dan README)."""
    return f"{angka:.{desimal}f}".replace(".", ",")


def perkecil(gambar):
    """Perkecil gambar (array RGB) agar ringan ditampilkan."""
    h, w = gambar.shape[:2]
    if w <= LEBAR_TAMPIL:
        return gambar
    skala = LEBAR_TAMPIL / w
    return cv2.resize(gambar, (LEBAR_TAMPIL, round(h * skala)), interpolation=cv2.INTER_AREA)


# --- Muat model sekali saja, lalu disimpan di cache ---
@st.cache_resource
def muat_model(path):
    return YOLO(path)


# --- Analisis satu foto; hasil di-cache per isi file ---
# Streamlit menjalankan ulang seluruh skrip setiap ada interaksi (misal klik peta).
# Dengan cache, foto yang sama tidak diproses model berulang kali.
@st.cache_data(show_spinner=False, max_entries=30)
def analisis(data):
    foto_rgb = baca_foto(data)
    foto_bgr = cv2.cvtColor(foto_rgb, cv2.COLOR_RGB2BGR)   # Ultralytics menganggap array = BGR

    hasil = muat_model(MODEL_SEG).predict(foto_bgr, conf=CONF, verbose=False)[0]
    h, w = hasil.orig_shape
    poligon = hasil.masks.xy if hasil.masks is not None else []
    luas = area_pct(poligon, h, w)
    gambar_hasil = cv2.cvtColor(hasil.plot(), cv2.COLOR_BGR2RGB)

    return {
        "foto": perkecil(foto_rgb),
        "hasil": perkecil(gambar_hasil),
        "luas": luas,
        "jumlah": len(poligon),
        "gps": baca_gps(io.BytesIO(data)),   # (lintang, bujur, waktu) atau None
    }


# --- Deteksi (kotak) untuk mode Bandingkan; luas = luas gabungan semua kotak ---
@st.cache_data(show_spinner=False, max_entries=30)
def analisis_deteksi(data):
    foto_bgr = cv2.cvtColor(baca_foto(data), cv2.COLOR_RGB2BGR)
    hasil = muat_model(MODEL_DET).predict(foto_bgr, conf=CONF, verbose=False)[0]
    h, w = hasil.orig_shape
    kotak = [kotak_ke_poligon(b) for b in hasil.boxes.xyxy.cpu().numpy()]
    return {
        "hasil": perkecil(cv2.cvtColor(hasil.plot(), cv2.COLOR_BGR2RGB)),
        "luas": area_pct(kotak, h, w),
        "jumlah": len(kotak),
    }


# --- Tampilan ---
st.set_page_config(page_title="Peta Retak", page_icon=LOGO_IKON, layout="wide")
st.logo(LOGO, icon_image=LOGO_IKON, size="large")

# --- Panel samping: upload, mode, dan legenda prioritas ---
with st.sidebar:
    st.header("Panel kontrol")
    daftar_file = st.file_uploader(
        "Upload foto (boleh lebih dari satu)", type=["jpg", "jpeg", "png"], accept_multiple_files=True
    )
    mode = st.radio("Mode", ["Analisis dan peta", "Bandingkan deteksi vs segmentasi"])
    st.divider()
    st.markdown("**Prioritas (luas retak, % area gambar)**")
    st.markdown(
        f"{badge('rendah')} &lt; {koma(BATAS_RENDAH, 3)}%<br><br>"
        f"{badge('sedang')} {koma(BATAS_RENDAH, 3)}% sampai &lt; {koma(BATAS_TINGGI, 3)}%<br><br>"
        f"{badge('tinggi')} ≥ {koma(BATAS_TINGGI, 3)}%",
        unsafe_allow_html=True,
    )
    st.caption("Ambang dari sebaran luas retak data train. Aturan tim, bukan standar teknik sipil.")

st.title("Deteksi dan Pemetaan Retak Permukaan")
st.caption("Foto → segmentasi retak (YOLO26n-seg) → luas → prioritas → lokasi GPS → peta")

muat_model(MODEL_SEG)

if not daftar_file:
    st.info("Unggah satu atau beberapa foto lewat panel kontrol di kiri untuk mulai.")
    st.stop()

# --- Analisis semua foto dulu, baru ditampilkan (ringkasan butuh semua hasil) ---
hasil_semua = []   # satu dict per file: nama, r (segmentasi), d (deteksi), error
for file_foto in daftar_file:
    item = {"nama": file_foto.name, "r": None, "d": None, "error": False}
    try:
        with st.spinner(f"Menganalisis {file_foto.name}..."):
            item["r"] = analisis(file_foto.getvalue())
            if mode != "Analisis dan peta":
                item["d"] = analisis_deteksi(file_foto.getvalue())
    except UnidentifiedImageError:
        item["error"] = True
    hasil_semua.append(item)

valid = [it for it in hasil_semua if not it["error"]]

# --- Mode Bandingkan: kiri kotak deteksi, kanan mask segmentasi ---
if mode != "Analisis dan peta":
    for it in hasil_semua:
        st.divider()
        st.subheader(it["nama"])
        if it["error"]:
            st.error("File ini bukan gambar yang bisa dibaca. Coba upload foto JPG atau PNG.")
            continue
        r, d = it["r"], it["d"]
        kiri, kanan = st.columns(2)
        kiri.image(d["hasil"], caption="Deteksi (best_det.pt): kotak", width="stretch")
        kiri.metric("Luas versi kotak (% area gambar)", f"{koma(d['luas'])}%")
        kiri.caption(f"{d['jumlah']} kotak terdeteksi")
        kanan.image(r["hasil"], caption="Segmentasi (best_seg.pt): mask", width="stretch")
        kanan.metric("Luas versi mask (% area gambar)", f"{koma(r['luas'])}%")
        kanan.caption(f"{r['jumlah']} area retak terdeteksi")

        if r["luas"] > 0 and d["luas"] > 0:
            st.info(
                f"Luas versi kotak **{koma(d['luas'] / r['luas'], 1)}×** luas versi mask. "
                "Kotak ikut menghitung permukaan mulus di sekitar retak, "
                "jadi segmentasi dipakai untuk menghitung luas."
            )
        elif r["luas"] == 0 and d["luas"] == 0:
            st.info("Kedua model tidak menemukan retak pada foto ini.")
        else:
            st.info("Hanya salah satu model yang menemukan retak pada foto ini.")
    st.stop()

# --- Mode Analisis: siapkan prioritas, baris tabel, dan titik peta ---
titik_peta = []   # hanya foto yang punya GPS dan ada retaknya
baris_tabel = []
for it in valid:
    r = it["r"]
    it["prioritas"] = tentukan_prioritas(r["luas"])
    baris_tabel.append({
        "Foto": it["nama"],
        "Luas (%)": round(r["luas"], 2),
        "Prioritas": it["prioritas"].capitalize() if it["prioritas"] else "Tidak ada retak",
        "GPS": "Ada" if r["gps"] else "Tidak ada",
    })
    if r["gps"] is not None and it["prioritas"] is not None:
        lintang, bujur, _ = r["gps"]
        titik_peta.append({
            "nama_file": it["nama"],
            "lintang": lintang,
            "bujur": bujur,
            "luas": r["luas"],
            "prioritas": it["prioritas"],
        })

# --- Ringkasan angka ---
jumlah_prioritas = {p: sum(it["prioritas"] == p for it in valid) for p in ("rendah", "sedang", "tinggi")}
k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Foto dianalisis", len(valid))
k2.metric("Ada retak", sum(it["prioritas"] is not None for it in valid))
k3.metric("Prioritas tinggi", jumlah_prioritas["tinggi"])
k4.metric("Prioritas sedang", jumlah_prioritas["sedang"])
k5.metric("Prioritas rendah", jumlah_prioritas["rendah"])
if len(valid) < len(hasil_semua):
    st.caption(f"{len(hasil_semua) - len(valid)} file dilewati karena bukan gambar. Lihat bagian detail di bawah.")

# --- Peta (kiri) dan tabel ringkasan (kanan) berdampingan ---
kolom_peta, kolom_tabel = st.columns([3, 2])
with kolom_peta:
    st.subheader("Peta lokasi retak")
    if titik_peta:
        # returned_objects=[]: klik/geser peta tidak memicu analisis ulang
        st_folium(buat_peta(titik_peta), height=420, use_container_width=True, returned_objects=[])
        st.caption("Warna titik sama dengan label prioritas. Klik titik untuk detail.")
    else:
        st.info("Belum ada foto retak yang punya data GPS untuk ditampilkan di peta.")
with kolom_tabel:
    st.subheader("Daftar foto")
    if baris_tabel:
        tabel = pd.DataFrame(baris_tabel).style.map(warnai_prioritas, subset=["Prioritas"]).format(
            {"Luas (%)": koma}
        )
        st.dataframe(tabel, hide_index=True, width="stretch")

# --- Detail per foto ---
st.subheader("Detail per foto")
for it in hasil_semua:
    st.divider()
    if it["error"]:
        st.markdown(f"#### {html.escape(it['nama'])}")
        st.error("File ini bukan gambar yang bisa dibaca. Coba upload foto JPG atau PNG.")
        continue

    r, prioritas = it["r"], it["prioritas"]
    st.markdown(f"#### {html.escape(it['nama'])} &nbsp; {badge(prioritas, besar=True)}", unsafe_allow_html=True)

    kiri, kanan = st.columns(2)
    kiri.image(r["foto"], caption="Foto asli", width="stretch")
    kanan.image(r["hasil"], caption="Hasil segmentasi", width="stretch")

    c1, c2 = st.columns(2)
    c1.metric("Luas retak (% area gambar)", f"{koma(r['luas'])}%")
    c2.metric("Jumlah area retak", r["jumlah"])

    if prioritas is None:
        st.info("Tidak ada retak terdeteksi pada foto ini (model tidak menemukan retak).")

    if r["gps"] is None:
        st.warning("Foto ini tidak punya data GPS, jadi tidak ditampilkan di peta.")
    else:
        lintang, bujur, waktu = r["gps"]
        st.write(f"Lokasi: {lintang:.6f}, {bujur:.6f}" + (f" · diambil {waktu}" if waktu else ""))
