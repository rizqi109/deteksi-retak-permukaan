"""Uji batch model best_seg.pt ke folder foto lapangan dan ekspor hasil ke CSV.

Contoh pemakaian:
    python scripts/uji_foto_lapangan.py --input temp/foto_lapangan --output temp/hasil_uji
"""

import argparse
import csv
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.exif_utils import baca_gps  # noqa: E402

MODEL_SEG = ROOT / "models" / "best_seg.pt"
CONF = 0.25
BATAS_RENDAH = 1.383
BATAS_TINGGI = 2.335
EKSTENSI_DIDUKUNG = {".jpg", ".jpeg", ".png"}


def hitung_luas_persen(polygons, h, w):
    """Hitung persentase luas gabungan poligon mask terhadap luas gambar."""
    mask = np.zeros((h, w), np.uint8)
    for poly in polygons:
        if len(poly) >= 3:
            cv2.fillPoly(mask, [np.round(poly).astype(np.int32)], 1)
    return float(100.0 * mask.mean())


def tentukan_prioritas(luas):
    """Tentukan prioritas kerusakan sesuai ambang final tim di app.py."""
    if luas == 0:
        return "tidak terdeteksi"
    if luas < BATAS_RENDAH:
        return "rendah"
    if luas < BATAS_TINGGI:
        return "sedang"
    return "tinggi"


def proses_folder(folder_input: Path, folder_output: Path):
    """Jalankan segmentasi dan pembacaan GPS untuk semua foto di folder_input."""
    if not folder_input.exists():
        raise FileNotFoundError(f"Folder input tidak ditemukan: {folder_input}")
    if not MODEL_SEG.exists():
        raise FileNotFoundError(f"Model tidak ditemukan: {MODEL_SEG}")

    semua_file = sorted(p for p in folder_input.rglob("*") if p.is_file())
    foto_heic = [p for p in semua_file if p.suffix.lower() in {".heic", ".heif"}]
    daftar_foto = [p for p in semua_file if p.suffix.lower() in EKSTENSI_DIDUKUNG]

    if foto_heic:
        print(f"[PERINGATAN] Ditemukan {len(foto_heic)} file HEIC/HEIF yang belum didukung app.py:")
        for p in foto_heic[:5]:
            print(f"  - {p.relative_to(folder_input)}")
        if len(foto_heic) > 5:
            print(f"  ... dan {len(foto_heic) - 5} file lainnya.")
        print("  Konversi dulu ke JPG sambil mempertahankan EXIF GPS.\n")

    if not daftar_foto:
        print(f"Tidak ada file JPG/JPEG/PNG ditemukan di: {folder_input}")
        return

    folder_gambar = folder_output / "gambar_hasil"
    folder_gambar.mkdir(parents=True, exist_ok=True)
    path_csv = folder_output / "evaluasi_lapangan.csv"

    print(f"Memuat model {MODEL_SEG.name} untuk {len(daftar_foto)} foto...")
    model = YOLO(str(MODEL_SEG))

    baris_csv = []
    ringkasan_prioritas = {"rendah": 0, "sedang": 0, "tinggi": 0, "tidak terdeteksi": 0}
    jumlah_punya_gps = 0

    for idx, path_foto in enumerate(daftar_foto, start=1):
        rel = path_foto.relative_to(folder_input)
        try:
            with Image.open(path_foto) as img:
                foto_rgb = np.array(ImageOps.exif_transpose(img).convert("RGB"))
        except (UnidentifiedImageError, OSError) as exc:
            print(f"[{idx}/{len(daftar_foto)}] GAGAL baca {rel}: {exc}")
            continue

        foto_bgr = cv2.cvtColor(foto_rgb, cv2.COLOR_RGB2BGR)
        hasil = model.predict(foto_bgr, conf=CONF, verbose=False)[0]
        h, w = hasil.orig_shape
        poligon = hasil.masks.xy if hasil.masks is not None else []
        luas = hitung_luas_persen(poligon, h, w)
        prioritas = tentukan_prioritas(luas)
        ringkasan_prioritas[prioritas] += 1

        gps = baca_gps(path_foto)
        if gps is not None:
            lintang, bujur, waktu = gps
            ada_gps = "Ya"
            jumlah_punya_gps += 1
        else:
            lintang, bujur, waktu = "", "", ""
            ada_gps = "Tidak"

        tujuan_gambar = folder_gambar / rel.with_suffix(".jpg")
        tujuan_gambar.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(tujuan_gambar), hasil.plot())

        baris_csv.append({
            "nama_file": path_foto.name,
            "subfolder": str(rel.parent) if str(rel.parent) != "." else "",
            "ada_gps": ada_gps,
            "lintang": f"{lintang:.6f}" if lintang != "" else "",
            "bujur": f"{bujur:.6f}" if bujur != "" else "",
            "waktu_foto": waktu or "",
            "terdeteksi_retak": "Ya" if len(poligon) > 0 else "Tidak",
            "jumlah_area": len(poligon),
            "luas_persen": f"{luas:.3f}",
            "prioritas": prioritas,
            "retak_terdeteksi_benar": "",
            "ada_salah_deteksi": "",
            "catatan": "",
        })
        print(
            f"[{idx}/{len(daftar_foto)}] {rel} | GPS: {ada_gps} | "
            f"Luas: {luas:.2f}% ({prioritas})"
        )

    kolom = list(baris_csv[0].keys()) if baris_csv else []
    if kolom:
        with open(path_csv, "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=kolom)
            writer.writeheader()
            writer.writerows(baris_csv)

    print("\n=== Ringkasan Evaluasi Lapangan ===")
    print(f"Total foto diproses : {len(baris_csv)}")
    print(f"Memiliki GPS valid  : {jumlah_punya_gps}/{len(baris_csv)}")
    print(f"Sebaran prioritas   : {ringkasan_prioritas}")
    print(f"CSV evaluasi        : {path_csv}")
    print(f"Gambar overlay      : {folder_gambar}")


def main():
    parser = argparse.ArgumentParser(
        description="Batch evaluasi foto lapangan dengan best_seg.pt dan EXIF GPS."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=ROOT / "temp" / "foto_lapangan",
        help="Folder berisi foto lapangan (default: temp/foto_lapangan)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "temp" / "hasil_uji",
        help="Folder output CSV dan gambar hasil (default: temp/hasil_uji)",
    )
    args = parser.parse_args()
    proses_folder(args.input, args.output)


if __name__ == "__main__":
    main()
