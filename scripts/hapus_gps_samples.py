"""Salin foto demo terpilih ke folder samples/ sambil menghapus seluruh metadata EXIF/GPS.

Contoh pemakaian:
    python scripts/hapus_gps_samples.py --input temp/foto_demo --output samples
"""

import argparse
import sys
from pathlib import Path

from PIL import Image, ImageOps, UnidentifiedImageError

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.exif_utils import baca_gps  # noqa: E402

EKSTENSI_DIDUKUNG = {".jpg", ".jpeg", ".png"}


def salin_tanpa_exif(folder_input: Path, folder_output: Path):
    """Salin semua JPG/PNG dari folder_input ke folder_output tanpa metadata EXIF/GPS."""
    if not folder_input.exists():
        raise FileNotFoundError(f"Folder input tidak ditemukan: {folder_input}")

    daftar_foto = sorted(
        p for p in folder_input.iterdir()
        if p.is_file() and p.suffix.lower() in EKSTENSI_DIDUKUNG
    )
    if not daftar_foto:
        print(f"Tidak ada file JPG/JPEG/PNG ditemukan di: {folder_input}")
        return

    folder_output.mkdir(parents=True, exist_ok=True)
    berhasil = 0

    for path_asal in daftar_foto:
        tujuan = folder_output / path_asal.name
        try:
            with Image.open(path_asal) as img:
                # Putar piksel sesuai orientasi EXIF sebelum metadata dihapus
                bersih = ImageOps.exif_transpose(img)
                if bersih.mode not in ("RGB", "L"):
                    bersih = bersih.convert("RGB")
                if tujuan.suffix.lower() in {".jpg", ".jpeg"}:
                    bersih.save(tujuan, format="JPEG", quality=92)
                else:
                    bersih.save(tujuan, format="PNG")
        except (UnidentifiedImageError, OSError) as exc:
            print(f"[GAGAL] {path_asal.name}: {exc}")
            continue

        # Verifikasi ulang bahwa GPS dan EXIF benar-benar kosong
        gps_terbaca = baca_gps(tujuan)
        with Image.open(tujuan) as cek:
            panjang_exif = len(cek.getexif())

        if gps_terbaca is None and panjang_exif == 0:
            print(f"[AMAN] {tujuan.name} (EXIF & GPS bersih)")
            berhasil += 1
        else:
            print(f"[PERINGATAN] {tujuan.name} masih memiliki sisa metadata (EXIF={panjang_exif}, GPS={gps_terbaca})")

    print(f"\nSelesai: {berhasil}/{len(daftar_foto)} foto aman disimpan di {folder_output}.")
    if berhasil > 0:
        print("Catatan: .gitignore mengabaikan *.jpg/*.jpeg. Untuk commit ke repo, jalankan:")
        print("  git add -f samples/*.jpg")


def main():
    parser = argparse.ArgumentParser(
        description="Salin foto demo tanpa metadata EXIF/GPS ke folder samples/."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=ROOT / "temp" / "foto_demo",
        help="Folder berisi foto demo terpilih (default: temp/foto_demo)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "samples",
        help="Folder tujuan bebas GPS (default: samples)",
    )
    args = parser.parse_args()
    salin_tanpa_exif(args.input, args.output)


if __name__ == "__main__":
    main()
