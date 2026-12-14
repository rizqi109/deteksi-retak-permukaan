# Fungsi untuk membuat peta lokasi retak
import html

import folium

# Warna titik per prioritas (hijau rendah, kuning sedang, merah tinggi)
WARNA_PRIORITAS = {
    "rendah": "#2ecc71",
    "sedang": "#f1c40f",
    "tinggi": "#e74c3c",
}
WARNA_LAIN = "#3498db"   # prioritas tidak dikenal

# Pusat dan zoom awal jika belum ada titik (seluruh Indonesia)
PUSAT_INDONESIA = [-2.5, 118.0]


def buat_peta(daftar_titik):
    """
    Membuat peta lokasi retak berdasarkan koordinat GPS.

    Parameter:
        daftar_titik: list dictionary, tiap titik berisi
            nama_file, lintang, bujur, luas (persen), prioritas.

    Return:
        Objek peta Folium.
    """
    if not daftar_titik:
        return folium.Map(location=PUSAT_INDONESIA, zoom_start=5)

    peta = folium.Map(location=[daftar_titik[0]["lintang"], daftar_titik[0]["bujur"]],
                      zoom_start=17)

    for titik in daftar_titik:
        lintang = titik["lintang"]
        bujur = titik["bujur"]
        prioritas = str(titik.get("prioritas", "")).lower()
        warna = WARNA_PRIORITAS.get(prioritas, WARNA_LAIN)

        # html.escape: nama file dari pengguna tidak boleh dianggap kode HTML
        nama = html.escape(str(titik.get("nama_file", "-")))
        luas = titik.get("luas")
        # koma desimal, sama dengan tampilan app.py, slide, dan README
        teks_luas = f"{luas:.2f}%".replace(".", ",") if luas is not None else "-"

        popup = (
            f"<b>{nama}</b><br>"
            f"Luas retak: {teks_luas}<br>"
            f"Prioritas: {prioritas.capitalize() or '-'}<br>"
            f"Koordinat: {lintang:.6f}, {bujur:.6f}"
        )

        folium.CircleMarker(
            location=[lintang, bujur],
            radius=9,
            color=warna,
            fill=True,
            fill_color=warna,
            fill_opacity=0.85,
            popup=folium.Popup(popup, max_width=250),
            tooltip=f"{nama} - {prioritas.capitalize() or '-'}",
        ).add_to(peta)

    # Lebih dari satu titik: atur zoom supaya semua titik terlihat
    if len(daftar_titik) > 1:
        # padding (piksel) supaya titik di ujung tidak terpotong tepi peta
        peta.fit_bounds([[t["lintang"], t["bujur"]] for t in daftar_titik], padding=(40, 40))

    return peta
