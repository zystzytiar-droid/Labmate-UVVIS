# LabMate UV-Vis

Aplikasi Streamlit untuk mengolah data spektrofotometri UV-Vis.

## Fitur
- Perhitungan pengenceran larutan stok
- Input absorbansi triplo, rata-rata, SD, dan %RSD
- Kurva kalibrasi, regresi linear, dan R²
- Rekomendasi data regresi terbaik (minimal 3 titik)
- Konsentrasi sampel dan faktor pengenceran
- Riwayat hasil analisis (SQLite + unduh CSV)

## Menjalankan di komputer
    pip install -r requirements.txt
    streamlit run app.py
