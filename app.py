"""LabMate UV-Vis: pengolahan data spektrofotometri UV-Vis."""
import sqlite3
from datetime import datetime, timedelta, timezone
from itertools import combinations

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

DB = "riwayat.db"
ULANGAN = ["A1", "A2", "A3"]
WIB = timezone(timedelta(hours=7))


# ---------------------------------------------------------------- Perhitungan
def regresi(x, y):
    """Regresi linear y = a + bx. Hasil: (b, a, R2) atau None."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 2 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return None
    b, a = np.polyfit(x, y, 1)
    ss_res = np.sum((y - (a + b * x)) ** 2)
    ss_tot = np.sum((y - y.mean()) ** 2)
    return float(b), float(a), float(1 - ss_res / ss_tot)


def cari_kombinasi(data, berurutan=True):
    """Coba semua kelompok data (minimal 3 titik) dan hitung regresinya.

    data harus sudah urut menurut konsentrasi.
    """
    n = len(data)
    hasil = []
    for k in range(3, n + 1):
        if berurutan:
            pilihan = [tuple(range(i, i + k)) for i in range(n - k + 1)]
        else:
            pilihan = combinations(range(n), k)
        for idx in pilihan:
            sub = data.iloc[list(idx)]
            r = regresi(sub["Konsentrasi"], sub["Rata-rata"])
            if r and r[0] > 0:
                hasil.append({"Jumlah data": k, "idx": idx, "b": r[0], "a": r[1], "R2": r[2],
                              "Konsentrasi dipakai": ", ".join(f"{v:g}" for v in sub["Konsentrasi"])})
    return pd.DataFrame(hasil)


def rekomendasi(tabel, target):
    """Data terbanyak yang R2-nya >= target; jika tidak ada, R2 tertinggi."""
    lolos = tabel[tabel["R2"] >= target]
    if len(lolos):
        return lolos.sort_values(["Jumlah data", "R2"], ascending=False).iloc[0], True
    return tabel.sort_values(["R2", "Jumlah data"], ascending=False).iloc[0], False


def olah_ulangan(df, blanko=0.0):
    """Tambahkan rata-rata (dikurangi blanko), SD, dan %RSD."""
    df = df.copy()
    ulang = df[ULANGAN].apply(pd.to_numeric, errors="coerce")
    df["Rata-rata"] = ulang.mean(axis=1) - blanko
    df["SD"] = ulang.std(axis=1)
    df["%RSD"] = df["SD"] / ulang.mean(axis=1) * 100
    return df


# ---------------------------------------------------------------- Riwayat
def buka_db():
    con = sqlite3.connect(DB)
    con.execute("""CREATE TABLE IF NOT EXISTS riwayat (
        waktu TEXT, analis TEXT, sampel TEXT, persamaan TEXT, r2 REAL,
        absorbansi REAL, c_terukur REAL, fp REAL, c_asli REAL, satuan TEXT,
        keterangan TEXT)""")
    return con


def simpan_riwayat(baris):
    con = buka_db()
    with con:
        con.executemany("INSERT INTO riwayat VALUES (?,?,?,?,?,?,?,?,?,?,?)", baris)
    con.close()


def baca_riwayat():
    con = buka_db()
    df = pd.read_sql("SELECT * FROM riwayat ORDER BY waktu DESC", con)
    con.close()
    return df


def hapus_riwayat():
    con = buka_db()
    with con:
        con.execute("DELETE FROM riwayat")
    con.close()


# ---------------------------------------------------------------- Tampilan
st.set_page_config(page_title="LabMate UV-Vis", page_icon="🧪", layout="wide")
GAYA = """
<style>
.kepala {
  background: linear-gradient(rgba(0,0,0,.28), rgba(0,0,0,.28)),
    linear-gradient(90deg, #4B0082, #3F3FD8, #0A7FC2, #12946B, #B8A000, #D96A00, #C4122F);
  border-radius: 16px; padding: 28px 24px; margin-bottom: 18px;
}
.kepala .judul { color: #fff; font-size: 2.2rem; font-weight: 800; line-height: 1.2;
  text-shadow: 0 2px 6px rgba(0,0,0,.45); }
.kepala .sub { color: #fff; margin-top: 6px; text-shadow: 0 1px 4px rgba(0,0,0,.6); }
.stButton button, .stDownloadButton button { border-radius: 999px; }
[data-testid="stMetric"] { background: #F3EEFC; border-left: 5px solid #5B2BB5;
  border-radius: 10px; padding: 10px 14px; }
[data-testid="stMetric"] * { color: #1F1F2E; }
</style>
<div class="kepala">
<div class="judul">🧪 LabMate UV-Vis</div>
<div class="sub">Pengenceran, kurva kalibrasi, dan kadar sampel. Gunakan titik untuk angka desimal.</div>
</div>
"""
st.markdown(GAYA, unsafe_allow_html=True)

satuan = st.sidebar.selectbox("Satuan konsentrasi", ["ppm", "mg/L", "µg/mL", "mM", "M"])
analis = st.sidebar.text_input("Nama analis")

tab1, tab2, tab3, tab4, tab5 = st.tabs(
    ["1. Pengenceran", "2. Data standar", "3. Kurva kalibrasi", "4. Sampel", "5. Riwayat"])

# ---------- 1. Pengenceran
with tab1:
    st.subheader("Pengenceran larutan stok (C1 × V1 = C2 × V2)")
    k1, k2 = st.columns(2)
    c1 = k1.number_input(f"Konsentrasi stok, C1 ({satuan})", min_value=0.0, value=100.0)
    v2 = k2.number_input("Volume tiap larutan standar, V2 (mL)", min_value=0.0, value=10.0)
    teks = st.text_input(f"Konsentrasi yang diinginkan ({satuan}), pisahkan dengan koma", "2, 4, 6, 8, 10")
    try:
        target_c = [float(t) for t in teks.split(",") if t.strip()]
    except ValueError:
        target_c = []
        st.error("Isi hanya angka, dipisahkan koma. Desimal memakai titik.")
    if target_c:
        if c1 <= 0 or v2 <= 0:
            st.warning("C1 dan V2 harus lebih dari 0.")
        elif any(c <= 0 or c > c1 for c in target_c):
            st.warning("Konsentrasi tujuan harus lebih dari 0 dan tidak melebihi konsentrasi stok.")
        else:
            st.dataframe(pd.DataFrame({
                f"C2 ({satuan})": target_c,
                "V1 stok dipipet (mL)": [round(c * v2 / c1, 4) for c in target_c],
                "Encerkan hingga (mL)": [v2] * len(target_c),
            }), hide_index=True)

# ---------- 2. Data standar
with tab2:
    st.subheader("Absorbansi larutan standar")
    st.caption("Angka di bawah hanya contoh. Ganti dengan data Anda; baris bisa ditambah.")
    blanko = st.number_input("Absorbansi blanko (isi 0 jika alat sudah dinolkan)",
                             value=0.0, format="%.4f")
    contoh = pd.DataFrame({
        "Konsentrasi": [2.0, 4.0, 6.0, 8.0, 10.0],
        "A1": [0.152, 0.301, 0.449, 0.602, 0.748],
        "A2": [0.154, 0.303, 0.451, 0.600, 0.750],
        "A3": [0.153, 0.302, 0.450, 0.601, 0.749],
    })
    angka = {k: st.column_config.NumberColumn(k, format="%.4f") for k in ULANGAN}
    isian = st.data_editor(contoh, num_rows="dynamic", column_config=angka, key="standar")
    standar = olah_ulangan(isian, blanko)
    standar["Konsentrasi"] = pd.to_numeric(standar["Konsentrasi"], errors="coerce")
    standar = (standar.dropna(subset=["Konsentrasi", "Rata-rata"])
               .sort_values("Konsentrasi").reset_index(drop=True))
    st.write("Hasil rata-rata (sudah dikurangi blanko):")
    st.dataframe(standar, hide_index=True)

# ---------- 3. Kurva kalibrasi
model = None
with tab3:
    st.subheader("Kurva kalibrasi dan regresi linear")
    if len(standar) < 3:
        st.warning("Masukkan minimal 3 data standar.")
    elif len(standar) > 15:
        st.warning("Maksimal 15 data standar.")
    else:
        target_r2 = st.number_input("Target R² minimal", 0.0, 1.0, 0.995, 0.001, format="%.4f")
        cara = st.radio("Cara mencari rekomendasi",
                        ["Konsentrasi berurutan (disarankan)", "Semua kombinasi"], horizontal=True)
        tabel = cari_kombinasi(standar, cara.startswith("Konsentrasi"))
        if tabel.empty:
            st.error("Regresi tidak dapat dibuat. Periksa apakah absorbansi naik terhadap konsentrasi.")
        else:
            saran, lolos = rekomendasi(tabel, target_r2)
            pesan = (f"Rekomendasi: {saran['Jumlah data']} data "
                     f"({saran['Konsentrasi dipakai']} {satuan}), R² = {saran['R2']:.5f}")
            if lolos:
                st.success(pesan)
            else:
                st.warning(pesan + ". Belum mencapai target; periksa kembali larutan standar.")

            with st.expander("R² terbaik untuk tiap jumlah data"):
                terbaik = (tabel.sort_values("R2", ascending=False)
                           .drop_duplicates("Jumlah data").sort_values("Jumlah data"))
                st.dataframe(terbaik[["Jumlah data", "Konsentrasi dipakai", "R2"]], hide_index=True,
                             column_config={"R2": st.column_config.NumberColumn("R²", format="%.5f")})

            pakai = st.radio("Data yang dipakai untuk menghitung sampel",
                             ["Semua data", "Rekomendasi", "Pilih sendiri"], horizontal=True)
            if pakai == "Semua data":
                idx = list(range(len(standar)))
            elif pakai == "Rekomendasi":
                idx = list(saran["idx"])
            else:
                idx = st.multiselect(
                    "Pilih minimal 3 data", list(range(len(standar))),
                    default=list(range(len(standar))),
                    format_func=lambda i: f"{standar['Konsentrasi'][i]:g} {satuan}")

            dipakai = standar.iloc[idx]
            r = regresi(dipakai["Konsentrasi"], dipakai["Rata-rata"]) if len(idx) >= 3 else None
            if r is None or r[0] <= 0:
                st.error("Pilih minimal 3 data yang absorbansinya naik terhadap konsentrasi.")
            else:
                b, a, r2 = r
                persamaan = f"y = {b:.5f}x {'+' if a >= 0 else '-'} {abs(a):.5f}"
                model = {"b": b, "a": a, "r2": r2, "persamaan": persamaan,
                         "min": dipakai["Konsentrasi"].min(), "max": dipakai["Konsentrasi"].max()}
                m1, m2, m3 = st.columns(3)
                m1.metric("Slope (b)", f"{b:.5f}")
                m2.metric("Intersep (a)", f"{a:.5f}")
                m3.metric("R²", f"{r2:.5f}")
                st.code(persamaan)

                titik = standar[["Konsentrasi", "Rata-rata"]].copy()
                titik["Status"] = np.where(titik.index.isin(idx), "Dipakai", "Tidak dipakai")
                xs = np.array([model["min"], model["max"]])
                garis = pd.DataFrame({"Konsentrasi": xs, "Rata-rata": a + b * xs})
                sumbu_x = alt.X("Konsentrasi:Q", title=f"Konsentrasi ({satuan})")
                sumbu_y = alt.Y("Rata-rata:Q", title="Absorbansi")
                grafik = (alt.Chart(titik).mark_circle(size=90)
                          .encode(x=sumbu_x, y=sumbu_y, color=alt.Color("Status:N", scale=alt.Scale(
                                      domain=["Dipakai", "Tidak dipakai"], range=["#5B2BB5", "#9AA0A6"])),
                                  tooltip=["Konsentrasi", "Rata-rata", "Status"])
                          + alt.Chart(garis).mark_line(color="#C4122F").encode(x=sumbu_x, y=sumbu_y))
                st.altair_chart(grafik)

# ---------- 4. Sampel
with tab4:
    st.subheader("Konsentrasi sampel dan faktor pengenceran")
    if model is None:
        st.info("Buat dulu kurva kalibrasi yang valid pada tab 3.")
    else:
        st.caption("FP = volume akhir ÷ volume yang dipipet. Isi keduanya 1 jika tidak diencerkan.")
        contoh_s = pd.DataFrame({"Nama sampel": ["Sampel 1"], "V pipet (mL)": [1.0],
                                 "V akhir (mL)": [10.0], "A1": [0.375], "A2": [0.377], "A3": [0.376]})
        isian_s = st.data_editor(contoh_s, num_rows="dynamic", column_config=angka, key="sampel")
        s = olah_ulangan(isian_s, blanko)
        for kolom in ["V pipet (mL)", "V akhir (mL)"]:
            s[kolom] = pd.to_numeric(s[kolom], errors="coerce")
        s = s.dropna(subset=["Rata-rata", "V pipet (mL)", "V akhir (mL)"])
        s = s[(s["V pipet (mL)"] > 0) & (s["V akhir (mL)"] >= s["V pipet (mL)"])]
        if s.empty:
            st.warning("Lengkapi data sampel. V pipet harus > 0 dan tidak melebihi V akhir.")
        else:
            s["FP"] = s["V akhir (mL)"] / s["V pipet (mL)"]
            s["C terukur"] = (s["Rata-rata"] - model["a"]) / model["b"]
            s["C sampel asli"] = s["C terukur"] * s["FP"]
            s["Keterangan"] = np.where(s["C terukur"].between(model["min"], model["max"]),
                                       "Dalam rentang kurva", "Di luar rentang kurva")
            s["Nama sampel"] = s["Nama sampel"].fillna("Tanpa nama")
            st.dataframe(s[["Nama sampel", "Rata-rata", "SD", "%RSD", "FP",
                            "C terukur", "C sampel asli", "Keterangan"]], hide_index=True)
            if (s["Keterangan"] != "Dalam rentang kurva").any():
                st.warning("Ada sampel di luar rentang kurva. Atur pengencerannya lalu ukur ulang.")
            if st.button("Simpan ke riwayat"):
                waktu = datetime.now(WIB).strftime("%Y-%m-%d %H:%M:%S")
                simpan_riwayat([
                    (waktu, analis, str(d["Nama sampel"]), model["persamaan"], model["r2"],
                     float(d["Rata-rata"]), float(d["C terukur"]), float(d["FP"]),
                     float(d["C sampel asli"]), satuan, d["Keterangan"])
                    for _, d in s.iterrows()])
                st.success("Hasil tersimpan.")

# ---------- 5. Riwayat
with tab5:
    st.subheader("Riwayat hasil analisis")
    st.caption("Unduh CSV sebagai arsip: data di server online bisa hilang saat aplikasi dimulai ulang.")
    riwayat = baca_riwayat()
    if riwayat.empty:
        st.info("Belum ada riwayat.")
    else:
        st.dataframe(riwayat, hide_index=True)
        st.download_button("Unduh CSV", riwayat.to_csv(index=False).encode("utf-8-sig"),
                           "riwayat_labmate.csv", "text/csv")
        yakin = st.checkbox("Saya yakin ingin menghapus semua riwayat")
        if st.button("Hapus riwayat", disabled=not yakin):
            hapus_riwayat()
            st.rerun()
