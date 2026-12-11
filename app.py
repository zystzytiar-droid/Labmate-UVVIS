"""LabMate UV-Vis: pengolahan data spektrofotometri UV-Vis."""
import re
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


def cari_kombinasi(data, berurutan=False):
    """Coba semua kelompok data (minimal 3 titik) dan hitung regresinya.

    data harus sudah urut menurut konsentrasi.
    """
    x = data["Konsentrasi"].to_numpy(float)
    y = data["Rata-rata"].to_numpy(float)
    n = len(data)
    hasil = []
    for k in range(3, n + 1):
        if berurutan:
            pilihan = [tuple(range(i, i + k)) for i in range(n - k + 1)]
        else:
            pilihan = combinations(range(n), k)
        for idx in pilihan:
            xs, ys = x[list(idx)], y[list(idx)]
            if len(np.unique(xs)) < 3:
                continue
            r = regresi(xs, ys)
            if r and r[0] > 0:
                hasil.append({"Jumlah data": k, "idx": idx, "b": r[0], "a": r[1], "R2": r[2],
                              "Konsentrasi dipakai": "; ".join(f"{v:g}" for v in xs)})
    return pd.DataFrame(hasil)


def rekomendasi(tabel, target):
    """Data terbanyak yang R2-nya >= target; jika tidak ada, R2 tertinggi."""
    lolos = tabel[tabel["R2"] >= target - 1e-12]
    if len(lolos):
        return lolos.sort_values(["Jumlah data", "R2"], ascending=False).iloc[0], True
    return tabel.sort_values(["R2", "Jumlah data"], ascending=False).iloc[0], False


def ke_angka(seri):
    """Ubah teks menjadi angka. Desimal boleh koma atau titik."""
    teks = seri.astype("string").str.strip().str.replace(",", ".", regex=False)
    return pd.to_numeric(teks, errors="coerce").astype(float)


def cek_isian(df, kolom):
    """Nama kolom yang berisi tulisan bukan angka."""
    salah = []
    for k in kolom:
        terisi = df[k].astype("string").str.strip().fillna("") != ""
        if (terisi & ke_angka(df[k]).isna()).any():
            salah.append(k)
    return salah


def olah_ulangan(df, blanko=0.0):
    """Tambahkan rata-rata (dikurangi blanko), SD, dan %RSD."""
    df = df.copy()
    for k in ULANGAN:
        df[k] = ke_angka(df[k])
    rata = df[ULANGAN].mean(axis=1)
    df["Rata-rata"] = rata - blanko
    df["SD"] = df[ULANGAN].std(axis=1)
    df["%RSD"] = df["SD"] / rata * 100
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
  background: #EADFFF;
  border-radius: 28px; padding: 26px 24px; margin-bottom: 18px; text-align: center;
}
.kepala .judul { color: #4A3B69; font-size: 2.2rem; font-weight: 800; line-height: 1.2; }
.kepala .sub { color: #4A3B69; margin-top: 6px; }
.kepala .ikon { font-size: 1.7rem; letter-spacing: 12px; margin-bottom: 6px; }
.stButton button, .stDownloadButton button, .stFormSubmitButton button { border-radius: 999px; font-weight: 700; }
[data-testid="stMetric"] { background: #FFE8F1; border-radius: 22px; padding: 12px 16px; }
[data-testid="stMetric"] * { color: #4A3B69; }
[data-testid="stAlert"] > div, [data-testid="stExpander"] details { border-radius: 18px; }
</style>
<div class="kepala">
<div class="ikon">🌸🧪🔬✨</div>
<div class="judul">LabMate UV-Vis</div>
<div class="sub">Pengenceran, kurva kalibrasi, dan kadar sampel. Isi data, lalu tekan tombol ▶️ untuk memprosesnya.</div>
</div>
"""
st.markdown(GAYA, unsafe_allow_html=True)

satuan = st.sidebar.selectbox("Satuan konsentrasi", ["ppm", "mg/L", "µg/mL", "mM", "M"])
analis = st.sidebar.text_input("Nama analis")

tab1, tab2, tab3, tab4, tab5 = st.tabs(
    ["💧 Pengenceran", "📝 Data standar", "📈 Kurva kalibrasi", "🧫 Sampel", "📚 Riwayat"])

# ---------- 1. Pengenceran
with tab1:
    st.subheader("💧 Pengenceran larutan stok (C1 × V1 = C2 × V2)")
    with st.form("form_encer"):
        k1, k2 = st.columns(2)
        c1 = k1.number_input(f"Konsentrasi stok, C1 ({satuan})", min_value=0.0, value=100.0)
        v2 = k2.number_input("Volume tiap larutan standar, V2 (mL)", min_value=0.0, value=10.0)
        teks = st.text_input(f"Konsentrasi yang diinginkan ({satuan}), pisahkan dengan titik koma (;)",
                             "2; 4; 6; 8; 10")
        if st.form_submit_button("▶️ Hitung pengenceran", type="primary"):
            st.session_state["data_encer"] = (c1, v2, teks)
    if "data_encer" in st.session_state:
        c1, v2, teks = st.session_state["data_encer"]
        pemisah = ";" if ";" in teks else r",\s+|\s+"
        try:
            target_c = [float(t.strip().replace(",", ".")) for t in re.split(pemisah, teks) if t.strip()]
        except ValueError:
            target_c = []
            st.error("Isi hanya angka, dipisahkan titik koma. Contoh: 0,5; 1; 2")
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
standar = pd.DataFrame()
blanko = 0.0
with tab2:
    st.subheader("📝 Absorbansi larutan standar")
    st.caption("Angka di bawah hanya contoh. Ganti dengan data Anda (baris bisa ditambah), "
               "lalu tekan Proses. Desimal boleh pakai koma atau titik.")
    contoh = pd.DataFrame({
        "Konsentrasi": ["2", "4", "6", "8", "10"],
        "A1": ["0.152", "0.301", "0.449", "0.602", "0.748"],
        "A2": ["0.154", "0.303", "0.451", "0.600", "0.750"],
        "A3": ["0.153", "0.302", "0.450", "0.601", "0.749"],
    })
    teks_kolom = {k: st.column_config.TextColumn(k) for k in ["Konsentrasi"] + ULANGAN}
    with st.form("form_standar"):
        teks_blanko = st.text_input("Absorbansi blanko (isi 0 jika alat sudah dinolkan)", "0")
        isian = st.data_editor(contoh, num_rows="dynamic", column_config=teks_kolom,
                               key="tabel_standar")
        if st.form_submit_button("▶️ Proses data standar", type="primary"):
            st.session_state["data_standar"] = (isian.copy(), teks_blanko)

    if "data_standar" not in st.session_state:
        st.info("Tekan **Proses data standar** untuk menghitung.")
    else:
        mentah, teks_blanko = st.session_state["data_standar"]
        nilai_blanko = ke_angka(pd.Series([teks_blanko]))[0]
        salah = cek_isian(mentah, ["Konsentrasi"] + ULANGAN)
        if salah or pd.isna(nilai_blanko):
            st.error("Ada isian yang bukan angka pada: " + ", ".join(salah or ["blanko"]))
        else:
            blanko = float(nilai_blanko)
            standar = olah_ulangan(mentah, blanko)
            standar["Konsentrasi"] = ke_angka(standar["Konsentrasi"])
            standar = (standar.dropna(subset=["Konsentrasi", "Rata-rata"])
                       .sort_values("Konsentrasi").reset_index(drop=True))
            st.success(f"{len(standar)} data standar diproses. Lihat tab Kurva kalibrasi.")
            st.write("Hasil rata-rata (sudah dikurangi blanko):")
            st.dataframe(standar, hide_index=True)

# ---------- 3. Kurva kalibrasi
model = None
with tab3:
    st.subheader("📈 Kurva kalibrasi dan regresi linear")
    if len(standar) < 3:
        st.warning("Isi minimal 3 data standar di tab Data standar, lalu tekan Proses.")
    elif len(standar) > 15:
        st.warning("Maksimal 15 data standar.")
    else:
        target_r2 = st.number_input("Target R²", 0.0, 1.0, 0.9999, 0.0001, format="%.4f")
        cara = st.radio("Cara mencari rekomendasi",
                        ["Semua kombinasi", "Konsentrasi berurutan saja"], horizontal=True)
        tabel = cari_kombinasi(standar, cara.startswith("Konsentrasi"))
        if tabel.empty:
            st.error("Regresi tidak dapat dibuat. Periksa apakah absorbansi naik terhadap konsentrasi.")
        else:
            saran, lolos = rekomendasi(tabel, target_r2)
            pesan = (f"Rekomendasi: {saran['Jumlah data']} data "
                     f"({saran['Konsentrasi dipakai']} {satuan}), R² = {saran['R2']:.6f}")
            if lolos:
                st.success(pesan)
            else:
                st.warning(pesan + ". Ini R² tertinggi yang bisa dicapai; belum menyentuh target.")

            buang = [f"{v:g}" for i, v in enumerate(standar["Konsentrasi"]) if i not in saran["idx"]]
            if buang:
                st.caption(f"Tidak dipakai pada rekomendasi: {'; '.join(buang)} {satuan}")

            with st.expander("R² terbaik untuk tiap jumlah data"):
                terbaik = (tabel.sort_values("R2", ascending=False)
                           .drop_duplicates("Jumlah data").sort_values("Jumlah data"))
                st.dataframe(terbaik[["Jumlah data", "Konsentrasi dipakai", "R2"]], hide_index=True,
                             column_config={"R2": st.column_config.NumberColumn("R²", format="%.6f")})

            pakai = st.radio("Data yang dipakai untuk menghitung sampel",
                             ["Rekomendasi", "Semua data", "Pilih sendiri"], horizontal=True)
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
                m3.metric("R²", f"{r2:.6f}")
                st.code(persamaan)

                titik = standar[["Konsentrasi", "Rata-rata"]].copy()
                titik["Status"] = np.where(titik.index.isin(idx), "Dipakai", "Tidak dipakai")
                xs = np.array([model["min"], model["max"]])
                garis = pd.DataFrame({"Konsentrasi": xs, "Rata-rata": a + b * xs})
                sumbu_x = alt.X("Konsentrasi:Q", title=f"Konsentrasi ({satuan})")
                sumbu_y = alt.Y("Rata-rata:Q", title="Absorbansi")
                grafik = (alt.Chart(titik).mark_circle(size=90)
                          .encode(x=sumbu_x, y=sumbu_y, color=alt.Color("Status:N", scale=alt.Scale(
                                      domain=["Dipakai", "Tidak dipakai"], range=["#8E6FD8", "#C9C4D6"])),
                                  tooltip=["Konsentrasi", "Rata-rata", "Status"])
                          + alt.Chart(garis).mark_line(color="#F27BA9").encode(x=sumbu_x, y=sumbu_y))
                st.altair_chart(grafik)

# ---------- 4. Sampel
with tab4:
    st.subheader("🧫 Konsentrasi sampel dan faktor pengenceran")
    st.caption("FP = volume akhir ÷ volume yang dipipet. Isi keduanya 1 jika tidak diencerkan.")
    contoh_s = pd.DataFrame({"Nama sampel": ["Sampel 1"], "V pipet (mL)": ["1"],
                             "V akhir (mL)": ["10"], "A1": ["0.375"], "A2": ["0.377"], "A3": ["0.376"]})
    kolom_angka = ["V pipet (mL)", "V akhir (mL)"] + ULANGAN
    with st.form("form_sampel"):
        isian_s = st.data_editor(contoh_s, num_rows="dynamic", key="tabel_sampel",
                                 column_config={k: st.column_config.TextColumn(k) for k in kolom_angka})
        if st.form_submit_button("▶️ Proses sampel", type="primary"):
            st.session_state["data_sampel"] = isian_s.copy()

    if model is None:
        st.info("Proses dulu data standar sampai kurva kalibrasinya terbentuk.")
    elif "data_sampel" not in st.session_state:
        st.info("Tekan **Proses sampel** untuk menghitung.")
    else:
        mentah_s = st.session_state["data_sampel"]
        salah = cek_isian(mentah_s, kolom_angka)
        s = olah_ulangan(mentah_s, blanko)
        for kolom in ["V pipet (mL)", "V akhir (mL)"]:
            s[kolom] = ke_angka(s[kolom])
        s = s.dropna(subset=["Rata-rata", "V pipet (mL)", "V akhir (mL)"])
        s = s[(s["V pipet (mL)"] > 0) & (s["V akhir (mL)"] >= s["V pipet (mL)"])]
        if salah:
            st.error("Ada isian yang bukan angka pada: " + ", ".join(salah))
        elif s.empty:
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
            if st.button("💾 Simpan ke riwayat"):
                waktu = datetime.now(WIB).strftime("%Y-%m-%d %H:%M:%S")
                try:
                    simpan_riwayat([
                        (waktu, analis, str(d["Nama sampel"]), model["persamaan"], model["r2"],
                         float(d["Rata-rata"]), float(d["C terukur"]), float(d["FP"]),
                         float(d["C sampel asli"]), satuan, str(d["Keterangan"]))
                        for _, d in s.iterrows()])
                    st.success(f"{len(s)} hasil tersimpan. Lihat tab Riwayat.")
                except Exception as e:
                    st.error(f"Gagal menyimpan: {e}")

# ---------- 5. Riwayat
with tab5:
    st.subheader("📚 Riwayat hasil analisis")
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
