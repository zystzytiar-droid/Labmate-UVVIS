"""LabMate UV-Vis: dashboard pengolahan data spektrofotometri UV-Vis.

Jalankan:  streamlit run app.py
"""
import io
import re
import sqlite3
from datetime import datetime, timedelta, timezone
from itertools import combinations

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

DB = "riwayat.db"
WIB = timezone(timedelta(hours=7))
UNGU, PINK, ABU = "#8E6FD8", "#E0528A", "#B9B4C7"


# ============================================================ PERHITUNGAN
def ke_angka(seri):
    """Teks menjadi angka. Desimal boleh koma atau titik."""
    teks = pd.Series(seri).astype("string").str.strip().str.replace(",", ".", regex=False)
    return pd.to_numeric(teks, errors="coerce").astype(float).replace([np.inf, -np.inf], np.nan)


def bersihkan(df, angka, nama=None):
    """Ubah kolom angka. Hasil: (tabel baris lengkap, daftar pesan masalah)."""
    d = df.copy()
    terisi = pd.DataFrame({k: d[k].astype("string").str.strip().fillna("") != "" for k in angka})
    pesan = []
    for k in angka:
        d[k] = ke_angka(d[k])
        if (terisi[k] & d[k].isna()).any():
            pesan.append(f"Kolom '{k}' berisi tulisan yang bukan angka.")
    kurang = terisi.any(axis=1) & d[angka].isna().any(axis=1)
    if kurang.any():
        pesan.append(f"{int(kurang.sum())} baris belum lengkap sehingga tidak dihitung.")
    d = d.dropna(subset=angka).reset_index(drop=True)
    if nama:
        isi = d[nama].astype("string").str.strip().fillna("")
        d[nama] = [n or f"Sampel {i + 1}" for i, n in enumerate(isi)]
    return d, pesan


def regresi(x, y):
    """Regresi linear y = a + bx. Hasil: dict atau None."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 2 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return None
    b, a = np.polyfit(x, y, 1)
    ss_res = float(np.sum((y - (a + b * x)) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    syx = float(np.sqrt(ss_res / (len(x) - 2))) if len(x) > 2 else float("nan")
    return {"b": float(b), "a": float(a), "r2": 1 - ss_res / ss_tot, "syx": syx}


def cari_kombinasi(x, y, berurutan=False):
    """Regresi semua kelompok data (minimal 3 titik). x harus sudah urut."""
    x, y, n = np.asarray(x, float), np.asarray(y, float), len(x)
    hasil = []
    for k in range(3, n + 1):
        pilihan = ([tuple(range(i, i + k)) for i in range(n - k + 1)] if berurutan
                   else combinations(range(n), k))
        for idx in pilihan:
            i = list(idx)
            if len(np.unique(x[i])) < 3:
                continue
            r = regresi(x[i], y[i])
            if r and r["b"] > 0:
                hasil.append({"Jumlah data": k, "idx": idx, "R2": r["r2"],
                              "Konsentrasi dipakai": "; ".join(f"{v:g}" for v in x[i])})
    return pd.DataFrame(hasil)


def rekomendasi(tabel, target):
    """Data terbanyak yang R2-nya >= target; jika tidak ada, R2 tertinggi."""
    lolos = tabel[tabel["R2"] >= target - 1e-12]
    if len(lolos):
        return lolos.sort_values(["Jumlah data", "R2"], ascending=False).iloc[0], True
    return tabel.sort_values(["R2", "Jumlah data"], ascending=False).iloc[0], False


def aktivitas(a_sampel, a_kontrol, rumus):
    """Persen inhibisi / reduksi (atau absorbansi langsung)."""
    a = np.asarray(a_sampel, float)
    if rumus == "inhibisi":
        return (a_kontrol - a) / a_kontrol * 100
    if rumus == "reduksi_sampel":
        return (a - a_kontrol) / a * 100
    if rumus == "reduksi_kontrol":
        return (a - a_kontrol) / a_kontrol * 100
    return a


def hitung_x50(c, y, model="Linear", target=50.0):
    """Konsentrasi saat respons = target (IC50 / EC50)."""
    c, y = np.asarray(c, float), np.asarray(y, float)
    if model == "Logaritmik":
        if np.any(c <= 0):
            return None
        x = np.log(c)
    else:
        x = c
    if len(np.unique(c)) < 3:
        return None
    r = regresi(x, y)
    if r is None or r["b"] <= 0:
        return None
    x50 = (target - r["a"]) / r["b"]
    with np.errstate(over="ignore"):
        r["x50"] = float(np.exp(x50)) if model == "Logaritmik" else float(x50)
    return r


def kategori_ic50(ic50_ugml):
    for batas, nama in [(50, "Sangat kuat"), (100, "Kuat"), (150, "Sedang"), (200, "Lemah")]:
        if ic50_ugml < batas:
            return nama
    return "Sangat lemah"


def kategori_aai(aai):
    if aai > 2:
        return "Sangat kuat"
    if aai >= 1:
        return "Kuat"
    return "Sedang" if aai >= 0.5 else "Lemah"


def baca_dua_kolom(teks):
    """Baca data x;y dari teks tempelan atau berkas CSV/TXT."""
    hasil = []
    for baris in teks.splitlines():
        baris = baris.strip()
        if re.search(r"[;\t]", baris):
            bagian = re.split(r"[;\t]+", baris)
        elif re.search(r"\s", baris):
            bagian = [b.rstrip(",") for b in baris.split()]
        else:
            bagian = baris.split(",")
            if len(bagian) != 2:
                continue
        if len(bagian) >= 2:
            x, y = ke_angka(bagian[:2])
            if not (np.isnan(x) or np.isnan(y)):
                hasil.append((x, y))
    return pd.DataFrame(hasil, columns=["x", "y"]).sort_values("x").reset_index(drop=True)


def cari_puncak(y, minimal=0.01):
    """Indeks puncak yang menonjol setidaknya `minimal` satuan absorbansi."""
    y = np.asarray(y, float)
    puncak = []
    for i in range(1, len(y) - 1):
        if not (y[i] > y[i - 1] and y[i] >= y[i + 1]):
            continue
        dasar = []
        for sisi in (y[:i][::-1], y[i + 1:]):
            lebih = np.flatnonzero(sisi > y[i])
            dasar.append(sisi[:lebih[0] if len(lebih) else len(sisi)].min(initial=y[i]))
        if y[i] - max(dasar) >= minimal:
            puncak.append(i)
    return puncak


# ============================================================ RIWAYAT
def buka_db():
    con = sqlite3.connect(DB)
    con.execute("""CREATE TABLE IF NOT EXISTS riwayat_v2 (
        waktu TEXT, analis TEXT, modul TEXT, sampel TEXT, parameter TEXT,
        nilai REAL, satuan TEXT, keterangan TEXT)""")
    return con


def simpan_riwayat(modul, baris):
    waktu = datetime.now(WIB).strftime("%Y-%m-%d %H:%M:%S")
    analis = st.session_state.get("w_analis", "")
    con = buka_db()
    with con:
        con.executemany("INSERT INTO riwayat_v2 VALUES (?,?,?,?,?,?,?,?)",
                        [(waktu, analis, modul, str(s), p, float(n), u, k) for s, p, n, u, k in baris])
    con.close()


# ============================================================ KOMPONEN TAMPILAN
def awal(kunci, nilai):
    """Nilai awal widget; isinya tetap ada saat pindah menu."""
    st.session_state.setdefault(kunci, nilai)
    return kunci


def tabel_isian(kunci, contoh):
    """Tabel yang bisa diisi, ditambah barisnya, dan tidak hilang saat pindah menu."""
    ed = f"ed_{kunci}"
    if ed not in st.session_state:
        st.session_state[f"dasar_{kunci}"] = st.session_state.get(f"simpan_{kunci}", contoh)
    return st.data_editor(
        st.session_state[f"dasar_{kunci}"], key=ed, num_rows="dynamic", hide_index=True,
        column_config={k: st.column_config.TextColumn(k) for k in contoh.columns})


def df_teks(**kolom):
    return pd.DataFrame({k.replace("_", " "): [str(v) for v in isi] for k, isi in kolom.items()})


def tampil_pesan(pesan):
    for p in pesan:
        st.warning(p)


def grafik_regresi(titik, garis, judul_x, judul_y, acuan=None):
    """titik: kolom x, y, Seri. garis: kolom x, y, Seri. acuan: garis datar putus-putus."""
    x = alt.X("x:Q", title=judul_x)
    y = alt.Y("y:Q", title=judul_y)
    warna = alt.Color("Seri:N", title=None, legend=alt.Legend(orient="bottom"),
                      scale=alt.Scale(range=[UNGU, PINK, "#2A9D8F", "#E08A1E", "#3B7DD8", "#8A8F3A", ABU]))
    lapis = alt.Chart(titik).mark_circle(size=90).encode(
        x=x, y=y, color=warna, tooltip=["Seri", "x", "y"])
    if len(garis):
        lapis += alt.Chart(garis).mark_line().encode(x=x, y=y, color=warna)
    if acuan is not None:
        lapis += alt.Chart(pd.DataFrame({"y": [acuan]})).mark_rule(
            strokeDash=[5, 4], color="#6B6580").encode(y="y:Q")
    st.altair_chart(lapis, width="stretch")


def tombol_hasil(modul, kunci, lembar, riwayat):
    """Tombol simpan ke riwayat dan unduh Excel."""
    k1, k2 = st.columns(2)
    if k1.button("💾 Simpan ke riwayat", key=f"btn_simpan_{kunci}"):
        try:
            simpan_riwayat(modul, riwayat)
            st.success(f"{len(riwayat)} hasil tersimpan di menu Riwayat.")
        except Exception as e:
            st.error(f"Gagal menyimpan: {e}")
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as tulis:
        for nama, df in lembar.items():
            df.to_excel(tulis, sheet_name=re.sub(r"[\[\]:*?/\\]", "-", nama)[:31], index=False)
    k2.download_button("⬇️ Unduh Excel", buf.getvalue(), f"labmate_{kunci}.xlsx",
                       key=f"btn_xlsx_{kunci}")


def kurva_kalibrasi(kunci, standar, blanko, satuan):
    """Tampilkan kurva kalibrasi dan kembalikan modelnya (atau None)."""
    d = standar.assign(**{"A terkoreksi": standar["Absorbansi"] - blanko})
    d = d.sort_values("Konsentrasi").reset_index(drop=True)
    n = len(d)
    if n < 3 or d["Konsentrasi"].nunique() < 3:
        st.warning("Perlu minimal 3 konsentrasi standar yang berbeda.")
        return None
    x, y = d["Konsentrasi"].to_numpy(), d["A terkoreksi"].to_numpy()

    idx = list(range(n))
    with st.expander("🔎 Rekomendasi titik dan pilihan data"):
        if n > 15:
            st.info("Rekomendasi kombinasi hanya untuk maksimal 15 titik.")
        else:
            k1, k2 = st.columns(2)
            target = k1.number_input("Target R²", 0.0, 1.0, step=0.0001, format="%.4f",
                                     key=awal(f"w_{kunci}_target", 0.999))
            urut = k2.checkbox("Hanya konsentrasi berurutan", key=awal(f"w_{kunci}_urut", True))
            tabel = cari_kombinasi(x, y, urut)
            if tabel.empty:
                st.info("Belum ada kombinasi dengan kemiringan positif.")
            else:
                saran, lolos = rekomendasi(tabel, target)
                st.write(f"Saran: **{saran['Jumlah data']} titik** ({saran['Konsentrasi dipakai']} "
                         f"{satuan}), R² = {saran['R2']:.6f}"
                         + ("" if lolos else " (target belum tercapai)"))
                cara = st.radio("Data yang dipakai", ["Semua data", "Saran di atas", "Pilih sendiri"],
                                horizontal=True, key=awal(f"w_{kunci}_cara", "Semua data"))
                if cara == "Saran di atas":
                    idx = list(saran["idx"])
                elif cara == "Pilih sendiri":
                    km = awal(f"w_{kunci}_pilih", list(range(n)))
                    st.session_state[km] = [i for i in st.session_state[km] if i < n]
                    idx = st.multiselect("Titik dipakai", list(range(n)), key=km,
                                         format_func=lambda i: f"{x[i]:g} {satuan}")
                st.caption("Membuang titik harus punya alasan analitik (mis. di luar rentang linear), "
                           "bukan hanya agar R² bagus.")

    r = regresi(x[idx], y[idx]) if len(idx) >= 3 else None
    if r is None or r["b"] <= 0:
        st.error("Regresi tidak bisa dibuat: pilih minimal 3 titik yang absorbansinya naik.")
        return None
    r.update(min=float(x[idx].min()), max=float(x[idx].max()),
             persamaan=f"y = {r['b']:.5f}x {'+' if r['a'] >= 0 else '-'} {abs(r['a']):.5f}")
    r["lod"], r["loq"] = 3.3 * r["syx"] / r["b"], 10 * r["syx"] / r["b"]

    m = st.columns(5)
    m[0].metric("Slope (b)", f"{r['b']:.5f}")
    m[1].metric("Intersep (a)", f"{r['a']:.5f}")
    m[2].metric("R²", f"{r['r2']:.5f}")
    m[3].metric(f"LOD ({satuan})", f"{r['lod']:.3g}")
    m[4].metric(f"LOQ ({satuan})", f"{r['loq']:.3g}")
    st.code(r["persamaan"], language=None)
    pakai = np.isin(np.arange(n), idx)
    titik = pd.DataFrame({"x": x, "y": y, "Seri": np.where(pakai, "Dipakai", "Tidak dipakai")})
    xs = np.array([r["min"], r["max"]])
    grafik_regresi(titik, pd.DataFrame({"x": xs, "y": r["a"] + r["b"] * xs, "Seri": "Dipakai"}),
                   f"Konsentrasi ({satuan})", "Absorbansi")
    r["data"] = d.assign(Dipakai=np.where(pakai, "ya", "tidak"))
    return r


def status_sampel(c, a, model):
    ket = np.where((c >= model["min"]) & (c <= model["max"]), "Dalam rentang kurva",
                   "DI LUAR rentang kurva")
    if np.any(ket != "Dalam rentang kurva"):
        st.warning("Ada sampel di luar rentang kurva. Atur pengencerannya lalu ukur ulang.")
    if np.any((a < 0.2) | (a > 0.8)):
        st.info("Ada absorbansi di luar 0,2–0,8 (rentang baca yang disarankan).")
    return ket


# ============================================================ HALAMAN
def hal_dashboard():
    st.subheader("Mau olah data apa hari ini?")
    for awalan in range(0, len(MENU_KARTU), 3):
        for kolom, (nama, ket) in zip(st.columns(3), MENU_KARTU[awalan:awalan + 3]):
            with kolom.container(border=True, height=185):
                st.markdown(f"##### {nama}")
                st.caption(ket)
                st.button("Buka ▶️", key=f"kartu_{nama}", on_click=pindah, args=(nama,),
                          width="stretch")


def hal_kalibrasi():
    st.caption("Untuk analisis kadar apa saja (nitrat, Fe, kafein, pewarna, protein, dll). "
               "Isi satu absorbansi rata-rata per konsentrasi. Angka awal hanyalah contoh.")
    satuan = st.selectbox("Satuan konsentrasi", ["ppm", "mg/L", "µg/mL", "mg/mL", "µM", "mM", "M"],
                          key=awal("w_kal_satuan", "ppm"))
    with st.form("f_kal"):
        k1, k2 = st.columns(2)
        with k1:
            st.markdown("**1. Larutan standar**")
            std = tabel_isian("kal_std", df_teks(Konsentrasi=[2, 4, 6, 8, 10],
                                                 Absorbansi=[0.152, 0.302, 0.450, 0.601, 0.749]))
            blanko = st.text_input("Absorbansi blanko (0 jika alat sudah dinolkan)",
                                   key=awal("w_kal_blanko", "0"))
        with k2:
            st.markdown("**2. Sampel** (isi V pipet dan V akhir 1 jika tidak diencerkan)")
            spl = tabel_isian("kal_spl", df_teks(Nama_sampel=["Sampel 1"], Absorbansi=[0.376],
                                                 V_pipet_mL=[1], V_akhir_mL=[10]))
        if st.form_submit_button("▶️ Hitung", type="primary"):
            st.session_state.update(simpan_kal_std=std, simpan_kal_spl=spl, hasil_kal=(std, spl, blanko))
    if "hasil_kal" not in st.session_state:
        st.info("Isi data lalu tekan **Hitung**.")
        return
    std, spl, blanko = st.session_state["hasil_kal"]
    std, p1 = bersihkan(std, ["Konsentrasi", "Absorbansi"])
    spl, p2 = bersihkan(spl, ["Absorbansi", "V pipet mL", "V akhir mL"], "Nama sampel")
    tampil_pesan(p1 + p2)
    nb = ke_angka([blanko])[0]
    if np.isnan(nb):
        st.error("Absorbansi blanko harus berupa angka.")
        return
    model = kurva_kalibrasi("kal", std, nb, satuan)
    if model is None:
        return
    salah = (spl["V pipet mL"] <= 0) | (spl["V akhir mL"] < spl["V pipet mL"])
    if salah.any():
        st.warning("V pipet harus > 0 dan tidak melebihi V akhir. Baris yang salah dilewati.")
    spl = spl[~salah].copy()
    lembar = {"Standar": model["data"]}
    riwayat = []
    if len(spl):
        a = spl["Absorbansi"] - nb
        spl["FP"] = spl["V akhir mL"] / spl["V pipet mL"]
        spl["C terukur"] = (a - model["a"]) / model["b"]
        spl["C sampel asli"] = spl["C terukur"] * spl["FP"]
        spl["Keterangan"] = status_sampel(spl["C terukur"], a, model)
        st.markdown(f"**Hasil sampel** (konsentrasi dalam {satuan})")
        st.dataframe(spl, hide_index=True)
        lembar["Sampel"] = spl
        riwayat = [(s["Nama sampel"], "Konsentrasi asli", s["C sampel asli"], satuan,
                    f"{s['Keterangan']}; {model['persamaan']}; R2={model['r2']:.5f}")
                   for _, s in spl.iterrows()]
    lembar["Regresi"] = pd.DataFrame({"Parameter": ["Persamaan", "R2", "LOD", "LOQ"],
                                      "Nilai": [model["persamaan"], model["r2"], model["lod"], model["loq"]]})
    tombol_hasil("Kurva kalibrasi", "kal", lembar, riwayat)


# ---------- DPPH / ABTS / FRAP
RUMUS_FRAP = {
    "% reduksi = (A sampel − A kontrol) / A sampel × 100": ("reduksi_sampel", 50.0),
    "% reduksi = (A sampel − A kontrol) / A kontrol × 100": ("reduksi_kontrol", 50.0),
    "Tanpa persen: EC50 = konsentrasi saat absorbansi 0,5 (reducing power)": ("absorbansi", 0.5),
}


def contoh_aktivitas(jenis, i):
    if jenis == "FRAP":
        data = [([20, 40, 60, 80, 100], [0.270, 0.340, 0.450, 0.610, 0.820]),
                ([100, 200, 300, 400, 500], [0.250, 0.310, 0.390, 0.500, 0.660])]
    else:
        data = [([2, 4, 6, 8, 10], [0.650, 0.540, 0.430, 0.310, 0.200]),
                ([20, 40, 60, 80, 100], [0.680, 0.570, 0.455, 0.350, 0.240])]
    c, a = data[min(i, 1)]
    return c, a


def hal_aktivitas(jenis):
    kunci = jenis.lower()
    frap = jenis == "FRAP"
    huruf = "EC50" if frap else "IC50"
    if frap:
        pilihan = st.selectbox("Rumus yang dipakai (samakan dengan prosedur lab Anda)",
                               list(RUMUS_FRAP), key=awal("w_frap_rumus", next(iter(RUMUS_FRAP))))
        rumus, target = RUMUS_FRAP[pilihan]
        nama_y = "Absorbansi" if rumus == "absorbansi" else "% reduksi"
    else:
        rumus, target, nama_y = "inhibisi", 50.0, "% inhibisi"
        st.latex(r"\%\,inhibisi = \frac{A_{kontrol}-A_{sampel}}{A_{kontrol}} \times 100")
    k1, k2, k3 = st.columns(3)
    satuan = k1.selectbox("Satuan konsentrasi", ["ppm", "µg/mL", "mg/L", "mg/mL", "µM"],
                          key=awal(f"w_{kunci}_satuan", "ppm"))
    jumlah = k2.number_input("Jumlah sampel (termasuk pembanding)", 1, 6, key=awal(f"w_{kunci}_n", 2))
    model = k3.radio("Model regresi", ["Linear", "Logaritmik"], horizontal=True,
                     key=awal(f"w_{kunci}_model", "Linear"),
                     help="Linear: y = a + bx. Logaritmik: y = a + b ln x.")
    koreksi = st.checkbox("Sampel berwarna: kurangi absorbansi blanko sampel",
                          key=awal(f"w_{kunci}_koreksi", False))
    st.caption("Isi satu absorbansi rata-rata untuk tiap konsentrasi. Angka awal hanyalah contoh.")

    kolom = ["Konsentrasi", "Absorbansi"] + (["A blanko sampel"] if koreksi else [])
    varian = "k" if koreksi else "t"
    with st.form(f"f_{kunci}"):
        ak = st.text_input("Absorbansi kontrol (pereaksi tanpa sampel), rata-rata",
                           key=awal(f"w_{kunci}_ak", "0.200" if frap else "0.800"))
        aai_c = ""
        if jenis == "DPPH":
            aai_c = st.text_input("Konsentrasi akhir DPPH dalam kuvet, µg/mL (opsional, untuk AAI)",
                                  key=awal("w_dpph_aai", ""))
        isian = []
        for i, tab in enumerate(st.tabs([f"Sampel {i + 1}" for i in range(jumlah)])):
            with tab:
                contoh_nama = ("Asam askorbat (pembanding)" if i == 0 else
                               "Ekstrak sampel" if i == 1 else f"Sampel {i + 1}")
                nama = st.text_input("Nama", key=awal(f"w_{kunci}_nama{i}", contoh_nama))
                c, a = contoh_aktivitas(jenis, i)
                data = df_teks(Konsentrasi=c, Absorbansi=a)
                if koreksi:
                    data["A blanko sampel"] = "0"
                kid = f"{kunci}_{i}_{varian}"
                # bawa isian lama saat opsi koreksi diganti
                lama = st.session_state.get(f"simpan_{kunci}_{i}_{'t' if koreksi else 'k'}")
                if lama is not None and f"simpan_{kid}" not in st.session_state:
                    data = lama.reindex(columns=kolom, fill_value="0")
                isian.append((kid, nama, tabel_isian(kid, data)))
        if st.form_submit_button(f"▶️ Hitung {huruf}", type="primary"):
            for kid, _, df in isian:
                st.session_state[f"simpan_{kid}"] = df
            st.session_state[f"hasil_{kunci}"] = ([(n, d) for _, n, d in isian], ak, aai_c, koreksi)

    if f"hasil_{kunci}" not in st.session_state:
        st.info("Isi data lalu tekan tombol Hitung.")
        return
    sampel, ak, aai_c, pakai_koreksi = st.session_state[f"hasil_{kunci}"]
    ak = ke_angka([ak])[0]
    if np.isnan(ak) or ak <= 0:
        st.error("Absorbansi kontrol harus angka lebih dari 0.")
        return
    aai_c = ke_angka([aai_c])[0]
    ke_ugml = {"ppm": 1, "µg/mL": 1, "mg/L": 1, "mg/mL": 1000}.get(satuan)

    ringkasan, lembar, titik, garis, dipakai_nama = [], {}, [], [], set()
    for nomor, (nama, df) in enumerate(sampel, 1):
        nama = nama.strip() or f"Sampel {nomor}"
        if nama in dipakai_nama:
            nama = f"{nama} ({nomor})"
        dipakai_nama.add(nama)
        kol = ["Konsentrasi", "Absorbansi"] + (["A blanko sampel"] if pakai_koreksi else [])
        d, pesan = bersihkan(df, kol)
        tampil_pesan([f"{nama}: {p}" for p in pesan])
        if d.empty:
            st.warning(f"{nama}: belum ada data.")
            continue
        d = d.sort_values("Konsentrasi").reset_index(drop=True)
        a = d["Absorbansi"] - (d["A blanko sampel"] if pakai_koreksi else 0)
        if rumus == "reduksi_sampel" and (a <= 0).any():
            st.error(f"{nama}: absorbansi harus lebih dari 0 untuk rumus ini.")
            continue
        d[nama_y] = aktivitas(a, ak, rumus)
        lembar[f"{nomor}. {nama}"] = d
        titik.append(pd.DataFrame({"x": d["Konsentrasi"], "y": d[nama_y], "Seri": nama}))
        r = hitung_x50(d["Konsentrasi"], d[nama_y], model, target)
        if r is None or not np.isfinite(r["x50"]) or r["x50"] <= 0:
            st.error(f"{nama}: {huruf} tidak bisa dihitung. Perlu minimal 3 konsentrasi berbeda, "
                     f"respons harus naik, dan hasilnya positif"
                     + (" (model logaritmik perlu konsentrasi > 0)." if model == "Logaritmik" else "."))
            continue
        xs = np.linspace(d["Konsentrasi"].min(), d["Konsentrasi"].max(), 60)
        ys = r["a"] + r["b"] * (np.log(xs) if model == "Logaritmik" else xs)
        garis.append(pd.DataFrame({"x": xs, "y": ys, "Seri": nama}))
        luar = not d["Konsentrasi"].min() <= r["x50"] <= d["Konsentrasi"].max()
        baris = {
            "Sampel": nama,
            f"{huruf} ({satuan})": r["x50"],
            "Persamaan": f"y = {r['b']:.5g}{' ln(x)' if model == 'Logaritmik' else 'x'} "
                         f"{'+' if r['a'] >= 0 else '-'} {abs(r['a']):.5g}",
            "R²": r["r2"],
            "Catatan": "Ekstrapolasi: tambah konsentrasi" if luar else "Dalam rentang data",
        }
        if not frap and ke_ugml:
            ug = r["x50"] * ke_ugml
            baris["Kekuatan antioksidan"] = kategori_ic50(ug)
            if aai_c > 0:
                baris["AAI"] = aai_c / ug
                baris["Kategori AAI"] = kategori_aai(aai_c / ug)
        ringkasan.append(baris)

    if not titik:
        return
    st.markdown("### Hasil")
    hasil = pd.DataFrame(ringkasan)
    if len(hasil):
        kol_x50 = f"{huruf} ({satuan})"
        for kolom_m, (_, b) in zip(st.columns(min(len(hasil), 3)), hasil.iterrows()):
            kolom_m.metric(f"{huruf} {b['Sampel']}", f"{b[kol_x50]:.4g} {satuan}")
        if len(hasil) > 1:
            kp = f"w_{kunci}_pembanding"
            if st.session_state.get(kp) not in list(hasil["Sampel"]):
                st.session_state.pop(kp, None)
            acuan = st.selectbox("Pembanding", list(hasil["Sampel"]), key=kp)
            nilai_acuan = hasil.loc[hasil["Sampel"] == acuan, kol_x50].iloc[0]
            hasil["Rasio"] = hasil[kol_x50] / nilai_acuan
        st.dataframe(hasil, hide_index=True)
        st.caption(f"Semakin kecil {huruf}, semakin kuat aktivitasnya. "
                   "Rasio = nilai sampel ÷ nilai pembanding. Garis putus-putus pada grafik = "
                   f"respons {target:g}.")
        if (hasil["Catatan"] != "Dalam rentang data").any():
            st.warning(f"Ada {huruf} di luar rentang konsentrasi yang diuji, jadi kurang dapat dipercaya.")
        if (hasil["R²"] < 0.95).any():
            st.warning("Ada R² di bawah 0,95. Periksa data atau coba model regresi lain.")
    grafik_regresi(pd.concat(titik), pd.concat(garis) if garis else pd.DataFrame(),
                   f"Konsentrasi ({satuan})", nama_y, acuan=target)
    for nama, d in lembar.items():
        with st.expander(f"Tabel perhitungan: {nama}"):
            st.dataframe(d, hide_index=True)
    if len(hasil):
        lembar = {"Ringkasan": hasil, **lembar}
        tombol_hasil(jenis, kunci, lembar,
                     [(b["Sampel"], huruf, b[f"{huruf} ({satuan})"], satuan,
                       f"{b['Persamaan']}; R2={b['R²']:.4f}; {b['Catatan']}") for _, b in hasil.iterrows()])


# ---------- Kadar dalam ekstrak: TPC, TFC, nilai FRAP
def hal_kadar(kunci, judul, standar_nama, satuan, satuan_hasil, contoh_c, contoh_a):
    st.caption(f"Standar: {standar_nama}. Hasil: {satuan_hasil}. "
               "Isi satu absorbansi rata-rata per baris. Angka awal hanyalah contoh.")
    st.latex(r"kadar = \frac{C \times V \times FP}{massa\ ekstrak\ (mg)}")
    with st.form(f"f_{kunci}"):
        std = tabel_isian(f"{kunci}_std", df_teks(Konsentrasi=contoh_c, Absorbansi=contoh_a))
        st.caption(f"Konsentrasi standar dalam {satuan}")
        blanko = st.text_input("Absorbansi blanko (0 jika alat sudah dinolkan)",
                               key=awal(f"w_{kunci}_blanko", "0"))
        st.markdown("**Sampel** (baris dengan nama sama dianggap ulangan)")
        spl = tabel_isian(f"{kunci}_spl", df_teks(
            Nama_sampel=["Ekstrak 1"], Absorbansi=[contoh_a[2]], Volume_larutan_mL=[10], FP=[1],
            Massa_ekstrak_mg=[10]))
        if st.form_submit_button("▶️ Hitung kadar", type="primary"):
            st.session_state.update({f"simpan_{kunci}_std": std, f"simpan_{kunci}_spl": spl,
                                     f"hasil_{kunci}": (std, spl, blanko)})
    if f"hasil_{kunci}" not in st.session_state:
        st.info("Isi data lalu tekan **Hitung kadar**.")
        return
    std, spl, blanko = st.session_state[f"hasil_{kunci}"]
    std, p1 = bersihkan(std, ["Konsentrasi", "Absorbansi"])
    kol = ["Absorbansi", "Volume larutan mL", "FP", "Massa ekstrak mg"]
    spl, p2 = bersihkan(spl, kol, "Nama sampel")
    tampil_pesan(p1 + p2)
    nb = ke_angka([blanko])[0]
    if np.isnan(nb):
        st.error("Absorbansi blanko harus berupa angka.")
        return
    model = kurva_kalibrasi(kunci, std, nb, satuan)
    if model is None:
        return
    salah = (spl[kol[1:]] <= 0).any(axis=1)
    if salah.any():
        st.warning("Volume, FP, dan massa harus lebih dari 0. Baris yang salah dilewati.")
    spl = spl[~salah].copy()
    if spl.empty:
        st.info("Belum ada data sampel yang lengkap.")
        return
    a = spl["Absorbansi"] - nb
    spl["C terukur"] = (a - model["a"]) / model["b"]
    spl["Kadar"] = spl["C terukur"] * spl["Volume larutan mL"] * spl["FP"] / spl["Massa ekstrak mg"]
    spl["Keterangan"] = status_sampel(spl["C terukur"], a, model)
    st.markdown(f"**Hasil** ({satuan_hasil})")
    st.dataframe(spl, hide_index=True)
    rata = spl.groupby("Nama sampel", sort=False)["Kadar"].agg(["mean", "std", "count"]).reset_index()
    rata.columns = ["Nama sampel", f"Rata-rata ({satuan_hasil})", "SD", "n"]
    for kolom_m, (_, b) in zip(st.columns(min(len(rata), 3)), rata.iterrows()):
        kolom_m.metric(b["Nama sampel"], f"{b.iloc[1]:.4g}")
    if (rata["n"] > 1).any():
        st.dataframe(rata, hide_index=True)
    tombol_hasil(judul, kunci, {"Ringkasan": rata, "Sampel": spl, "Standar": model["data"]},
                 [(b["Nama sampel"], judul, b.iloc[1], satuan_hasil,
                   f"n={b['n']}; {model['persamaan']}; R2={model['r2']:.5f}") for _, b in rata.iterrows()])


def hal_frap():
    t1, t2 = st.tabs(["EC50 & % reduksi", "Nilai FRAP (kurva FeSO₄)"])
    with t1:
        hal_aktivitas("FRAP")
    with t2:
        hal_kadar("frapfe", "Nilai FRAP", "FeSO₄ (Fe²⁺)", "µM", "µmol Fe(II)/g",
                  [100, 200, 400, 600, 800], [0.121, 0.236, 0.470, 0.702, 0.935])


# ---------- Alat bantu
def angka(wadah, label, kunci, nilai, **kw):
    return wadah.number_input(label, key=awal(kunci, float(nilai)), **kw)


def hal_larutan():
    t1, t2, t3 = st.tabs(["Deret standar (C1V1 = C2V2)", "Membuat larutan stok", "Pengenceran bertingkat"])
    with t1:
        k1, k2 = st.columns(2)
        c1 = angka(k1, "Konsentrasi stok C1", "w_e_c1", 100, min_value=0.0)
        v2 = angka(k2, "Volume tiap standar V2 (mL)", "w_e_v2", 10, min_value=0.0)
        teks = st.text_input("Konsentrasi yang diinginkan, pisahkan dengan titik koma (;)",
                             key=awal("w_e_teks", "2; 4; 6; 8; 10"))
        pemisah = ";" if ";" in teks else r",\s+|\s+"
        nilai = ke_angka([t for t in re.split(pemisah, teks) if t.strip()])
        if nilai.isna().any() or nilai.empty:
            st.error("Isi hanya angka, dipisahkan titik koma. Contoh: 0,5; 1; 2")
        elif c1 <= 0 or v2 <= 0 or ((nilai <= 0) | (nilai > c1)).any():
            st.warning("C1 dan V2 harus > 0; tiap C2 harus > 0 dan tidak melebihi C1.")
        else:
            st.dataframe(pd.DataFrame({"C2": nilai, "V1 stok dipipet (mL)": (nilai * v2 / c1).round(4),
                                       "Encerkan hingga (mL)": v2}), hide_index=True)
    with t2:
        jenis = st.radio("Satuan target", ["ppm (mg/L)", "Molar (mol/L)"], horizontal=True,
                         key=awal("w_s_jenis", "ppm (mg/L)"))
        k1, k2, k3 = st.columns(3)
        v = angka(k2, "Volume labu (mL)", "w_s_v", 100, min_value=0.0)
        murni = angka(k3, "Kemurnian bahan (%)", "w_s_murni", 100, min_value=0.01, max_value=100.0)
        if jenis.startswith("ppm"):
            c = angka(k1, "Konsentrasi (ppm)", "w_s_ppm", 1000, min_value=0.0)
            massa = c * v / 1000 / (murni / 100)
            st.metric("Timbang", f"{massa:.4f} mg")
            faktor = angka(st, "Faktor garam: Mr garam ÷ (jumlah atom × Ar unsur). Isi 1 jika "
                               "menimbang senyawa targetnya langsung", "w_s_faktor", 1, min_value=0.0001)
            if faktor != 1:
                st.metric("Timbang garamnya", f"{massa * faktor:.4f} mg")
        else:
            c = angka(k1, "Konsentrasi (M)", "w_s_m", 0.1, min_value=0.0, format="%.5f")
            mr = angka(st, "Mr (g/mol)", "w_s_mr", 176.12, min_value=0.0)
            st.metric("Timbang", f"{c * v / 1000 * mr / (murni / 100):.5f} g")
    with t3:
        k1, k2, k3, k4 = st.columns(4)
        c0 = angka(k1, "Konsentrasi awal", "w_b_c0", 1000, min_value=0.0)
        amb = angka(k2, "Volume diambil (mL)", "w_b_amb", 5, min_value=0.0)
        tot = angka(k3, "Volume akhir (mL)", "w_b_tot", 10, min_value=0.0)
        n = int(k4.number_input("Jumlah tabung", 1, 20, key=awal("w_b_n", 5)))
        if not 0 < amb < tot:
            st.warning("Volume diambil harus > 0 dan lebih kecil dari volume akhir.")
        else:
            st.dataframe(pd.DataFrame({"Tabung": range(1, n + 1),
                                       "Konsentrasi": [c0 * (amb / tot) ** i for i in range(1, n + 1)],
                                       "Pelarut ditambah (mL)": tot - amb}), hide_index=True)


def hal_beer():
    st.latex(r"A = \varepsilon \cdot b \cdot c \qquad A = 2 - \log_{10}(\%T)")
    cari = st.radio("Yang ingin dihitung", ["Konsentrasi (c)", "Absorbansi (A)",
                    "Absorptivitas molar (ε)"], horizontal=True, key=awal("w_lb_cari", "Konsentrasi (c)"))
    k1, k2, k3 = st.columns(3)
    b = angka(k1, "Tebal kuvet b (cm)", "w_lb_b", 1, min_value=0.0)
    if cari != "Absorbansi (A)":
        a = angka(k2, "Absorbansi A", "w_lb_a", 0.5, min_value=0.0, format="%.4f")
    if cari != "Absorptivitas molar (ε)":
        e = angka(k3, "ε (L mol⁻¹ cm⁻¹)", "w_lb_e", 15000, min_value=0.0)
    if cari != "Konsentrasi (c)":
        c = angka(st, "Konsentrasi c (mol/L)", "w_lb_c", 0.00005, min_value=0.0, format="%.8f")
    if cari.startswith("Konsentrasi"):
        if e * b > 0:
            st.metric("c (mol/L)", f"{a / (e * b):.4e}")
        else:
            st.warning("ε dan b harus lebih dari 0.")
    elif cari.startswith("Absorbansi"):
        st.metric("A", f"{e * b * c:.4f}")
        st.metric("%T", f"{10 ** (2 - e * b * c):.2f}")
    else:
        if b * c > 0:
            st.metric("ε (L mol⁻¹ cm⁻¹)", f"{a / (b * c):.4g}")
        else:
            st.warning("b dan c harus lebih dari 0.")
    st.markdown("**Konversi %T ↔ A**")
    k1, k2 = st.columns(2)
    t = angka(k1, "%T", "w_lb_t", 50, min_value=0.001)
    ab = angka(k2, "A", "w_lb_ab", 0.301, format="%.4f")
    k1.metric("A dari %T", f"{2 - np.log10(t):.4f}")
    k2.metric("%T dari A", f"{10 ** (2 - ab):.2f}")


def hal_spektrum():
    st.caption("Tempel data scan (panjang gelombang dan absorbansi, satu pasang per baris) "
               "atau unggah berkas CSV/TXT dari alat.")
    berkas = st.file_uploader("Berkas CSV / TXT", type=["csv", "txt"])
    contoh = "\n".join(f"{w}; {0.82 * np.exp(-((w - 517) / 45) ** 2) + 0.35 * np.exp(-((w - 330) / 25) ** 2):.4f}"
                       for w in range(280, 701, 10))
    teks = st.text_area("Atau tempel di sini (contoh: 517; 0,820)", height=180,
                        key=awal("w_sp_teks", contoh))
    if berkas is not None:
        teks = berkas.getvalue().decode("utf-8-sig", errors="replace")
    d = baca_dua_kolom(teks)
    if len(d) < 3:
        st.warning("Data belum terbaca. Perlu minimal 3 pasang angka.")
        return
    tonjol = angka(st, "Tonjolan minimal agar dianggap puncak (A)", "w_sp_tonjol", 0.02,
                   min_value=0.0, format="%.3f")
    puncak = d.iloc[cari_puncak(d["y"], tonjol)]
    tertinggi = d.loc[d["y"].idxmax()]
    k1, k2 = st.columns(2)
    k1.metric("λ maks (absorbansi tertinggi)", f"{tertinggi['x']:g} nm")
    k2.metric("Absorbansi", f"{tertinggi['y']:.4f}")
    if tertinggi["x"] in (d["x"].iloc[0], d["x"].iloc[-1]):
        st.info("Nilai tertinggi ada di ujung rentang scan. Lihat tabel puncak atau perlebar rentangnya.")
    x = alt.X("x:Q", title="Panjang gelombang (nm)", scale=alt.Scale(zero=False))
    y = alt.Y("y:Q", title="Absorbansi")
    grafik = alt.Chart(d).mark_line(color=UNGU).encode(x=x, y=y, tooltip=["x", "y"])
    if len(puncak):
        grafik += alt.Chart(puncak).mark_point(color=PINK, size=140, filled=True).encode(
            x=x, y=y, tooltip=["x", "y"])
    st.altair_chart(grafik, width="stretch")
    if len(puncak):
        st.dataframe(puncak.rename(columns={"x": "λ puncak (nm)", "y": "Absorbansi"}), hide_index=True)


def hal_kinetika():
    st.caption("Absorbansi terhadap waktu untuk zat yang berkurang. Orde ditentukan dari R² terbaik.")
    with st.form("f_kin"):
        isi = tabel_isian("kin", df_teks(Waktu=[0, 5, 10, 15, 20, 25],
                                         Absorbansi=[0.900, 0.700, 0.545, 0.425, 0.331, 0.258]))
        satuan = st.text_input("Satuan waktu", key=awal("w_kin_satuan", "menit"))
        if st.form_submit_button("▶️ Hitung", type="primary"):
            st.session_state.update(simpan_kin=isi, hasil_kin=isi)
    if "hasil_kin" not in st.session_state:
        return
    d, pesan = bersihkan(st.session_state["hasil_kin"], ["Waktu", "Absorbansi"])
    tampil_pesan(pesan)
    d = d.sort_values("Waktu").reset_index(drop=True)
    if len(d) < 3 or (d["Absorbansi"] <= 0).any():
        st.warning("Perlu minimal 3 data dengan absorbansi lebih dari 0.")
        return
    t, a = d["Waktu"].to_numpy(), d["Absorbansi"].to_numpy()
    baris = []
    for orde, y, tanda in [(0, a, -1), (1, np.log(a), -1), (2, 1 / a, 1)]:
        r = regresi(t, y)
        if r:
            k = tanda * r["b"]
            a0 = r["a"] if orde == 0 else np.exp(r["a"]) if orde == 1 else 1 / r["a"]
            paruh = (a0 / (2 * k) if orde == 0 else np.log(2) / k if orde == 1 else 1 / (k * a0))
            baris.append({"Orde": orde, "k": k, "R²": r["r2"],
                          f"t½ ({satuan})": paruh if k > 0 else np.nan, "y": y, "r": r})
    if not baris:
        st.warning("Data tidak berubah terhadap waktu.")
        return
    terbaik = max(baris, key=lambda b: b["R²"])
    st.success(f"Paling sesuai: orde {terbaik['Orde']}, k = {terbaik['k']:.5g}, R² = {terbaik['R²']:.5f}")
    st.dataframe(pd.DataFrame(baris).drop(columns=["y", "r"]), hide_index=True)
    st.caption("k orde 0 dan 2 masih dalam satuan absorbansi (belum dibagi/dikali ε·b).")
    r = terbaik["r"]
    grafik_regresi(pd.DataFrame({"x": t, "y": terbaik["y"], "Seri": "Data"}),
                   pd.DataFrame({"x": t, "y": r["a"] + r["b"] * t, "Seri": "Data"}),
                   f"Waktu ({satuan})", ["A", "ln A", "1/A"][terbaik["Orde"]])


def hal_campuran():
    st.caption("Metode persamaan simultan: dua zat (X dan Y) diukur pada dua panjang gelombang.")
    st.latex(r"A_{\lambda 1} = (\varepsilon_{X1} c_X + \varepsilon_{Y1} c_Y)\,b \quad "
             r"A_{\lambda 2} = (\varepsilon_{X2} c_X + \varepsilon_{Y2} c_Y)\,b")
    k1, k2 = st.columns(2)
    ex1 = angka(k1, "ε X pada λ1", "w_c_ex1", 12000)
    ey1 = angka(k2, "ε Y pada λ1", "w_c_ey1", 3000)
    ex2 = angka(k1, "ε X pada λ2", "w_c_ex2", 2500)
    ey2 = angka(k2, "ε Y pada λ2", "w_c_ey2", 9000)
    a1 = angka(k1, "A campuran pada λ1", "w_c_a1", 0.660, format="%.4f")
    a2 = angka(k2, "A campuran pada λ2", "w_c_a2", 0.505, format="%.4f")
    b = angka(st, "Tebal kuvet (cm)", "w_c_b", 1, min_value=0.01)
    m = np.array([[ex1, ey1], [ex2, ey2]]) * b
    if abs(np.linalg.det(m)) < 1e-9 * max(1.0, np.abs(m).max() ** 2):
        st.error("Persamaan tidak bisa dipecahkan: spektrum kedua zat terlalu mirip pada λ ini.")
        return
    cx, cy = np.linalg.solve(m, [a1, a2])
    k1.metric("c X (mol/L)", f"{cx:.4e}")
    k2.metric("c Y (mol/L)", f"{cy:.4e}")
    if cx < 0 or cy < 0:
        st.warning("Ada konsentrasi negatif. Periksa nilai ε dan absorbansi.")


def daftar_angka(teks):
    pemisah = r"[;\n]" if (";" in teks or "\n" in teks) else r",\s+|\s+"
    nilai = ke_angka([t for t in re.split(pemisah, teks) if t.strip()])
    return None if nilai.empty or nilai.isna().any() else nilai


def hal_validasi():
    t1, t2, t3 = st.tabs(["Presisi (%RSD)", "Akurasi (% recovery)", "LOD & LOQ dari blanko"])
    with t1:
        st.caption("Isi hasil pengukuran berulang (absorbansi atau kadar), minimal 2.")
        v = daftar_angka(st.text_input("Data ulangan, pisahkan dengan titik koma",
                         key=awal("w_v_ul", "0,451; 0,449; 0,452; 0,450; 0,448; 0,450")))
        batas = angka(st, "Batas %RSD yang diterima", "w_v_batas", 2, min_value=0.0)
        if v is None or len(v) < 2 or v.mean() == 0:
            st.error("Isi minimal 2 angka yang rata-ratanya bukan nol.")
        else:
            rsd = v.std() / abs(v.mean()) * 100
            k = st.columns(3)
            k[0].metric("Rata-rata", f"{v.mean():.5g}")
            k[1].metric("SD", f"{v.std():.4g}")
            k[2].metric("%RSD", f"{rsd:.3f}")
            (st.success if rsd <= batas else st.warning)(
                "Presisi memenuhi batas." if rsd <= batas else "Presisi belum memenuhi batas.")
    with t2:
        st.latex(r"\%R = \frac{C_{spike} - C_{sampel}}{C_{ditambahkan}} \times 100")
        k = st.columns(3)
        cs = angka(k[0], "C sampel", "w_v_cs", 5)
        cf = angka(k[1], "C sampel + spike (terukur)", "w_v_cf", 9.95)
        ct = angka(k[2], "C ditambahkan", "w_v_ct", 5, min_value=0.0)
        k = st.columns(2)
        lo = angka(k[0], "Batas bawah (%)", "w_v_lo", 98)
        hi = angka(k[1], "Batas atas (%)", "w_v_hi", 102)
        if ct > 0:
            rec = (cf - cs) / ct * 100
            st.metric("% recovery", f"{rec:.2f}")
            (st.success if lo <= rec <= hi else st.warning)(
                "Akurasi diterima." if lo <= rec <= hi else "Di luar batas penerimaan.")
        else:
            st.warning("C ditambahkan harus lebih dari 0.")
        st.caption("Batas penerimaan bergantung pada kadar analit dan SOP; sesuaikan angkanya.")
    with t3:
        v = daftar_angka(st.text_input("Absorbansi blanko berulang, pisahkan dengan titik koma",
                         key=awal("w_v_bl", "0,002; 0,003; 0,002; 0,001; 0,003; 0,002; 0,002")))
        slope = angka(st, "Slope kurva kalibrasi", "w_v_slope", 0.0747, min_value=0.0, format="%.5f")
        if v is None or len(v) < 2 or slope <= 0:
            st.error("Isi minimal 2 angka blanko dan slope lebih dari 0.")
        else:
            k = st.columns(2)
            k[0].metric("LOD = 3,3·SD/b", f"{3.3 * v.std() / slope:.4g}")
            k[1].metric("LOQ = 10·SD/b", f"{10 * v.std() / slope:.4g}")


def hal_kinerja():
    t1, t2, t3 = st.tabs(["Ketepatan panjang gelombang", "Ketepatan fotometrik", "Stray light"])
    st.caption("Nilai acuan dan toleransi awal hanya contoh: ganti sesuai sertifikat filter dan SOP/farmakope.")
    with t1:
        with st.form("f_wl"):
            isi = tabel_isian("wl", df_teks(Acuan_nm=[241.5, 287.5, 361.0, 536.4],
                                            Terukur_nm=[241.8, 287.4, 361.2, 537.0]))
            k = st.columns(2)
            tu = angka(k[0], "Toleransi UV, ≤ 400 nm (± nm)", "w_wl_uv", 1, min_value=0.0)
            tv = angka(k[1], "Toleransi Vis, > 400 nm (± nm)", "w_wl_vis", 3, min_value=0.0)
            if st.form_submit_button("▶️ Evaluasi", type="primary"):
                st.session_state.update(simpan_wl=isi, hasil_wl=isi)
        if "hasil_wl" in st.session_state:
            d, pesan = bersihkan(st.session_state["hasil_wl"], ["Acuan nm", "Terukur nm"])
            tampil_pesan(pesan)
            tol = np.where(d["Acuan nm"] <= 400, tu, tv)
            evaluasi(d, d["Terukur nm"] - d["Acuan nm"], tol, "wl", "Ketepatan λ", "Acuan nm", "nm")
    with t2:
        with st.form("f_ft"):
            isi = tabel_isian("ft", df_teks(A_acuan=[0.250, 0.500, 1.000],
                                            A_terukur=[0.253, 0.496, 1.006]))
            tol_a = angka(st, "Toleransi (± A)", "w_ft_tol", 0.010, min_value=0.0, format="%.3f")
            if st.form_submit_button("▶️ Evaluasi", type="primary"):
                st.session_state.update(simpan_ft=isi, hasil_ft=isi)
        if "hasil_ft" in st.session_state:
            d, pesan = bersihkan(st.session_state["hasil_ft"], ["A acuan", "A terukur"])
            tampil_pesan(pesan)
            evaluasi(d, d["A terukur"] - d["A acuan"], np.full(len(d), tol_a), "ft",
                     "Ketepatan fotometrik", "A acuan", "A")
    with t3:
        st.caption("Contoh: larutan KCl 12 g/L diukur pada 198 nm.")
        k = st.columns(2)
        a = angka(k[0], "Absorbansi terukur", "w_sl_a", 2.3, format="%.3f")
        mn = angka(k[1], "Absorbansi minimal", "w_sl_min", 2.0, format="%.3f")
        (st.success if a >= mn else st.error)(
            f"{'LULUS' if a >= mn else 'TIDAK LULUS'}: perkiraan stray light {10 ** (-a) * 100:.3f} %T")


def evaluasi(d, selisih, tol, kunci, judul, kol_acuan, satuan):
    if d.empty:
        st.warning("Belum ada data.")
        return
    d = d.assign(Selisih=selisih.round(4), Toleransi=tol,
                 Hasil=np.where(selisih.abs() <= tol + 1e-9, "Lulus", "Tidak lulus"))
    st.dataframe(d, hide_index=True)
    gagal = int((d["Hasil"] != "Lulus").sum())
    (st.error if gagal else st.success)(f"{gagal} titik tidak lulus." if gagal else "Semua titik lulus.")
    tombol_hasil("Uji kinerja", kunci, {judul: d},
                 [(f"{judul} {b[kol_acuan]:g}", "Selisih", b["Selisih"], satuan, b["Hasil"])
                  for _, b in d.iterrows()])


def hal_riwayat():
    st.caption("Unduh CSV sebagai arsip: data di server online bisa hilang saat aplikasi dimulai ulang.")
    con = buka_db()
    df = pd.read_sql("SELECT * FROM riwayat_v2 ORDER BY waktu DESC", con)
    ada_lama = con.execute("SELECT 1 FROM sqlite_master WHERE name='riwayat'").fetchone()
    lama = pd.read_sql("SELECT * FROM riwayat ORDER BY waktu DESC", con) if ada_lama else pd.DataFrame()
    if df.empty:
        st.info("Belum ada riwayat.")
    else:
        modul = st.multiselect("Saring menurut modul", sorted(df["modul"].unique()))
        tampil = df[df["modul"].isin(modul)] if modul else df
        st.dataframe(tampil, hide_index=True)
        st.download_button("Unduh CSV", tampil.to_csv(index=False).encode("utf-8-sig"),
                           "riwayat_labmate.csv", "text/csv")
        yakin = st.checkbox("Saya yakin ingin menghapus semua riwayat")
        if st.button("Hapus riwayat", disabled=not yakin):
            with con:
                con.execute("DELETE FROM riwayat_v2")
            con.close()
            st.rerun()
    if len(lama):
        with st.expander("Riwayat dari versi lama"):
            st.dataframe(lama, hide_index=True)
    con.close()


# ============================================================ APLIKASI
HALAMAN = {
    "📈 Kurva Kalibrasi & Kadar": ("Konsentrasi sampel, FP, R², LOD/LOQ", hal_kalibrasi),
    "🟣 DPPH (IC50)": ("% inhibisi, IC50, AAI, kategori", lambda: hal_aktivitas("DPPH")),
    "🔵 ABTS (IC50)": ("% inhibisi dan IC50 radikal ABTS", lambda: hal_aktivitas("ABTS")),
    "🟡 FRAP (EC50)": ("% reduksi, EC50, nilai FRAP", hal_frap),
    "🌿 Total Fenol (TPC)": ("Folin–Ciocalteu, mg GAE/g", lambda: hal_kadar(
        "tpc", "Total fenol", "asam galat", "µg/mL", "mg GAE/g",
        [20, 40, 60, 80, 100], [0.145, 0.262, 0.381, 0.498, 0.615])),
    "🌼 Total Flavonoid (TFC)": ("Metode AlCl₃, mg QE/g", lambda: hal_kadar(
        "tfc", "Total flavonoid", "kuersetin", "µg/mL", "mg QE/g",
        [20, 40, 60, 80, 100], [0.132, 0.255, 0.389, 0.512, 0.634])),
    "💧 Larutan & Pengenceran": ("C1V1, larutan stok, pengenceran bertingkat", hal_larutan),
    "🔦 Lambert-Beer": ("A = εbc dan konversi %T", hal_beer),
    "🌈 Spektrum & λmaks": ("Grafik scan dan pencari puncak", hal_spektrum),
    "⏱️ Kinetika Reaksi": ("Orde reaksi, k, waktu paruh", hal_kinetika),
    "🧬 Campuran 2 Komponen": ("Persamaan simultan", hal_campuran),
    "✅ Validasi Metode": ("Presisi, akurasi, LOD/LOQ", hal_validasi),
    "🛠️ Uji Kinerja Alat": ("Panjang gelombang, fotometrik, stray light", hal_kinerja),
    "📚 Riwayat": ("Hasil tersimpan dan unduh CSV", hal_riwayat),
}
MENU_KARTU = [(n, k) for n, (k, _) in HALAMAN.items()]
DASHBOARD = "🏠 Dashboard"

GAYA = """
<style>
.kepala { background: #EADFFF; border-radius: 28px; padding: 18px 24px; margin-bottom: 14px; text-align: center; }
.kepala .judul { color: #4A3B69; font-size: 2rem; font-weight: 800; line-height: 1.2; }
.kepala .sub { color: #4A3B69; margin-top: 4px; }
.stButton button, .stDownloadButton button, .stFormSubmitButton button { border-radius: 999px; font-weight: 700; }
[data-testid="stMetric"] { background: #FFE8F1; border-radius: 22px; padding: 12px 16px; }
[data-testid="stMetric"] * { color: #4A3B69; }
</style>
<div class="kepala">
<div class="judul">🧪 LabMate UV-Vis</div>
<div class="sub">Satu aplikasi untuk olah data spektrofotometri UV-Vis 🌸🔬✨</div>
</div>
"""


def pindah(nama):
    st.session_state["halaman"] = nama


def utama():
    st.set_page_config(page_title="LabMate UV-Vis", page_icon="🧪", layout="wide")
    for k in list(st.session_state):  # pertahankan isian saat pindah menu
        if str(k).startswith("w_"):
            st.session_state[k] = st.session_state[k]
    st.markdown(GAYA, unsafe_allow_html=True)
    pilihan = st.sidebar.radio("Menu", [DASHBOARD] + list(HALAMAN), key="halaman")
    st.sidebar.text_input("Nama analis", key=awal("w_analis", ""))
    if pilihan == DASHBOARD:
        hal_dashboard()
        return
    st.button("⬅️ Kembali ke dashboard", on_click=pindah, args=(DASHBOARD,))
    st.header(pilihan)
    HALAMAN[pilihan][1]()


utama()
