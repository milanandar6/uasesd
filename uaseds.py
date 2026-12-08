
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from scipy.stats import kruskal

# ==========================================
# 1. KONFIGURASI DASHBOARD
# ==========================================

st.set_page_config(
    page_title="BAZNAS UMKM Analytics",
    page_icon="📊",
    layout="wide"
)

st.title("📊 BAZNAS UMKM ANALYTICS")
st.subheader(
    "Dashboard Analisis Penyaluran Bantuan UMKM Tahun 2025"
)

st.markdown("""
Dashboard ini digunakan untuk memantau distribusi bantuan,
menganalisis karakteristik UMKM, dan mengelompokkan penerima
berdasarkan nominal bantuan yang diterima.
""")

st.divider()

# ==========================================
# 2. UPLOAD DATASET
# ==========================================

st.sidebar.header("Pengaturan Data")

uploaded_file = st.sidebar.file_uploader(
    "Upload Dataset UMKM BAZNAS 2025",
    type=["xlsx"]
)

if uploaded_file is None:
    st.info(
        "Silakan upload Dataset UMKM BAZNAS 2025 "
        "melalui menu di sebelah kiri."
    )
    st.stop()

# Membaca Excel
try:
    df = pd.read_excel(
        uploaded_file,
        sheet_name="Data_Anonim"
    )
except Exception as e:
    st.error(f"Gagal membaca file: {e}")
    st.stop()

# ==========================================
# 3. DATA CLEANING
# ==========================================

required_columns = [
    "ID_UMKM",
    "Jenis_Usaha",
    "Bantuan_Rp",
    "Periode"
]

if not all(col in df.columns for col in required_columns):
    st.error(
        "Kolom dataset tidak sesuai. "
        f"Kolom yang dibutuhkan: {required_columns}"
    )
    st.stop()

data = df.copy()

data["Bantuan_Rp"] = pd.to_numeric(
    data["Bantuan_Rp"],
    errors="coerce"
)

data["Jenis_Usaha"] = (
    data["Jenis_Usaha"]
    .astype("string")
    .str.strip()
    .replace(
        ["", "Tidak diisi", "tidak diisi"],
        pd.NA
    )
)

data["Periode"] = (
    data["Periode"]
    .astype("string")
    .str.strip()
)

data = data.dropna(
    subset=["ID_UMKM", "Bantuan_Rp", "Periode"]
)

data = data[data["Bantuan_Rp"] > 0].copy()

if len(data) < 3:
    st.error("Data tidak cukup untuk analisis.")
    st.stop()

# ==========================================
# 4. FILTER DATA
# ==========================================

bulan = [
    "Januari", "Februari", "Maret",
    "April", "Mei", "Juni",
    "Juli", "Agustus", "September",
    "Oktober", "November", "Desember"
]

periode_tersedia = [
    p for p in bulan if p in data["Periode"].unique()
]

periode_lain = [
    p for p in data["Periode"].unique()
    if p not in bulan
]

semua_periode = periode_tersedia + periode_lain

pilihan_periode = st.sidebar.multiselect(
    "Pilih Periode",
    options=semua_periode,
    default=semua_periode
)

if not pilihan_periode:
    st.warning("Pilih minimal satu periode.")
    st.stop()

filtered = data[
    data["Periode"].isin(pilihan_periode)
].copy()

if filtered.empty:
    st.warning("Tidak ada data pada periode yang dipilih.")
    st.stop()

# ==========================================
# 5. KPI UTAMA
# ==========================================

total_umkm = filtered["ID_UMKM"].nunique()
total_bantuan = filtered["Bantuan_Rp"].sum()
rata_bantuan = filtered["Bantuan_Rp"].mean()
jumlah_jenis = filtered["Jenis_Usaha"].nunique()

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Total UMKM",
    f"{total_umkm:,}"
)

col2.metric(
    "Total Bantuan",
    f"Rp{total_bantuan:,.0f}"
)

col3.metric(
    "Rata-rata Bantuan",
    f"Rp{rata_bantuan:,.0f}"
)

col4.metric(
    "Jenis Usaha",
    f"{jumlah_jenis:,}"
)

st.divider()

# ==========================================
# 6. ANALISIS PENYALURAN PER PERIODE
# ==========================================

st.header("1. Analisis Penyaluran Bantuan")

analisis_periode = (
    filtered.groupby("Periode")
    .agg(
        Jumlah_UMKM=("ID_UMKM", "nunique"),
        Total_Bantuan=("Bantuan_Rp", "sum"),
        Rata_Rata_Bantuan=("Bantuan_Rp", "mean")
    )
    .reindex(semua_periode)
    .dropna(how="all")
    .reset_index()
)

tab1, tab2 = st.tabs([
    "Jumlah Penerima",
    "Total Bantuan"
])

with tab1:
    fig1 = px.bar(
        analisis_periode,
        x="Periode",
        y="Jumlah_UMKM",
        text_auto=True,
        title="Jumlah Penerima Bantuan per Periode"
    )

    fig1.update_layout(
        xaxis_title="Periode",
        yaxis_title="Jumlah UMKM"
    )

    st.plotly_chart(fig1, use_container_width=True)

with tab2:
    fig2 = px.bar(
        analisis_periode,
        x="Periode",
        y="Total_Bantuan",
        text_auto=".3s",
        title="Total Bantuan per Periode"
    )

    fig2.update_layout(
        xaxis_title="Periode",
        yaxis_title="Total Bantuan (Rupiah)"
    )

    st.plotly_chart(fig2, use_container_width=True)

st.subheader("Tabel Penyaluran Bantuan")
st.dataframe(
    analisis_periode,
    use_container_width=True
)

# ==========================================
# 7. ANALISIS JENIS USAHA
# ==========================================

st.divider()
st.header("2. Analisis Jenis Usaha UMKM")

jenis_usaha = (
    filtered.dropna(subset=["Jenis_Usaha"])
    ["Jenis_Usaha"]
    .value_counts()
    .head(15)
    .reset_index()
)

jenis_usaha.columns = [
    "Jenis_Usaha",
    "Jumlah"
]

fig3 = px.bar(
    jenis_usaha.sort_values("Jumlah"),
    x="Jumlah",
    y="Jenis_Usaha",
    orientation="h",
    title="15 Jenis Usaha dengan Jumlah Terbanyak"
)

st.plotly_chart(
    fig3,
    use_container_width=True
)

# ==========================================
# 8. DISTRIBUSI NOMINAL BANTUAN
# ==========================================

st.divider()
st.header("3. Distribusi Nominal Bantuan")

fig4 = px.histogram(
    filtered,
    x="Bantuan_Rp",
    nbins=20,
    marginal="box",
    title="Distribusi Nominal Bantuan UMKM"
)

st.plotly_chart(
    fig4,
    use_container_width=True
)

# ==========================================
# 9. UJI KRUSKAL-WALLIS
# ==========================================

st.divider()
st.header("4. Pengujian Kruskal-Wallis")

kelompok = []

for p, grup in filtered.groupby("Periode"):

    nilai = grup["Bantuan_Rp"].dropna().values

    if len(nilai) >= 2:
        kelompok.append((p, nilai))

if len(kelompok) >= 2:

    hasil_uji = kruskal(
        *[nilai for p, nilai in kelompok]
    )

    col1, col2 = st.columns(2)

    col1.metric(
        "H-Statistic",
        f"{hasil_uji.statistic:.4f}"
    )

    col2.metric(
        "P-Value",
        f"{hasil_uji.pvalue:.6f}"
    )

    if hasil_uji.pvalue < 0.05:
        st.success(
            "H0 ditolak: terdapat perbedaan distribusi "
            "nominal bantuan yang signifikan antarperiode."
        )
    else:
        st.info(
            "H0 tidak dapat ditolak: belum terdapat bukti "
            "perbedaan distribusi nominal bantuan antarperiode."
        )

else:
    st.warning(
        "Data belum mencukupi untuk pengujian Kruskal-Wallis."
    )

# ==========================================
# 10. K-MEANS CLUSTERING
# ==========================================

st.divider()
st.header("5. Segmentasi UMKM Menggunakan K-Means")

X = filtered[["Bantuan_Rp"]].copy()

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

jumlah_cluster = st.sidebar.slider(
    "Jumlah Cluster K-Means",
    min_value=2,
    max_value=min(5, len(X) - 1),
    value=3
)

kmeans = KMeans(
    n_clusters=jumlah_cluster,
    random_state=42,
    n_init=10
)

filtered["Cluster"] = kmeans.fit_predict(X_scaled)

score = silhouette_score(
    X_scaled,
    filtered["Cluster"]
)

st.metric(
    "Silhouette Score",
    f"{score:.4f}"
)

# Profil cluster
profil = filtered.groupby("Cluster").agg(
    Jumlah_UMKM=("ID_UMKM", "nunique"),
    Rata_Rata_Bantuan=("Bantuan_Rp", "mean"),
    Median_Bantuan=("Bantuan_Rp", "median"),
    Minimum=("Bantuan_Rp", "min"),
    Maksimum=("Bantuan_Rp", "max")
).reset_index()

st.subheader("Profil Cluster")
st.dataframe(
    profil,
    use_container_width=True
)

# Grafik cluster
fig5 = px.box(
    filtered,
    x="Cluster",
    y="Bantuan_Rp",
    color="Cluster",
    title="Perbandingan Nominal Bantuan Setiap Cluster"
)

st.plotly_chart(
    fig5,
    use_container_width=True
)

# ==========================================
# 11. DATA UMKM
# ==========================================

st.divider()
st.header("6. Data UMKM")

st.dataframe(
    filtered,
    use_container_width=True
)

# ==========================================
# 12. DOWNLOAD HASIL
# ==========================================

st.divider()
st.header("7. Download Hasil Analisis")

hasil_excel = filtered.to_excel(
    "temp_hasil.xlsx",
    index=False
)

from io import BytesIO

output = BytesIO()

with pd.ExcelWriter(
    output,
    engine="openpyxl"
) as writer:

    filtered.to_excel(
        writer,
        sheet_name="Data_Cluster",
        index=False
    )

    analisis_periode.to_excel(
        writer,
        sheet_name="Analisis_Periode",
        index=False
    )

    profil.to_excel(
        writer,
        sheet_name="Profil_Cluster",
        index=False
    )

st.download_button(
    label="Download Hasil Analisis Excel",
    data=output.getvalue(),
    file_name="Hasil_Analisis_BAZNAS_2025.xlsx",
    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
)

st.success(
    "Dashboard BAZNAS UMKM Analytics berhasil dijalankan!"
)

st.caption(
    "BAZNAS UMKM Analytics | Data-Driven Economic "
    "and Business Problem Solving | 2025"
)
