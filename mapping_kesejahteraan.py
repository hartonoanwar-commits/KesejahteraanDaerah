"""
MAPPING KESEJAHTERAAN DAERAH
Data Engineer & Analyst Pipeline
BPS IPM & Kemiskinan 2025
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
import plotly.express as px
import plotly.graph_objects as go
import warnings
warnings.filterwarnings('ignore')

# Setting untuk VS Code agar plot tampil
import matplotlib
# Hapus atau comment baris di bawah ini
# matplotlib.use('TkAgg')  # Untuk VS Code di Windows

# Atau ganti dengan backend 'Agg' untuk non-interaktif
import matplotlib
matplotlib.use('Agg')  # Backend tanpa GUI, tetap bisa simpan gambar
# Jika pakai Mac/Linux: matplotlib.use('MacOSX')

"""
MAPPING KESEJAHTERAAN DAERAH
Data Engineer & Analyst Pipeline
BPS IPM & Kemiskinan 2025
"""

import pandas as pd
import numpy as np
import matplotlib
# Pilih backend yang kompatibel dengan Mac
matplotlib.use('Agg')  # Backend non-interaktif (tetap simpan gambar)
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
import plotly.express as px
import plotly.graph_objects as go
import warnings
warnings.filterwarnings('ignore')

# ============================================
# 1. MEMBUAT DATA SAMPEL
# ============================================

print("="*60)
print("📊 MAPPING KESEJAHTERAAN DAERAH")
print("Data BPS IPM & Kemiskinan 2025")
print("="*60)
print("\n📥 Memuat data...")

# Data 38 provinsi Indonesia
provinsi_data = {
    'Provinsi': [
        'DKI Jakarta', 'Jawa Barat', 'Jawa Tengah', 'DI Yogyakarta', 'Jawa Timur',
        'Banten', 'Bali', 'Nusa Tenggara Barat', 'Nusa Tenggara Timur', 
        'Kalimantan Barat', 'Kalimantan Tengah', 'Kalimantan Selatan', 
        'Kalimantan Timur', 'Kalimantan Utara', 'Sulawesi Utara', 'Sulawesi Tengah',
        'Sulawesi Selatan', 'Sulawesi Tenggara', 'Sulawesi Barat', 'Gorontalo',
        'Maluku', 'Maluku Utara', 'Papua Barat', 'Papua Barat Daya', 'Papua',
        'Papua Tengah', 'Papua Pegunungan', 'Papua Selatan', 'Aceh', 'Sumatera Utara',
        'Sumatera Barat', 'Riau', 'Kepulauan Riau', 'Jambi', 'Bengkulu',
        'Sumatera Selatan', 'Kepulauan Bangka Belitung', 'Lampung'
    ],
    'IPM': [
        85.05, 73.45, 74.98, 82.15, 76.13, 74.23, 79.37, 68.91, 65.45,
        71.23, 72.89, 71.23, 78.54, 73.45, 73.89, 70.23, 72.34, 69.87,
        68.45, 66.78, 67.89, 69.23, 65.23, 67.45, 60.23, 62.34, 54.91, 63.45,
        72.45, 71.23, 73.21, 74.89, 80.12, 71.34, 70.12, 71.56, 72.34, 70.89
    ],
    'Persentase_Kemiskinan': [
        4.45, 8.76, 9.87, 7.89, 10.34, 7.23, 3.72, 14.32, 19.45,
        8.34, 7.89, 6.78, 5.23, 7.12, 9.34, 11.23, 9.87, 12.34,
        13.21, 16.45, 17.23, 11.34, 15.67, 12.34, 26.89, 24.32, 27.45, 18.76,
        14.23, 10.45, 9.34, 7.89, 4.12, 9.12, 12.98, 11.23, 8.45, 11.45
    ]
}

df = pd.DataFrame(provinsi_data)

print(f"✅ Data berhasil dimuat: {len(df)} provinsi")
print(f"📊 Rentang IPM: {df['IPM'].min():.1f} - {df['IPM'].max():.1f}")
print(f"📊 Rentang Kemiskinan: {df['Persentase_Kemiskinan'].min():.1f}% - {df['Persentase_Kemiskinan'].max():.1f}%")

# ============================================
# 2. K-MEANS CLUSTERING
# ============================================

print("\n🤖 Melakukan clustering dengan K-Means...")

# Pilih fitur
features = ['IPM', 'Persentase_Kemiskinan']
X = df[features]

# Standardisasi
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Clustering dengan k=4
kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
df['Cluster'] = kmeans.fit_predict(X_scaled)

# Mapping cluster ke label
def map_cluster(cluster, centers):
    ipm_center = centers[cluster][0]
    poverty_center = centers[cluster][1]
    
    if ipm_center >= 75 and poverty_center <= 8:
        return 'Sejahtera (Tinggi)'
    elif ipm_center >= 70 and poverty_center <= 12:
        return 'Stabil (Menengah Atas)'
    elif ipm_center >= 65 and poverty_center <= 18:
        return 'Tertinggal (Menengah Bawah)'
    else:
        return 'Prioritas (Darurat)'

centers = scaler.inverse_transform(kmeans.cluster_centers_)
df['Status'] = df['Cluster'].apply(lambda x: map_cluster(x, centers))

print("✅ Clustering selesai")
print("\n📊 Distribusi Status:")
print(df['Status'].value_counts())

# ============================================
# 3. VISUALISASI STATIS (Matplotlib)
# ============================================

print("\n📈 Membuat visualisasi statis...")

# Figure 1: Scatter Plot
fig1, ax = plt.subplots(figsize=(14, 10))

colors = {'Sejahtera (Tinggi)': '#2ECC71', 
          'Stabil (Menengah Atas)': '#3498DB',
          'Tertinggal (Menengah Bawah)': '#F39C12', 
          'Prioritas (Darurat)': '#E74C3C'}

for status in df['Status'].unique():
    subset = df[df['Status'] == status]
    ax.scatter(subset['IPM'], subset['Persentase_Kemiskinan'], 
               label=status, s=200, alpha=0.7, 
               edgecolors='black', linewidth=1.5,
               color=colors.get(status, 'gray'))

# Tambah label provinsi
for _, row in df.iterrows():
    ax.annotate(row['Provinsi'], (row['IPM'], row['Persentase_Kemiskinan']),
                xytext=(5, 5), textcoords='offset points', fontsize=9, alpha=0.7)

ax.axhline(y=10, color='gray', linestyle='--', alpha=0.5)
ax.axvline(x=70, color='gray', linestyle='--', alpha=0.5)
ax.set_xlabel('Indeks Pembangunan Manusia (IPM)', fontsize=14)
ax.set_ylabel('Persentase Penduduk Miskin (%)', fontsize=14)
ax.set_title('Mapping Kesejahteraan Daerah: IPM vs Kemiskinan (2025)', 
             fontsize=16, fontweight='bold')
ax.legend(loc='upper right', fontsize=10)
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

# Figure 2: Bar Plot per Cluster
cluster_summary = df.groupby('Status').agg({
    'IPM': 'mean',
    'Persentase_Kemiskinan': 'mean',
    'Provinsi': 'count'
}).rename(columns={'Provinsi': 'Jumlah_Daerah'})

fig2, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))

cluster_summary['IPM'].sort_values().plot(kind='barh', ax=ax1, color='#3498DB')
ax1.set_xlabel('Rata-rata IPM', fontsize=12)
ax1.set_title('Rata-rata IPM per Cluster', fontsize=14)
ax1.grid(True, alpha=0.3)

cluster_summary['Persentase_Kemiskinan'].sort_values().plot(kind='barh', ax=ax2, color='#E74C3C')
ax2.set_xlabel('Rata-rata Persentase Kemiskinan (%)', fontsize=12)
ax2.set_title('Rata-rata Kemiskinan per Cluster', fontsize=14)
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

# ============================================
# 4. VISUALISASI INTERAKTIF (Plotly)
# ============================================

print("\n🌐 Membuat visualisasi interaktif (Plotly)...")

# Scatter plot interaktif
fig3 = px.scatter(df, x='IPM', y='Persentase_Kemiskinan', 
                  color='Status', hover_data=['Provinsi'],
                  title='📊 Mapping Kesejahteraan Daerah Indonesia 2025',
                  labels={'IPM': 'IPM', 'Persentase_Kemiskinan': '% Kemiskinan'},
                  color_discrete_map=colors)

fig3.add_hline(y=10, line_dash="dash", line_color="gray", opacity=0.5)
fig3.add_vline(x=70, line_dash="dash", line_color="gray", opacity=0.5)
fig3.show()

# ============================================
# 5. INSIGHT DAN REKOMENDASI
# ============================================

print("\n" + "="*60)
print("📌 INSIGHT PENTING")
print("="*60)

# Daerah prioritas
prioritas = df[df['Status'] == 'Prioritas (Darurat)']
if len(prioritas) > 0:
    print(f"\n🚨 DAFTAR DAERAH PRIORITAS DARURAT ({len(prioritas)} daerah):")
    for _, row in prioritas.iterrows():
        print(f"   • {row['Provinsi']}: IPM={row['IPM']:.1f}, Kemiskinan={row['Persentase_Kemiskinan']:.1f}%")
        print(f"     → Rekomendasi: Intervensi infrastruktur dasar + perlindungan sosial")

# Daerah model
model = df[df['Status'] == 'Sejahtera (Tinggi)']
if len(model) > 0:
    print(f"\n🏆 DAFTAR DAERAH MODEL ({len(model)} daerah):")
    for _, row in model.iterrows():
        print(f"   • {row['Provinsi']}: IPM={row['IPM']:.1f}, Kemiskinan={row['Persentase_Kemiskinan']:.1f}%")

# Korelasi
correlation = df['IPM'].corr(df['Persentase_Kemiskinan'])
print(f"\n📈 KORELASI IPM vs KEMISKINAN: {correlation:.3f}")
if correlation < -0.7:
    print("   ➜ Korelasi negatif sangat kuat!")
    print("   ➜ Peningkatan IPM diikuti penurunan kemiskinan yang signifikan")

# ============================================
# 6. EXPORT KE EXCEL
# ============================================

print("\n💾 Menyimpan hasil ke Excel...")
try:
    with pd.ExcelWriter('Mapping_Kesejahteraan_2025.xlsx', engine='openpyxl') as writer:
        df.to_excel(writer, sheet_name='Data_Utama', index=False)
        cluster_summary.to_excel(writer, sheet_name='Ringkasan_Cluster')
        
        # Tambah rekomendasi per provinsi
        df_rekomendasi = df[['Provinsi', 'Status', 'IPM', 'Persentase_Kemiskinan']].copy()
        df_rekomendasi.to_excel(writer, sheet_name='Rekomendasi', index=False)
    
    print("✅ File 'Mapping_Kesejahteraan_2025.xlsx' berhasil disimpan")
except Exception as e:
    print(f"⚠️ Gagal menyimpan Excel: {e}")

print("\n" + "="*60)
print("🎉 ANALISIS SELESAI!")
print("="*60)
print("\n📂 File yang dihasilkan:")
print("   • Mapping_Kesejahteraan_2025.xlsx - Data lengkap")
print("\n💡 Tips:")
print("   • Hover di plot interaktif untuk lihat detail")
print("   • Bisa zoom di plot Plotly dengan scroll mouse")
print("   • Data bisa diganti dengan file BPS asli")