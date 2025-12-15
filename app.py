import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
import time
import pandas as pd

# Konfigurasi Halaman Website
st.set_page_config(page_title="Simulasi Stiff ODE - TA 10", layout="wide")

st.title("🔬 Simulasi Sistem Kaku: Van der Pol Oscillator")
st.markdown("""
**Tugas Akhir 10 (TA-10) - Pemodelan dan Simulasi** Aplikasi ini mendemonstrasikan perbedaan performa antara metode Eksplisit (RK45) dan Implisit (Radau) 
pada persamaan diferensial kaku.
""")

# --- SIDEBAR KONFIGURASI ---
st.sidebar.header("Parameter Simulasi")

# Slider untuk Parameter Mu (Kekakuan)
mu = st.sidebar.slider("Parameter Kekakuan (μ)", min_value=1.0,
                       max_value=1000.0, value=500.0, step=10.0)
t_max = st.sidebar.slider("Durasi Simulasi (Waktu)",
                          min_value=100, max_value=5000, value=1000, step=100)

st.sidebar.markdown("---")
st.sidebar.info("""
**Panduan:**
- **μ Kecil (≈1):** Sistem normal, RK45 cepat.
- **μ Besar (>100):** Sistem Kaku (Stiff), RK45 lambat/gagal, Radau tetap cepat.
""")

# --- DEFINISI MODEL ---


def vanderpol(t, y, mu):
    y1, y2 = y
    dydt1 = y2
    dydt2 = mu * (1 - y1**2) * y2 - y1
    return [dydt1, dydt2]


y0 = [2.0, 0.0]  # Kondisi awal

# --- TOMBOL RUN ---
if st.button("Jalankan Simulasi", type="primary"):

    col1, col2 = st.columns(2)

    with st.spinner('Sedang menghitung solusi numerik...'):
        # 1. SOLVER RADAU (IMPLISIT) - Andalan untuk Stiff
        start_rad = time.time()
        sol_radau = solve_ivp(
            vanderpol, [0, t_max], y0, method='Radau', args=(mu,))
        time_rad = time.time() - start_rad

        # 2. SOLVER RK45 (EKSPLISIT) - Pembanding
        # Kita batasi max_step atau timeout logic sederhana agar web tidak hang jika mu besar
        start_rk = time.time()
        # Peringatan: RK45 pada mu=1000 bisa sangat lama, kita hanya jalankan jika mu < 500
        # atau kita biarkan tapi user harus menunggu.
        sol_rk45 = solve_ivp(
            vanderpol, [0, t_max], y0, method='RK45', args=(mu,))
        time_rk = time.time() - start_rk

    # --- TAMPILKAN HASIL ---

    # Metrik Kinerja
    st.subheader("📊 Perbandingan Kinerja Solver")
    metrik1, metrik2, metrik3 = st.columns(3)

    metrik1.metric("Waktu Komputasi (Radau)",
                   f"{time_rad:.4f} s", delta="Sangat Cepat", delta_color="normal")
    metrik2.metric("Evaluasi Fungsi (Radau)", f"{sol_radau.nfev} kali")

    delta_rk = "Lebih Lambat" if time_rk > time_rad else "Sebanding"
    metrik3.metric("Waktu Komputasi (RK45)",
                   f"{time_rk:.4f} s", delta=delta_rk, delta_color="inverse")

    # Tabel Data
    results = {
        "Metode": ["Radau (Implisit)", "RK45 (Eksplisit)"],
        "Waktu (detik)": [time_rad, time_rk],
        "Jumlah Langkah (nfev)": [sol_radau.nfev, sol_rk45.nfev],
        "Status": [sol_radau.message, sol_rk45.message]
    }
    st.table(pd.DataFrame(results))

    # --- VISUALISASI MATPLOTLIB ---
    st.subheader("📈 Visualisasi Grafik")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    # Plot Time Domain
    ax1.plot(sol_radau.t, sol_radau.y[0], 'r-', label='Radau (Stiff Solver)')
    ax1.plot(sol_rk45.t, sol_rk45.y[0], 'b--',
             alpha=0.5, label='RK45 (Eksplisit)')
    ax1.set_title(f"Posisi vs Waktu (μ={mu})")
    ax1.set_xlabel("Waktu")
    ax1.set_ylabel("Posisi (y1)")
    ax1.legend()
    ax1.grid(True)

    # Plot Phase Plane
    ax2.plot(sol_radau.y[0], sol_radau.y[1], 'g-', label='Limit Cycle')
    ax2.set_title("Phase Plane (Posisi vs Kecepatan)")
    ax2.set_xlabel("Posisi (y1)")
    ax2.set_ylabel("Kecepatan (y2)")
    ax2.grid(True)

    plt.tight_layout()
    st.pyplot(fig)

    # Opsi Download Data (Opsional tapi bagus untuk nilai plus)
    df_download = pd.DataFrame({
        "Time": sol_radau.t,
        "Position": sol_radau.y[0],
        "Velocity": sol_radau.y[1]
    })
    csv = df_download.to_csv(index=False).encode('utf-8')
    st.download_button("Download Hasil Simulasi (CSV)", csv,
                       "simulasi_stiff.csv", "text/csv")

else:
    st.write("Silakan atur parameter di sidebar kiri dan klik 'Jalankan Simulasi'.")
