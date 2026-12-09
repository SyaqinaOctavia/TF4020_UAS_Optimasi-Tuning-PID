# Optimasi Tuning Pengontrol PID pada Sistem AVR Menggunakan Grey Wolf Optimizer (GWO)

Tugas Ujian Akhir Semester mata kuliah **TF4020 Sistem Kontrol Cerdas** — 13524088 Syaqina Octavia Rizha.

Proyek ini mengimplementasikan algoritma *Grey Wolf Optimizer* (GWO) dan *Particle Swarm Optimization* (PSO) dari nol dalam Python untuk menyetel parameter PID pada model linear *Automatic Voltage Regulator* (AVR), lalu mengevaluasi hasilnya di domain waktu, domain frekuensi, gangguan beban, dan sensitivitas parameter.

## Struktur Direktori

```text
TF4020_UAS_Optimasi-Tuning-PID/
├── README.md
├── requirements.txt
├── doc/
│   ├── rencana_eksperimen.md   # Rancangan simulasi dan spesifikasi eksperimen
│   └── laporan.tex             # Laporan akhir dalam format LaTeX
├── src/
│   ├── config.py               # Konstanta plant AVR, batas PID, pengaturan simulasi, dan parameter literatur
│   ├── avr_model.py            # Fungsi alih AVR, cek stabilitas, simulasi step/gangguan, Bode, pole, dan Ziegler-Nichols
│   ├── objectives.py           # Perhitungan metrik transien (tr, ts, Mp, Ess, ITAE) serta fungsi objektif ITAE dan W(K)
│   ├── optimizers.py           # Implementasi GWO (Mirjalili dkk., 2014) dan PSO (Gaing, 2004)
│   ├── run_experiments.py      # Pemeriksaan awal dan pelaksanaan Eksperimen 1–4, menyimpan JSON ke output/data/
│   └── visualize.py            # Membaca output/data/ untuk membuat 6 grafik (.png) dan tabel rekap (.csv/.md)
└── output/
    ├── data/                   # Hasil mentah (.json) dan tabel rekap (.csv, rekap_tabel.md)
    └── figures/                # Enam grafik utama (.png, 200 dpi)
```

## Cara Menjalankan

1. Pasang dependensi Python:

```bash
pip install -r requirements.txt
```

2. Jalankan seluruh pemeriksaan awal dan Eksperimen 1–4:

```bash
python src/run_experiments.py
```

3. Buat seluruh grafik di `output/figures/` dan tabel rekap di `output/data/` tanpa menjalankan ulang optimasi:

```bash
python src/visualize.py
```

4. Untuk mengompilasi `doc/laporan.tex` (misalnya di Overleaf atau distribusi TeX lokal), letakkan berkas `logo_itb.png` (atau `.pdf`) di direktori yang sama dengan `laporan.tex` serta pastikan folder gambar `output/figures/` dapat diakses sesuai `\graphicspath`.

## Ringkasan Hasil

- **Validasi model tanpa PID:** $V_{ss} = 0{,}9091$ PU, $t_r = 0{,}261$ s, $t_s = 6{,}99$ s, $M_p = 65{,}72\%$ (cocok dengan Tabel 2 Rais dkk., 2022).
- **Perbandingan fungsi objektif (20 run GWO, 30 agen × 50 iterasi = 1.500 evaluasi):**
  - **ITAE:** median $M_p = 18{,}98\%$, $t_r = 0{,}149$ s, $t_s = 0{,}82$ s, ITAE $= 0{,}0328$.
  - **$W(K)$ $\beta = 1{,}0$ (terpilih):** median $M_p = 1{,}29\%$, $t_r = 0{,}272$ s, $t_s = 0{,}41$ s, ITAE $= 0{,}0829$.
  - **$W(K)$ $\beta = 1{,}5$:** median $M_p = 0{,}55\%$, $t_r = 0{,}299$ s, $t_s = 0{,}46$ s, ITAE $= 0{,}0675$.
- **GWO-PID terbaik ($W(K)$ $\beta = 1{,}0$):** $K_p = 0{,}6648$, $K_i = 0{,}5651$, $K_d = 0{,}2522$ menghasilkan $M_p = 1{,}45\%$, $t_r = 0{,}266$ s, $t_s = 0{,}40$ s, $E_{ss} \approx 0$, dan *phase margin* $67{,}3^\circ$ (dibandingkan $16{,}1^\circ$ tanpa PID dan $26{,}4^\circ$ Ziegler–Nichols).
- **GWO vs PSO (20 run, 1.500 evaluasi):** tidak berbeda bermakna secara statistik (Mann–Whitney $U = 266{,}0$, $p = 0{,}0764$). Median PSO sedikit lebih rendah (0,0586 vs 0,0594), sedangkan sebaran GWO lebih sempit (STD 0,0076 vs 0,0228).
- **Ukuran populasi (total 1.500 evaluasi):** populasi kecil dengan iterasi panjang ($N = 10$, 150 iterasi, median 0,0588) jauh lebih baik daripada $N = 50$ (30 iterasi, median 0,0705).
- **Ketahanan:** GWO-PID pulih dari gangguan beban $\pm 0{,}20$ PU dalam 0,34–0,35 s dan tetap stabil pada seluruh 16 variasi konstanta waktu $T_A, T_E, T_G, T_S$ sebesar $\pm 25\%$ dan $\pm 50\%$ ($M_p$ maksimum 8,37%, $t_s$ maksimum 2,82 s, $\zeta_{\min} = 0{,}446$).

## Pustaka Acuan

1. Mirjalili, S., Mirjalili, S. M., & Lewis, A. (2014). *Grey Wolf Optimizer*. Advances in Engineering Software, 69, 46–61.
2. Gaing, Z.-L. (2004). *A Particle Swarm Optimization Approach for Optimum Design of PID Controller in AVR System*. IEEE Transactions on Energy Conversion, 19(2), 384–391.
3. Rais, M. C., Dekhandji, F. Z., Recioui, A., Rechid, M. S., & Djedi, L. (2022). *Comparative Study of Optimization Techniques Based PID Tuning for Automatic Voltage Regulator System*. Engineering Proceedings, 14(1), 21.
4. Kar, M. K., Kumaraswamy, A., Tripathy, P. K., Pradhan, P. C., Puhan, A., & Mahto, T. (2025). *Grey Wolf Optimizer-Based Tuning of an Automatic Voltage Regulator for Enhanced Stability*. Proc. 5th IEEE AESPC 2025, 1–5.
