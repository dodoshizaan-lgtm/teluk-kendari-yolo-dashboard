# Workbench Computer Vision: Deteksi Kapal Nelayan Beroklusi (Teluk Kendari)

Sistem workbench interaktif berbasis **Streamlit** dan **Ultralytics YOLO** untuk penelitian:
> **Analisis Komparatif Detektor Satu Tahap YOLO Berbasis NMS dan NMS-Free untuk Deteksi Kapal Nelayan Beroklusi di Teluk Kendari**

## Cara Menjalankan

Klik ganda **`run_dashboard.bat`** atau jalankan lewat terminal:

```powershell
"C:\Program Files\Python314\python.exe" -m streamlit run app.py
```

*(Jika `python` sudah mengarah ke Python 3.14, cukup `python -m streamlit run app.py`.)*

## Struktur Ruang Kerja (`src/pages/`)

1. **Deteksi & Analisis Oklusi** (`workbench_image.py`) — Input gambar tunggal, kamera, maupun uji batch multi-gambar; menghitung `IoMin >= 0,20` untuk mendeteksi pasangan kapal beroklusi, zoom-in area oklusi, diagnostik `Before / After NMS` live, dan sweep ambang IoU.
2. **Analisis & Profiling Video** (`workbench_video.py`) — Pemrosesan video input pengguna menjadi video perbandingan H.264 side-by-side + log latensi, serta eksplorasi profiling penuh `5.343` frame Teluk Kendari.
3. **Evaluasi Eksperimen Teluk Kendari** (`research_benchmark.py`) — Hasil evaluasi kuantitatif 489 citra / 4.533 anotasi, sensitivitas IoU, Confusion Matrix, analisis Class-Agnostic, serta dinamika training 108 vs 94 epoch.
4. **Inspektor IoU, Grid & Dataset** (`cv_inspector.py`) — Kalkulator geometri IoU & IoMin yang tersambung ke bounding box gambar terakhir, audit dataset, dan perbandingan tugas CV.
