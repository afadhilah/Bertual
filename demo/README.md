# Aplikasi Demo BERTual (Streamlit)

Aplikasi demo 1 halaman dengan 4 panel sesuai blueprint [first.md](../first.md):
1. **Analyzer:** input kalimat + pemilihan kata target berdasarkan **posisi (`target_index`)** — menangani kata berulang dalam satu kalimat.
2. **Context Inspector:** makna terprediksi (`sense_id` + *gloss*), UPOS, confidence terkalibrasi, status rekomendasi / jenis *abstention*, dan pratinjau kalimat.
3. **Candidate Comparison:** perbandingan berdampingan **B1 (Kamus)** vs **B3 (Jalur A / LS murni)** vs **P (Jalur B / BERTual penuh)**.
4. **Evaluation Dashboard:** tabel hasil nyata RQ1, WSD & ECE, B1 vs B3 vs P + Ablation, serta grafik **Risk–Coverage Curve** dari `research/experiments/results/`.

## Cara Menjalankan di Lokal (`.venv`)

```powershell
.\.venv\Scripts\Activate.ps1
streamlit run demo/app.py
```

## Skenario Uji Sidang yang Disarankan
1. **Kalimat kata ganda:** *"Saya bisa lari cepat karena ular itu memiliki bisa."* — uji `[1] bisa` (`bisa_01`, mampu) lalu `[8] bisa` (`bisa_02`, racun).
2. **Kasus polisemi:** *"Bank menawarkan kredit usaha rakyat dengan bunga yang rendah."* vs *"Bunga melati di teras rumah mengeluarkan aroma yang lembut."*
3. **Kasus Abstain-makna (OOV):** pilih kata di luar 30 kata target (mis. `[2] lari`) → sistem menampilkan **ABSTAIN (sense)**.
4. **Simulasi Abstain-substitusi:** naikkan slider `τ_sub` di sidebar ke `0.85` → lihat bagaimana sistem mempertahankan kata asli saat skor kandidat belum cukup meyakinkan.
