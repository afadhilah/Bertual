# Pedoman Anotasi BERTual (v0.1 — Selaras `dataset.md`)

Panduan standar untuk dua tugas anotasi independen:
1. **BERTual-WSD** (Pelabelan Makna Kontekstual)
2. **BERTual-LS** (Usulan Pengganti Bebas ala LS07)

> Status: **v0.1 (Siap Pilot 100 Kalimat)**. Revisi dilakukan setelah perhitungan Cohen's κ awal pada pilot dan adjudikasi.

---

## 1. Aturan Umum & Etika
1. **Perhatikan posisi kata target (`target_index`):** jika kata target muncul lebih dari sekali (contoh: *"Saya **bisa** lari cepat karena ular itu memiliki **bisa**"*), anotasi **hanya** berlaku pada kemunculan di indeks yang ditandai.
2. **Independen:** jangan saling melihat label dengan annotator lain sebelum tahap adjudikasi.
3. **Identitas anonim:** identitas annotator disamarkan menjadi kode (`A1`, `A2`, dst.) pada rilis data.

---

## 2. Tugas A: BERTual-WSD (Pelabelan Makna)
1. Baca kalimat secara utuh dan pahami konteksnya.
2. Cocokkan makna kata target dengan inventaris makna di `research/dataset/wsd/senses.jsonl` (`bisa_01`, `bisa_02`, dst.).
3. Pilih **tepat satu** `sense_id` yang paling tepat.
4. **Label khusus & kasus tepi:**
   - `TIDAK_ADA`: kata target bermakna sah dalam bahasa Indonesia, namun maknanya tidak tercakup dalam daftar `sense_id` saat ini.
   - `AMBIGU`: konteks kalimat terlalu pendek atau secara sah memungkinkan lebih dari satu makna sekaligus.
   - **Nama diri / entitas** (mis. *Kota Malang*, *Jalan Sudirman*): beri tanda `PROPER_NOUN` agar disisihkan dari dataset.
   - **Idiom / kutipan / salah ketik:** jika kata menjadi bagian idiom tetap sehingga makna leksikalnya luluh, beri catatan di kolom `note` dan pilih `TIDAK_ADA` bila tidak cocok dengan makna harfiah maupun kiasan yang terdaftar.

### Contoh Beranotasi (WSD)
- *"Saya **bisa** menyelesaikan pekerjaan ini sebelum sore."* (`target_index=1`) → `bisa_01` (`AUX`, mampu)
- *"Ular kobra itu memiliki **bisa** yang sangat mematikan."* (`target_index=4`) → `bisa_02` (`NOUN`, racun)
- *Non-contoh (disisihkan):* *"Mereka berlibur ke Kota **Malang** minggu lalu."* → `PROPER_NOUN`

---

## 3. Tugas B: BERTual-LS (Usulan Pengganti Bebas ala LS07)
Annotator **mengusulkan kata pengganti secara bebas** tanpa melihat saran sistem.

### Aturan Pengusulan
1. Usulkan **1–5 kata pengganti** terbaik yang **mempertahankan makna kalimat** dan **tetap gramatikal**.
2. **Afiksasi / bentuk kata:** tulis pengganti dalam **bentuk yang sudah pas dimasukkan langsung ke kalimat** (berimbuhan bila target berimbuhan, mis. *menyelesaikan* → *menuntaskan*, bukan *tuntas*).
3. **Kata tunggal vs multikata:** utamakan kata tunggal. Jika padanan alami hanya ada dalam bentuk **frasa multikata**, catat di kolom `multiword_substitutes` (bukan di `substitutes` utama).
4. **Kata serapan:** diperbolehkan jika lazim dalam bahasa Indonesia baku/semi-baku (mis. *toksin*, *periode*, *kritis*).
5. **Boleh kosong (`[]`):** jika tidak ada pengganti tunggal yang memadai tanpa merusak makna kalimat.

### Contoh Beranotasi (LS)
- *"Saya **bisa** menyelesaikan pekerjaan ini."* → `substitutes`: `["mampu", "sanggup", "dapat"]`, `multiword_substitutes`: `[]`
- *"Ular itu memiliki **bisa** yang mematikan."* → `substitutes`: `["racun"]`, `multiword_substitutes`: `[]`

---

## 4. Proses Pilot, Agreement, & Adjudikasi
1. **Pilot:** 100 kalimat oleh minimal 2 annotator secara independen.
2. **Agreement:** hitung Cohen's κ (WSD, keseluruhan + per kata + homonim vs polisemi) dan *pairwise Jaccard overlap* (LS) dengan:
   ```powershell
   python research/annotation/compute_agreement.py --wsd-a annotator1.jsonl --wsd-b annotator2.jsonl
   ```
3. **Adjudikasi:** semua perbedaan diselesaikan melalui diskusi atau pihak ketiga; catat alasan di `research/dataset/annotation/adjudication/` dan set `adjudicated: true`.
4. **Audit:** periksa sampel acak pasca-adjudikasi sebelum membekukan dataset.
