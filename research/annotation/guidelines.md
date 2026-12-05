# Pedoman Anotasi BERTual (v0.1)

Dokumen ini menjadi panduan standar bagi seluruh annotator untuk dua tugas anotasi:
1. **Dataset A: Word Sense Disambiguation (WSD)**
2. **Dataset B: Lexical Substitution (skema usulan bebas ala LS07)**

> Status: **v0.1 (Siap Uji Pilot 100 Kalimat)**. Revisi akan dilakukan setelah penghitungan *inter-annotator agreement* (Cohen's κ) pada pilot.

---

## 1. Aturan Umum

1. **Perhatikan posisi kata target (`target_index`):** jika kata target muncul lebih dari sekali dalam kalimat (contoh: *"Saya **bisa** lari cepat karena ular itu memiliki **bisa**"*), anotasi **hanya** berlaku pada kemunculan yang ditandai.
2. **Bekerja secara independen:** jangan berdiskusi dengan annotator lain sebelum tahap adjudikasi.
3. **Gunakan konteks kalimat penuh:** jangan menebak hanya dari kata targetnya saja.

---

## 2. Tugas A: Pelabelan Makna (WSD)

Untuk setiap kalimat dan kata target:
1. Baca kalimat secara utuh.
2. Cocokkan makna kata target dengan daftar `sense_id` pada `research/dataset/target_words_v0.1.json`.
3. Pilih **tepat satu** `sense_id` yang paling sesuai.
4. Gunakan label khusus berikut hanya bila benar-benar diperlukan:
   - `OOS` (*Out-of-Sense*): kata target digunakan dalam makna sah bahasa Indonesia, tetapi belum tercakup di inventaris makna saat ini.
   - `UNCLEAR`: konteks kalimat terlalu pendek atau ambigu sehingga manusia pun tidak bisa memastikan maknanya.
   - `PROPER_NOUN`: kata target ternyata merupakan nama diri/entitas (mis. *Kota Malang*), bukan kata umum. Item ini akan disisihkan dari dataset.

### Contoh WSD
- Kalimat: *"Saya **bisa** menyelesaikan pekerjaan ini."* → `bisa.1` (`mampu`, `AUX`)
- Kalimat: *"Ular itu memiliki **bisa** yang mematikan."* → `bisa.2` (`racun`, `NOUN`)

---

## 3. Tugas B: Lexical Substitution (Skema LS07)

Berbeda dari evaluasi kandidat, pada tugas ini annotator **mengusulkan kata pengganti secara bebas** (tanpa melihat saran sistem).

### Aturan Pengusulan
1. Usulkan **1 hingga 5 kata pengganti** yang paling alami untuk menggantikan kata target pada kalimat tersebut.
2. Pengganti harus:
   - **Mempertahankan makna kalimat** secara akurat.
   - **Sesuai kelas kata (POS)** dan **gramatikal** bila langsung dimasukkan ke posisi kata target (termasuk imbuhan yang sesuai jika target berimbuhan).
   - Berupa **kata tunggal** (bukan frasa panjang). Jika satu-satunya padanan alami adalah frasa multikata, catat di kolom catatan (`notes`) dan jangan dipaksakan menjadi kata tunggal yang janggal.
3. Jika menurut Anda **tidak ada kata pengganti tunggal yang memadai** (misalnya makna terlalu spesifik sehingga menggantinya merusak kalimat), isi daftar substitusi dengan `[]` dan beri tanda `no_substitute: true`.
4. Urutkan usulan dari yang paling tepat hingga alternatif berikutnya.

### Contoh Lexical Substitution
- Kalimat: *"Saya **bisa** menyelesaikan pekerjaan ini."*
  - Usulan bebas: `["dapat", "mampu", "sanggup"]`
- Kalimat: *"Ular itu memiliki **bisa** yang mematikan."*
  - Usulan bebas: `["racun"]` (atau `[]` jika dirasa *racun* kurang spesifik di konteks tertentu — perbedaan ini wajar dan dicatat sebagai *votes*).

---

## 4. Prosedur Adjudikasi & Kontrol Kualitas

1. Setelah pilot 100 kalimat selesai oleh minimal 2 annotator, jalankan:
   ```powershell
   python research/annotation/compute_agreement.py --wsd-a annotator1.jsonl --wsd-b annotator2.jsonl
   ```
2. Target awal agreement WSD: **Cohen's κ ≥ 0,70** untuk homonim dan **≥ 0,60** untuk polisemi.
3. Setiap item yang berbeda label dibahas dalam sesi adjudikasi bersama, lalu keputusan final beserta alasan singkat dicatat di kolom `adjudication_note`.
4. Jika satu kata memiliki κ < 0,60 secara konsisten, tinjau ulang apakah definisi *gloss* perlu diperjelas atau granularitas maknanya terlalu halus.
