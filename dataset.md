# BERTual: Rencana Dataset

Dokumen ini merinci semua data yang dipakai BERTual: **sumber yang sudah ada** dan **dataset yang akan dibangun sendiri**. Dataset buatan sendiri adalah kontribusi utama penelitian (lihat `first.md` dan `roadmap.md`).

> Status: rencana. Semua item bertanda **[VERIFIKASI]** harus dicek (lisensi, ketersediaan, versi) sebelum dipakai atau dikutip di naskah.

---

## 1. Ringkasan

| Dataset | Peran | Sumber | Status |
|---|---|---|---|
| UD Indonesian GSD | Evaluasi/pelatihan POS (UPOS) | Sudah ada | Siap diunduh, cek versi |
| IDN Tagged Corpus (CSUI) | POS pembanding (23 tag) | Sudah ada | Perlu pemetaan ke UPOS |
| IndoLEM | Benchmark POS + dependency | Sudah ada | Opsional |
| Wordnet Bahasa | Sumber sinonim dan gloss | Sudah ada | **[VERIFIKASI]** lisensi dan kualitas |
| Tesaurus Indonesia (Pusat Bahasa) | Sumber sinonim | Sudah ada | **[VERIFIKASI]** akses dan lisensi |
| Kateglo | Sumber sinonim tambahan | Sudah ada | **[VERIFIKASI]** lisensi |
| **BERTual-WSD** | Pelatihan dan evaluasi WSD | **Dibangun sendiri** | Kontribusi utama |
| **BERTual-LS** | Evaluasi lexical substitution | **Dibangun sendiri** | Kontribusi utama |

Dari pencarian awal, tidak ditemukan dataset WSD atau lexical substitution bahasa Indonesia yang standar. **[VERIFIKASI]** sekali lagi lewat Google Scholar dan ACL Anthology sebelum menulis klaim "belum ada" di Bab I.

---

## 2. Dataset yang sudah ada

### 2.1 POS tagging

**UD Indonesian GSD**
- 5.598 kalimat, sekitar 122 ribu kata; pembagian sekitar 97K/12K/11K kata (train/dev/test).
- Direvisi besar pada rilis UD v2.8–v2.9 (2021). Pakai rilis terbaru dan catat nomor versinya.
- Lisensi CC BY-SA 4.0. Genre: berita dan blog.
- Label UPOS (NOUN, VERB, ADJ, ADV, AUX, dst.), sesuai keluaran Stanza.
- Catatan penting: kata seperti *bisa*, *mampu*, *dapat* di korpus ini ditandai **AUX**.
- Kegunaan: mengukur akurasi tagger pada kalimat umum, bukan pada datasetmu.

**IDN Tagged Corpus (CSUI)**
- Sekitar 10 ribu kalimat, 23 kelas POS; split 8000/1000/1029.
- Lisensi CC BY-SA 4.0 (menurut katalog HuggingFace/SEACrowd). **[VERIFIKASI]** di sumber asli.
- Tagset berbeda dari UPOS. Pakai hanya sebagai pembanding, atau buat tabel pemetaan ke UPOS dan laporkan sebagai batasan.

**IndoLEM**
- Kumpulan tujuh tugas, termasuk POS dan dependency parsing (memuat UD-Indo-GSD dan PUD terkoreksi).
- Berguna bila ingin membandingkan checkpoint IndoBERT pada tugas morfosintaksis, di luar kebutuhan inti BERTual.

### 2.2 Sinonim dan relasi leksikal

| Sumber | Isi | Catatan |
|---|---|---|
| Wordnet Bahasa | WordNet gabungan Melayu–Indonesia, tersedia lewat Open Multilingual Wordnet | Definisi Indonesia awalnya noisy; banyak entri berasal dari pemetaan Inggris. Uji pada 30 kata target |
| Tesaurus Indonesia | Sekitar 48 ribu entri kata dengan sinonim dan antonim | Sumber kuat, tapi akses dan lisensi perlu dicek |
| Kateglo | Basis data kamus/sinonim | Pernah dipakai dalam penelitian kemiripan makna; cek lisensi |
| ConceptNet (id) | Relasi sinonim, sebagian dari OMW | Derivatif dan noisy; bukan sumber utama |

**Aturan pemakaian:** sumber sinonim hanya menghasilkan **kandidat**, bukan jawaban benar. Jawaban benar (gold) berasal dari annotator (lihat §4).

### 2.3 Daftar periksa lisensi dan etika

| Item | Status |
|---|---|
| UD GSD (CC BY-SA 4.0) | Sitasi + share-alike pada turunan |
| IDN Tagged Corpus | **[VERIFIKASI]** |
| Wordnet Bahasa / OMW | **[VERIFIKASI]** |
| Tesaurus Pusat Bahasa | **[VERIFIKASI]** |
| Kateglo | **[VERIFIKASI]** |
| KBBI daring (untuk gloss) | **[VERIFIKASI]** kebijakan penggunaan; hindari menyalin definisi massal bila tidak diizinkan |
| Sumber kalimat yang akan dikumpulkan | Catat URL, tanggal akses, lisensi |

Bila lisensi sumber gloss membatasi redistribusi, rilis dataset berisi **ID makna dan gloss parafrase buatan sendiri**, bukan salinan definisi.

---

## 3. BERTual-WSD

### 3.1 Tujuan
Melatih dan mengevaluasi kemampuan membedakan makna kata ambigu dari konteks (RQ1, RQ2).

### 3.2 Lingkup
- **30–50 kata target**: mayoritas homonim, 10–15 polisemi sebagai kategori analisis terpisah.
- Setiap kata punya **2–4 makna** (granularitas kasar).
- Sekitar **30–50 kalimat per kata** (target awal; sesuaikan dengan kapasitas annotator).

### 3.3 Inventaris makna (dikunci di Fase 1–2)
Per kata, simpan:
- `sense_id` (mis. `bisa_01`, `bisa_02`),
- gloss singkat (parafrase sendiri),
- kelas kata (UPOS),
- 2–3 contoh kalimat acuan (bukan bagian dari data uji).

### 3.4 Kandidat awal kata target (draf)

Berikut contoh homonim/polisemi yang umum dikenal. Ini **draf awal**, bukan daftar final; semua makna dan pembagian homonim/polisemi harus diverifikasi dengan KBBI dan dibahas dengan pembimbing.

| Kata | Contoh makna | Jenis (dugaan) |
|---|---|---|
| bisa | mampu; racun | Homonim |
| apel | buah; upacara | Homonim |
| bulan | satelit; satuan waktu | Homonim/polisemi |
| tahu | mengetahui; makanan | Homonim |
| kali | sungai; frekuensi | Homonim |
| genting | atap; kritis | Homonim |
| rapat | pertemuan; tidak berjarak | Homonim |
| pukul | memukul; penunjuk jam | Homonim |
| semi | tunas; setengah | Homonim |
| paku | pengait logam; tumbuhan | Homonim |
| buku | kitab; ruas | Homonim |
| teras | bagian rumah; inti | Homonim/polisemi |
| pesan | amanat; memesan | Polisemi/homonim |
| bandar | pelabuhan; bandar (judi/pemodal) | Polisemi |
| membaca | membaca teks; menafsirkan | Polisemi |

### 3.5 Format data (JSONL)

```json
{
  "id": "wsd_bisa_0001",
  "sentence": "Ular itu memiliki bisa yang mematikan.",
  "target": "bisa",
  "target_index": 4,
  "sense_id": "bisa_02",
  "pos_gold": "NOUN",
  "category": "homonym",
  "source": "<sumber>",
  "annotators": ["A1", "A2"],
  "adjudicated": false
}
```

### 3.6 Aturan pengumpulan kalimat
- Kalimat berbeda-beda; hindari duplikasi atau kalimat hampir identik.
- Variasi konteks (domain, panjang, struktur) agar model tidak mengandalkan satu pola.
- Sertakan juga contoh sulit: konteks ambigu, kata dalam idiom, bentuk berimbuhan.
- Catat sumber, tanggal akses, dan lisensi setiap kalimat.
- Hindari data pribadi atau ujaran sensitif yang tidak perlu.

### 3.7 Pembagian data

| Skema | Fungsi |
|---|---|
| **Split per kalimat** | Evaluasi standar (train/validation/test) |
| **Split per kata target** | Uji generalisasi ke kata yang tidak terlihat saat pelatihan |

- Beberapa kata (mis. 5–8) disisihkan sepenuhnya sebagai kata uji tak terlihat.
- Cegah kebocoran: kalimat dari dokumen atau sumber yang sama tidak tersebar lintas split.
- Test set dikunci sejak awal dan dibuka sekali di akhir.

---

## 4. BERTual-LS

### 4.1 Tujuan
Menguji kualitas lexical substitution (RQ2, RQ3) dengan metrik yang dapat dibandingkan pada literatur (gaya LS07).

### 4.2 Skema anotasi
Annotator **mengusulkan pengganti secara bebas** untuk kata target dalam kalimat, bukan menilai kandidat sistem. Ini mencegah evaluasi mengukur kualitas generator kandidatmu sendiri.

Aturan pengusulan:
- Pengganti harus mempertahankan makna kalimat dan tetap gramatikal.
- Beri 1–5 pengganti per item; boleh kosong bila tidak ada pengganti yang baik.
- Pengganti ditulis dalam **bentuk yang pas di kalimat** (sudah berimbuhan bila perlu), sehingga infleksi diuji.
- Pengganti multikata dicatat terpisah (flag), tidak dipakai di metrik utama.

### 4.3 Jumlah annotator
- Ideal 3–5 annotator per item agar muncul bobot suara per substitusi.
- Minimal 2 annotator pada subset untuk menghitung agreement.
- Bila annotator terbatas, kurangi jumlah item, bukan kualitas.

### 4.4 Format data (JSONL)

```json
{
  "id": "ls_bisa_0007",
  "sentence": "Saya bisa menyelesaikan pekerjaan ini.",
  "target": "bisa",
  "target_index": 1,
  "sense_id": "bisa_01",
  "pos_gold": "AUX",
  "substitutes": [
    {"word": "mampu", "votes": 4},
    {"word": "sanggup", "votes": 3},
    {"word": "dapat", "votes": 3}
  ],
  "multiword_substitutes": [],
  "n_annotators": 4,
  "source": "<sumber>"
}
```

### 4.5 Penilaian tambahan oleh manusia
Setelah sistem berjalan, sebagian keluaran sistem dinilai manusia pada skala (mis. 1–3 atau 1–5):
- kesetaraan makna,
- kealamian kalimat,
- ketepatan bentuk morfologis.

Penilai sebaiknya orang yang berbeda dari penyusun dataset.

### 4.6 Metrik
- **best**, **oot (out-of-ten)** sesuai LS07.
- P@1, P@3, MRR terhadap himpunan substitusi annotator.
- Metrik dilaporkan pula per kategori (homonim vs polisemi, kata seen vs unseen).

---

## 5. Pedoman anotasi

### 5.1 Isi pedoman (wajib)
1. Definisi tugas WSD dan LS.
2. Inventaris makna tiap kata, dengan contoh dan non-contoh.
3. Aturan untuk kasus tidak jelas: makna ambigu, idiom, nama diri, kutipan, kesalahan ketik.
4. Label khusus: `TIDAK_ADA` (tidak ada makna yang cocok), `AMBIGU` (lebih dari satu makna mungkin).
5. Aturan untuk pengganti: bentuk kata, afiksasi, kata multikata, kata serapan.
6. Contoh beranotasi penuh dan cara memutuskan.

### 5.2 Proses
| Tahap | Isi |
|---|---|
| Pilot | 100 kalimat, dua annotator, hitung agreement, revisi pedoman |
| Anotasi utama | Dengan pedoman final, tanpa saling melihat label |
| Adjudikasi | Perbedaan diselesaikan oleh pihak ketiga atau diskusi; catat alasan |
| Audit | Periksa sampel acak setelah adjudikasi |

### 5.3 Agreement
- **WSD:** Cohen's κ (2 annotator) atau Krippendorff's α (>2). Laporkan per kata dan per kategori (homonim vs polisemi).
- **LS:** ukuran kesepakatan himpunan pengganti (mis. overlap berpasangan antar annotator) dan agreement pada item biner bila relevan.
- Tetapkan ambang yang bisa diterima bersama pembimbing sebelum anotasi utama (jangan menyesuaikan setelah melihat hasil). Bila κ pilot rendah, revisi pedoman atau kurangi granularitas makna sebelum lanjut.

### 5.4 Etika dan administrasi
- Annotator mendapat penjelasan tugas dan persetujuan; catat kompensasi bila ada.
- Identitas annotator disamarkan dalam data rilis.
- Simpan versi pedoman dan riwayat revisi.

---

## 6. Struktur penyimpanan

```
research/dataset/
├── raw/                  # kalimat mentah + sumber + lisensi (tidak dirilis bila terbatas)
├── annotation/
│   ├── guideline_v*.md
│   ├── pilot/
│   └── adjudication/
├── wsd/
│   ├── senses.jsonl      # inventaris makna
│   ├── train.jsonl
│   ├── dev.jsonl
│   └── test.jsonl
├── ls/
│   ├── dev.jsonl
│   └── test.jsonl
├── splits/
│   ├── by_sentence.json
│   └── by_target_word.json
└── DATASHEET.md
```

Pakai ID tetap dan skrip pembuat split dengan seed agar split dapat direproduksi.

---

## 7. Datasheet (diisi seiring proyek)

Ikuti format *Datasheets for Datasets*. Minimal:

| Bagian | Isi |
|---|---|
| Motivasi | Mengapa dataset dibuat, untuk tugas apa |
| Komposisi | Jumlah kata, kalimat, makna, distribusi per kata/kategori |
| Pengumpulan | Sumber kalimat, periode, penyaringan |
| Anotasi | Pedoman, jumlah annotator, agreement, adjudikasi |
| Penggunaan | Tugas yang cocok dan tidak cocok |
| Distribusi | Lisensi, tempat rilis, apa yang tidak dirilis |
| Keterbatasan | Cakupan kata, bias domain, kelemahan agreement polisemi |

---

## 8. Kontrol kualitas dan risiko data

| Risiko | Mitigasi |
|---|---|
| Agreement rendah | Pilot awal, granularitas kasar, homonim lebih dulu |
| Distribusi makna timpang | Laporkan distribusi; pakai Macro-F1; kumpulkan kalimat tambahan untuk makna langka |
| Kebocoran antar split | Split per sumber/dokumen; periksa kemiripan antar kalimat |
| Bias domain (berita/blog) | Variasikan sumber; catat sebagai keterbatasan |
| Lisensi sumber | Daftar periksa §2.3; rilis ID + parafrase bila perlu |
| Kualitas sinonim sumber | Uji manual pada 30 kata; sumber hanya menghasilkan kandidat |
| Annotator terbatas | Rekrut sejak minggu 1; kurangi kata target bila perlu |
| Efek tagger pada hasil | Laporkan akurasi POS pada dataset sendiri |

---

## 9. Jadwal dataset (sinkron dengan roadmap)

| Minggu | Kegiatan |
|---|---|
| 1–2 | Pilih 30 kata, inventaris makna, cek lisensi, rekrut annotator |
| 3–4 | Pedoman v0.1, pilot 100 kalimat, hitung κ awal, revisi |
| 5–9 | Pengumpulan kalimat dan anotasi utama (WSD, lalu LS) |
| 10–11 | Adjudikasi, audit, pembersihan, kunci split |
| 11 | Datasheet draf, dataset dibekukan untuk eksperimen |

Milestone: **M3** (dataset tervalidasi, agreement terlapor, split dikunci).

---

## 10. Langkah berikutnya

1. Finalisasi daftar 30 kata target dan inventaris maknanya (verifikasi dengan KBBI).
2. Cek lisensi semua sumber pada §2.3.
3. Unduh UD GSD dan jalankan Stanza pada beberapa kalimat berisi *bisa*, lihat labelnya.
4. Tulis pedoman anotasi v0.1 dan rekrut annotator kedua.
5. Siapkan 100 kalimat pilot dan mulai anotasi.