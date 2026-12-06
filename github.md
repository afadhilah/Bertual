Ada dua cara utama yang paling praktis untuk menghubungkan folder `D:\Project\Bertual` ke Google Colab:

---

### Cara 1: Via GitHub (Paling Rapi — Direkomendasikan untuk Skripsi)
Cocok karena kode di lokal dan Colab selalu sinkron serta punya riwayat versi (`.venv/` sudah otomatis diabaikan lewat [.gitignore](file:///d:/Project/Bertual/.gitignore)).

1. **Inisialisasi & push dari terminal lokal (`D:\Project\Bertual`):**
   ```powershell
   git init
   git add .
   git commit -m "Initial BERTual setup and Phase 1 artifacts"
   git branch -M main
   git remote add origin https://github.com/<username>/<nama-repo>.git
   git push -u origin main
   ```
   *(Buat repo baru di GitHub terlebih dahulu; repo **Public** paling mudah di-clone di Colab tanpa token, sedangkan **Private** butuh Personal Access Token.)*

2. **Di Sel 1 [01_colab_verify_and_probe.ipynb](file:///d:/Project/Bertual/research/notebooks/01_colab_verify_and_probe.ipynb) saat pakai kernel Colab:**
   Uncomment baris clone:
   ```python
   !git clone https://github.com/<username>/<nama-repo>.git /content/Bertual
   ```
   Setelah itu, setiap kali Anda mengubah kode di lokal lalu `git push`, di Colab cukup jalankan `!git -C /content/Bertual pull`.

---

### Cara 2: Via Google Drive (Paling Cepat Tanpa GitHub)
Cocok kalau ingin cepat tanpa setup Git, plus file hasil eksperimen (`research/experiments/results/*.json`) langsung tersimpan permanen di Drive.

1. Upload isi folder `D:\Project\Bertual` ke Google Drive di **`MyDrive/Bertual`** (pastikan **tidak** ikut meng-upload folder `.venv/` karena itu khusus Windows dan besar).
2. **Di Sel 1 [01_colab_verify_and_probe.ipynb](file:///d:/Project/Bertual/research/notebooks/01_colab_verify_and_probe.ipynb):**
   Uncomment 2 baris ini:
   ```python
   from google.colab import drive
   drive.mount('/content/drive')
   ```
3. Jalankan Sel 1 — notebook sudah otomatis mendeteksi `/content/drive/MyDrive/Bertual` dan menyetel `PROJECT_ROOT`.

---

Kalau Anda mau pakai **Cara 1 (GitHub)**, beri tahu saja — saya bisa langsung bantu jalankan `git init` dan commit pertama di lokal, Anda tinggal sambungkan URL repo GitHub-nya.