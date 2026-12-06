"""Expand BERTual inventory from 30 -> 100 target words (60 homonyms + 40 polysemes).

Appends 70 newly curated Indonesian ambiguous words (40 homonyms + 30 polysemes) to:
- research/dataset/wsd/senses.jsonl
- research/dataset/lexicon_seed.json
- research/dataset/sense_search_hints_100.json (loaded automatically by fetch_wikipedia_id.py)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

NEW_WORDS: List[Dict[str, Any]] = [
    # ======================== 40 NEW HOMONYMS ========================
    {
        "target": "salam",
        "category": "homonym",
        "senses": [
            {
                "sense_id": "salam_01",
                "label": "ucapan_hormat",
                "upos": "NOUN",
                "gloss": "ucapan damai, penghormatan, atau sapaan ketika bertemu maupun berpisah",
                "examples": [
                    "Pembicara membuka seminar dengan mengucapkan salam kepada seluruh peserta.",
                    "Sampaikan salam hangat saya kepada kedua orang tuamu di kampung.",
                ],
            },
            {
                "sense_id": "salam_02",
                "label": "daun_bumbu",
                "upos": "NOUN",
                "gloss": "jenis tumbuhan rempah yang daunnya harum dan sering dipakai sebagai bumbu masakan",
                "examples": [
                    "Ibu memasukkan dua lembar daun salam ke dalam rebusan daging sapi.",
                    "Aroma daun salam segar membuat kuah soto terasa lebih sedap.",
                ],
            },
        ],
        "lexicon": {
            "salam_01": ["sapaan", "penghormatan", "ucapan"],
            "salam_02": ["rempah", "bumbu"],
        },
        "hints": ["mengucapkan salam hormat sapaan", "daun salam bumbu masakan pohon", "salam sejahtera"],
    },
    {
        "target": "kabur",
        "category": "homonym",
        "senses": [
            {
                "sense_id": "kabur_01",
                "label": "melarikan_diri",
                "upos": "VERB",
                "gloss": "melarikan diri atau pergi diam-diam untuk menghindari sesuatu",
                "examples": [
                    "Tahanan itu berusaha kabur melalui jendela belakang gedung.",
                    "Pelaku pencurian langsung kabur sebelum petugas keamanan tiba.",
                ],
            },
            {
                "sense_id": "kabur_02",
                "label": "buram",
                "upos": "ADJ",
                "gloss": "tidak jelas terlihat, samar-samar, atau kurang tajam pandangannya",
                "examples": [
                    "Foto yang diambil saat tangan bergerak tampak kabur.",
                    "Pandangan matanya mulai kabur karena kelelahan membaca.",
                ],
            },
        ],
        "lexicon": {
            "kabur_01": ["melarikan", "minggat", "lolos"],
            "kabur_02": ["buram", "samar", "rabun"],
        },
        "hints": ["kabur melarikan diri penjara polisi", "penglihatan kabur buram samar gambar", "tampak kabur"],
    },
    {
        "target": "tawar",
        "category": "homonym",
        "senses": [
            {
                "sense_id": "tawar_01",
                "label": "tidak_berasa",
                "upos": "ADJ",
                "gloss": "tidak memiliki rasa asin, manis, atau kuat seperti air sungai dan roti polos",
                "examples": [
                    "Ikan mujair hidup dengan baik di perairan air tawar.",
                    "Sup sayur ini terasa agak tawar karena belum diberi garam.",
                ],
            },
            {
                "sense_id": "tawar_02",
                "label": "menawar_harga",
                "upos": "VERB",
                "gloss": "mengajukan permintaan pengurangan harga atau berunding dalam transaksi",
                "examples": [
                    "Pembeli di pasar tradisional biasanya tawar harga sebelum sepakat.",
                    "Jangan tawar terlalu rendah agar pedagang tetap mendapat untung.",
                ],
            },
        ],
        "lexicon": {
            "tawar_01": ["hambar", "polos"],
            "tawar_02": ["runding", "aju"],
        },
        "hints": ["air tawar ikan sungai danau", "tawar menawar harga pasar pembeli", "rasa tawar"],
    },
    {
        "target": "pacar",
        "category": "homonym",
        "senses": [
            {
                "sense_id": "pacar_01",
                "label": "kekasih",
                "upos": "NOUN",
                "gloss": "teman dekat lawan jenis yang menjalin hubungan kasih sayang",
                "examples": [
                    "Dia memperkenalkan pacar barunya kepada keluarga besar.",
                    "Mereka menonton film bersama pacar masing-masing di akhir pekan.",
                ],
            },
            {
                "sense_id": "pacar_02",
                "label": "tumbuhan_inai",
                "upos": "NOUN",
                "gloss": "tumbuhan perdu yang daunnya ditumbuk sebagai pewarna merah alami kuku atau kulit",
                "examples": [
                    "Pengantin wanita menghias kuku tangannya menggunakan daun pacar.",
                    "Bunga pacar air tumbuh subur di pekarangan rumah yang lembap.",
                ],
            },
        ],
        "lexicon": {
            "pacar_01": ["kekasih", "pasangan", "tambatan"],
            "pacar_02": ["inai", "henna"],
        },
        "hints": ["pacar kekasih hubungan cinta", "daun pacar inai kuku tumbuhan bunga", "pacar air"],
    },
    {
        "target": "dara",
        "category": "homonym",
        "senses": [
            {
                "sense_id": "dara_01",
                "label": "gadis",
                "upos": "NOUN",
                "gloss": "anak perempuan muda yang belum menikah atau gadis remaja",
                "examples": [
                    "Para dara di desa itu menari dengan pakaian adat berwarna cerah.",
                    "Sosok dara muda tersebut dikenal cerdas dan santun.",
                ],
            },
            {
                "sense_id": "dara_02",
                "label": "burung_merpati",
                "upos": "NOUN",
                "gloss": "jenis burung merpati yang sering dipelihara atau dilatih terbang",
                "examples": [
                    "Kawanan burung dara beterbangan di sekitar alun-alun kota.",
                    "Peternak merawat puluhan burung dara pos di kandang belakang.",
                ],
            },
        ],
        "lexicon": {
            "dara_01": ["gadis", "perawan", "pemudi"],
            "dara_02": ["merpati", "punai"],
        },
        "hints": ["anak dara gadis perawan muda", "burung dara merpati terbang kandang", "seorang dara"],
    },
    {
        "target": "baku",
        "category": "homonym",
        "senses": [
            {
                "sense_id": "baku_01",
                "label": "standar_pokok",
                "upos": "ADJ",
                "gloss": "bersifat pokok, utama, resmi, atau sesuai dengan kaidah standar yang diakui",
                "examples": [
                    "Karya ilmiah wajib ditulis menggunakan bahasa Indonesia yang baku.",
                    "Harga bahan baku produksi mengalami kenaikan bulan ini.",
                ],
            },
            {
                "sense_id": "baku_02",
                "label": "saling",
                "upos": "ADV",
                "gloss": "kata penanda perbuatan yang dilakukan secara saling berbalasan antara dua pihak",
                "examples": [
                    "Kedua kelompok massa sempat terlibat baku hantam sebelum polisi melerai.",
                    "Aparat keamanan terlibat baku tembak dengan kelompok bersenjata.",
                ],
            },
        ],
        "lexicon": {
            "baku_01": ["standar", "resmi", "pokok"],
            "baku_02": ["saling", "berbalasan"],
        },
        "hints": ["bahasa baku standar bahan pokok", "baku tembak baku hantam saling", "kata baku"],
    },
    {
        "target": "kembang",
        "category": "homonym",
        "senses": [
            {
                "sense_id": "kembang_01",
                "label": "bunga",
                "upos": "NOUN",
                "gloss": "bunga dari tumbuhan yang sering dipakai sebagai hiasan atau wewangian",
                "examples": [
                    "Taman kota dihiasi aneka kembang warna-warni yang harum.",
                    "Pedagang menjajakan kembang tabur di dekat gerbang pemakaman.",
                ],
            },
            {
                "sense_id": "kembang_02",
                "label": "mekar_tumbuh",
                "upos": "VERB",
                "gloss": "menjadi lebih besar, mekar, terbuka lebar, atau bertumbuh",
                "examples": [
                    "Proses tumbuh kembang balita perlu dipantau secara rutin di posyandu.",
                    "Adonan roti akan kembang sempurna setelah didiamkan satu jam.",
                ],
            },
        ],
        "lexicon": {
            "kembang_01": ["bunga", "puspa"],
            "kembang_02": ["mekar", "tumbuh", "berkembang"],
        },
        "hints": ["kembang bunga melati kamboja taman", "tumbuh kembang anak adonan mekar", "kembang api"],
    },
    {
        "target": "massa",
        "category": "homonym",
        "senses": [
            {
                "sense_id": "massa_01",
                "label": "bobot_materi",
                "upos": "NOUN",
                "gloss": "besaran fisika yang menyatakan banyaknya materi dalam suatu benda",
                "examples": [
                    "Siswa menghitung massa benda menggunakan neraca laboratorium.",
                    "Bintang raksasa memiliki massa jauh lebih besar daripada matahari.",
                ],
            },
            {
                "sense_id": "massa_02",
                "label": "kumpulan_orang",
                "upos": "NOUN",
                "gloss": "kumpulan orang dalam jumlah besar yang berkumpul untuk tujuan tertentu",
                "examples": [
                    "Ribuan massa berkumpul di depan gedung parlemen untuk menyampaikan aspirasi.",
                    "Media massa berperan penting menyebarkan informasi publik.",
                ],
            },
        ],
        "lexicon": {
            "massa_01": ["bobot", "berat"],
            "massa_02": ["kerumunan", "khalayak", "rakyat"],
        },
        "hints": ["massa fisika kilogram atom planet", "massa aksi unjuk rasa media massa", "jumlah massa"],
    },
    {
        "target": "seri",
        "category": "homonym",
        "senses": [
            {
                "sense_id": "seri_01",
                "label": "rangkaian",
                "upos": "NOUN",
                "gloss": "rangkaian cerita, buku, produk, atau acara yang terbit berurutan",
                "examples": [
                    "Penerbit merilis seri buku sains populer untuk pelajar sekolah menengah.",
                    "Ponsel pintar seri terbaru itu dilengkapi kamera beresolusi tinggi.",
                ],
            },
            {
                "sense_id": "seri_02",
                "label": "imbang",
                "upos": "ADJ",
                "gloss": "hasil pertandingan yang sama kuat tanpa ada pihak yang menang atau kalah",
                "examples": [
                    "Pertandingan sepak bola itu berakhir seri dengan skor dua sama.",
                    "Kedua tim bermain hati-hati sehingga kedudukan tetap seri hingga usai.",
                ],
            },
        ],
        "lexicon": {
            "seri_01": ["rangkaian", "serial", "edisi"],
            "seri_02": ["imbang", "draw", "seimbang"],
        },
        "hints": ["seri buku film episode rangkaian", "berakhir seri imbang skor pertandingan", "seri terbaru"],
    },
    {
        "target": "kapal",
        "category": "homonym",
        "senses": [
            {
                "sense_id": "kapal_01",
                "label": "kendaraan_laut",
                "upos": "NOUN",
                "gloss": "kendaraan pengangkut penumpang atau barang yang berlayar di perairan laut",
                "examples": [
                    "Kapal feri itu berangkat dari pelabuhan menuju pulau seberang.",
                    "Para nelayan memperbaiki lambung kapal sebelum musim melaut.",
                ],
            },
            {
                "sense_id": "kapal_02",
                "label": "kulit_mengeras",
                "upos": "NOUN",
                "gloss": "bagian kulit telapak tangan atau kaki yang menebal dan mengeras akibat gesekan",
                "examples": [
                    "Telapak tangannya ditumbuhi kapal karena setiap hari mengangkat beban berat.",
                    "Sepatu yang terlalu sempit sering menyebabkan kapal pada jari kaki.",
                ],
            },
        ],
        "lexicon": {
            "kapal_01": ["perahu", "bahtera", "armada"],
            "kapal_02": ["kalus", "belulang"],
        },
        "hints": ["kapal laut pelabuhan berlayar penumpang", "kapal kulit telapak kaki tangan mengeras", "sebuah kapal"],
    },
    {
        "target": "peluru",
        "category": "homonym",
        "senses": [
            {
                "sense_id": "peluru_01",
                "label": "proyektil",
                "upos": "NOUN",
                "gloss": "benda logam kecil yang ditembakkan dari senjata api",
                "examples": [
                    "Petugas menemukan selongsong peluru di lokasi kejadian.",
                    "Rompi antipeluru dirancang untuk menahan laju peluru berkecepatan tinggi.",
                ],
            },
            {
                "sense_id": "peluru_02",
                "label": "bola_atletik",
                "upos": "NOUN",
                "gloss": "bola logam berat yang ditolakkan dalam cabang olahraga atletik",
                "examples": [
                    "Atlet itu memecahkan rekor nasional dalam nomor tolak peluru putra.",
                    "Latihan kekuatan bahu sangat penting bagi pelempar peluru.",
                ],
            },
        ],
        "lexicon": {
            "peluru_01": ["proyektil", "amunisi", "mimis"],
            "peluru_02": ["bola"],
        },
        "hints": ["peluru senjata api tembakan proyektil", "tolak peluru atletik olahraga bola besi", "peluru kendali"],
    },
    {
        "target": "perak",
        "category": "homonym",
        "senses": [
            {
                "sense_id": "perak_01",
                "label": "logam_mulia",
                "upos": "NOUN",
                "gloss": "unsur logam mulia berwarna putih mengilap yang dipakai untuk perhiasan dan medali",
                "examples": [
                    "Kerajinan perak dari Kotagede sangat terkenal hingga mancanegara.",
                    "Kontingen Indonesia meraih medali perak pada cabang bulu tangkis.",
                ],
            },
            {
                "sense_id": "perak_02",
                "label": "satuan_uang",
                "upos": "NOUN",
                "gloss": "sebutan informal untuk satuan mata uang rupiah dalam percakapan sehari-hari",
                "examples": [
                    "Harga gorengan di kantin itu hanya dua ribu perak per buah.",
                    "Ia masih menyimpan uang kembalian lima ratus perak di sakunya.",
                ],
            },
        ],
        "lexicon": {
            "perak_01": ["logam", "argentum"],
            "perak_02": ["rupiah"],
        },
        "hints": ["logam perak medali perhiasan kimia", "ribu perak rupiah harga uang", "medali perak"],
    },
    {
        "target": "asam",
        "category": "homonym",
        "senses": [
            {
                "sense_id": "asam_01",
                "label": "rasa_kimia",
                "upos": "ADJ",
                "gloss": "berasa masam seperti cuka atau senyawa kimia ber-pH rendah",
                "examples": [
                    "Buah mangga muda ini terasa sangat asam saat digigit.",
                    "Larutan asam kuat dapat mengubah warna kertas lakmus biru menjadi merah.",
                ],
            },
            {
                "sense_id": "asam_02",
                "label": "pohon_buah",
                "upos": "NOUN",
                "gloss": "jenis pohon besar berbuah polong cokelat yang daging buahnya dipakai sebagai bumbu",
                "examples": [
                    "Pohon asam jawa rindang tumbuh di sepanjang tepi jalan lama.",
                    "Ibu melarutkan asam jawa untuk campuran bumbu sayur asem.",
                ],
            },
        ],
        "lexicon": {
            "asam_01": ["masam", "kecut"],
            "asam_02": ["tamarind"],
        },
        "hints": ["asam kimia larutan ph lambung", "pohon asam jawa buah bumbu sayur", "rasa asam"],
    },
    {
        "target": "pinang",
        "category": "homonym",
        "senses": [
            {
                "sense_id": "pinang_01",
                "label": "pohon_palem",
                "upos": "NOUN",
                "gloss": "jenis tumbuhan palem berbatang lurus tinggi yang buahnya biasa dimakan bersama sirih",
                "examples": [
                    "Pohon pinang banyak ditanam sebagai pembatas kebun warga.",
                    "Lomba panjat pinang selalu memeriahkan perayaan hari kemerdekaan.",
                ],
            },
            {
                "sense_id": "pinang_02",
                "label": "melamar",
                "upos": "VERB",
                "gloss": "meminta atau melamar seseorang untuk dijadikan pasangan hidup atau bergabung",
                "examples": [
                    "Keluarga pihak pria datang untuk pinang putri sulung mereka.",
                    "Klub besar itu berniat pinang pemain muda berbakat tersebut.",
                ],
            },
        ],
        "lexicon": {
            "pinang_01": ["jambe", "palem"],
            "pinang_02": ["lamar", "meminang", "ajak"],
        },
        "hints": ["pohon pinang sirih panjat buah", "pinang melamar pernikahan klub", "buah pinang"],
    },
    {
        "target": "sari",
        "category": "homonym",
        "senses": [
            {
                "sense_id": "sari_01",
                "label": "inti_ekstrak",
                "upos": "NOUN",
                "gloss": "bagian terpenting, pati, ekstrak cairan, atau serbuk halus dari bunga dan makanan",
                "examples": [
                    "Lebah mengumpulkan serbuk sari dari bunga yang sedang mekar.",
                    "Minuman sari buah jeruk segar baik untuk daya tahan tubuh.",
                ],
            },
            {
                "sense_id": "sari_02",
                "label": "kain_india",
                "upos": "NOUN",
                "gloss": "pakaian tradisional wanita Asia Selatan berupa kain panjang yang dililitkan di tubuh",
                "examples": [
                    "Para penari mengenakan kain sari sutra berwarna merah keemasan.",
                    "Busana sari tradisional sering dipakai pada perayaan Diwali.",
                ],
            },
        ],
        "lexicon": {
            "sari_01": ["pati", "inti", "ekstrak"],
            "sari_02": ["busana", "kain"],
        },
        "hints": ["serbuk sari buah pati ekstrak", "kain sari pakaian tradisional india", "sari makanan"],
    },
    {
        "target": "kaca",
        "category": "homonym",
        "senses": [
            {
                "sense_id": "kaca_01",
                "label": "benda_bening",
                "upos": "NOUN",
                "gloss": "bahan padat bening dan mudah pecah yang dibuat dari silika untuk jendela atau cermin",
                "examples": [
                    "Pekerja membersihkan kaca jendela gedung bertingkat setiap minggu.",
                    "Hati-hati saat menyapu pecahan kaca di lantai dapur.",
                ],
            },
            {
                "sense_id": "kaca_02",
                "label": "halaman",
                "upos": "NOUN",
                "gloss": "muka atau halaman lembaran dalam buku, naskah, atau kitab",
                "examples": [
                    "Catatan kaki tersebut tercantum pada kaca kedua puluh buku sejarah itu.",
                    "Pembaca dapat membuka kaca terakhir untuk melihat daftar pustaka.",
                ],
            },
        ],
        "lexicon": {
            "kaca_01": ["gelas", "cermin", "kristal"],
            "kaca_02": ["halaman", "muka"],
        },
        "hints": ["kaca jendela cermin bahan bening", "kaca halaman buku naskah muka", "kaca mata"],
    },
    {
        "target": "ban",
        "category": "homonym",
        "senses": [
            {
                "sense_id": "ban_01",
                "label": "karet_roda",
                "upos": "NOUN",
                "gloss": "lingkaran karet berisi udara yang dipasang melingkari pelek roda kendaraan",
                "examples": [
                    "Pengendara memeriksa tekanan angin ban sebelum menempuh perjalanan jauh.",
                    "Mobil itu menepi ke bahu jalan karena ban belakangnya bocor.",
                ],
            },
            {
                "sense_id": "ban_02",
                "label": "sabuk_pita",
                "upos": "NOUN",
                "gloss": "pita lebar, sabuk, atau jalur berjalan yang melingkar pada mesin dan pakaian",
                "examples": [
                    "Kapten tim mengenakan ban kapten berwarna kuning di lengan kirinya.",
                    "Koper penumpang bergerak di atas ban berjalan di aula kedatangan.",
                ],
            },
        ],
        "lexicon": {
            "ban_01": ["roda"],
            "ban_02": ["sabuk", "pita", "ikat"],
        },
        "hints": ["ban mobil motor roda karet", "ban kapten ban berjalan sabuk pita", "ban dalam"],
    },
    {
        "target": "gas",
        "category": "homonym",
        "senses": [
            {
                "sense_id": "gas_01",
                "label": "zat_udara",
                "upos": "NOUN",
                "gloss": "zat ringan bersifat seperti udara yang tidak memiliki bentuk tetap dan mudah memuai",
                "examples": [
                    "Oksigen dan nitrogen merupakan contoh gas penyusun atmosfer bumi.",
                    "Warga diminta memeriksa selang tabung gas secara berkala.",
                ],
            },
            {
                "sense_id": "gas_02",
                "label": "pedal_kecepatan",
                "upos": "NOUN",
                "gloss": "tuas atau pedal pengatur pasokan bahan bakar untuk mempercepat laju kendaraan",
                "examples": [
                    "Pengemudi menginjak pedal gas perlahan saat menanjak bukit.",
                    "Jangan langsung menarik gas penuh ketika mesin masih dingin.",
                ],
            },
        ],
        "lexicon": {
            "gas_01": ["uap", "udara", "zat"],
            "gas_02": ["akselerator", "pedal"],
        },
        "hints": ["gas alam bumi kimia tabung udara", "pedal gas kecepatan mesin kendaraan", "gas buang"],
    },
    {
        "target": "aki",
        "category": "homonym",
        "senses": [
            {
                "sense_id": "aki_01",
                "label": "baterai_kendaraan",
                "upos": "NOUN",
                "gloss": "alat penyimpan energi listrik isi ulang yang digunakan pada kendaraan bermotor",
                "examples": [
                    "Mesin mobil sulit dinyalakan karena tegangan aki sudah melemah.",
                    "Teknisi memeriksa ketinggian air aki di bengkel resmi.",
                ],
            },
            {
                "sense_id": "aki_02",
                "label": "kakek",
                "upos": "NOUN",
                "gloss": "sebutan hormat untuk kakek atau laki-laki berusia lanjut di beberapa daerah",
                "examples": [
                    "Anak-anak desa senang mendengarkan kisah lama dari seorang aki bijak.",
                    "Aki itu masih aktif berkebun di lereng bukit setiap pagi.",
                ],
            },
        ],
        "lexicon": {
            "aki_01": ["baterai", "akumulator"],
            "aki_02": ["kakek", "eyang", "datuk"],
        },
        "hints": ["aki baterai listrik mobil motor", "aki kakek orang tua sunda", "air aki"],
    },
    {
        "target": "koma",
        "category": "homonym",
        "senses": [
            {
                "sense_id": "koma_01",
                "label": "tanda_baca",
                "upos": "NOUN",
                "gloss": "tanda baca berbentuk titik berekor untuk memisahkan unsur dalam kalimat atau desimal",
                "examples": [
                    "Gunakan tanda koma sebelum kata penghubung pertentangan dalam kalimat.",
                    "Hasil pengukuran menunjukkan angka tiga koma lima sentimeter.",
                ],
            },
            {
                "sense_id": "koma_02",
                "label": "tidak_sadar",
                "upos": "NOUN",
                "gloss": "keadaan tidak sadarkan diri secara mendalam akibat cedera berat atau penyakit",
                "examples": [
                    "Pasien korban kecelakaan itu sempat mengalami koma selama tiga hari.",
                    "Tim dokter memantau ketat tanda vital pasien yang masih koma.",
                ],
            },
        ],
        "lexicon": {
            "koma_01": ["jeda", "pemisah"],
            "koma_02": ["pingsan", "tak sadar"],
        },
        "hints": ["tanda koma kalimat desimal ejaan", "pasien koma tidak sadar rumah sakit", "koma dan titik"],
    },
    {
        "target": "titik",
        "category": "homonym",
        "senses": [
            {
                "sense_id": "titik_01",
                "label": "tanda_posisi",
                "upos": "NOUN",
                "gloss": "tanda baca pengakhir kalimat, noktah kecil, atau posisi tertentu pada ruang maupun suhu",
                "examples": [
                    "Setiap kalimat berita diakhiri dengan tanda titik.",
                    "Air murni mendidih pada titik didih seratus derajat celsius.",
                ],
            },
            {
                "sense_id": "titik_02",
                "label": "tetes_cairan",
                "upos": "NOUN",
                "gloss": "tetesan kecil cairan seperti air hujan, keringat, atau darah",
                "examples": [
                    "Mereka berjuang hingga titik darah penghabisan demi mempertahankan kemerdekaan.",
                    "Titik embun pagi berkilauan di ujung dedaunan hijau.",
                ],
            },
        ],
        "lexicon": {
            "titik_01": ["noktah", "posisi", "lokasi"],
            "titik_02": ["tetes", "rintik", "butir"],
        },
        "hints": ["tanda titik koordinat didih puncak", "titik darah embun hujan tetes", "pada titik"],
    },
    {
        "target": "dalam",
        "category": "homonym",
        "senses": [
            {
                "sense_id": "dalam_01",
                "label": "jauh_ke_bawah",
                "upos": "ADJ",
                "gloss": "berjarak jauh dari permukaan ke dasar, atau bersifat sangat mendalam dan kuat",
                "examples": [
                    "Palung laut tersebut sangat dalam hingga sulit dijangkau penyelam.",
                    "Peneliti melakukan kajian yang dalam terhadap naskah kuno itu.",
                ],
            },
            {
                "sense_id": "dalam_02",
                "label": "preposisi",
                "upos": "ADP",
                "gloss": "kata depan penunjuk posisi di ruang tertutup, lingkungan, atau rentang waktu tertentu",
                "examples": [
                    "Buku catatan itu tersimpan rapi di dalam tas ranselnya.",
                    "Rencana pembangunan akan diselesaikan dalam waktu enam bulan.",
                ],
            },
        ],
        "lexicon": {
            "dalam_01": ["mendalam", "curam", "palung"],
            "dalam_02": ["pada", "selama"],
        },
        "hints": ["laut dalam sungai jurang mendalam", "di dalam rumah waktu kegiatan", "sangat dalam"],
    },
    {
        "target": "sampai",
        "category": "homonym",
        "senses": [
            {
                "sense_id": "sampai_01",
                "label": "tiba",
                "upos": "VERB",
                "gloss": "tiba di tempat tujuan atau mencapai sasaran yang dituju",
                "examples": [
                    "Kereta malam akhirnya sampai di stasiun tujuan tepat waktu.",
                    "Surat undangan itu sudah sampai ke tangan para tamu.",
                ],
            },
            {
                "sense_id": "sampai_02",
                "label": "hingga",
                "upos": "ADP",
                "gloss": "kata depan penanda batas akhir waktu, tempat, atau tingkat tertentu",
                "examples": [
                    "Pameran teknologi dibuka mulai hari Senin sampai Jumat.",
                    "Diskusi berlangsung hangat sampai menjelang tengah malam.",
                ],
            },
        ],
        "lexicon": {
            "sampai_01": ["tiba", "datang", "mencapai"],
            "sampai_02": ["hingga", "batasan"],
        },
        "hints": ["sampai di tujuan stasiun rumah tiba", "dari pagi sampai malam hingga tahun", "telah sampai"],
    },
    {
        "target": "lewat",
        "category": "homonym",
        "senses": [
            {
                "sense_id": "lewat_01",
                "label": "melintas",
                "upos": "VERB",
                "gloss": "berjalan melintasi suatu tempat atau berlalu melampaui batas waktu",
                "examples": [
                    "Banyak kendaraan berat lewat di jalan lingkar luar pada malam hari.",
                    "Batas waktu pengumpulan tugas sudah lewat sejak kemarin.",
                ],
            },
            {
                "sense_id": "lewat_02",
                "label": "melalui",
                "upos": "ADP",
                "gloss": "dengan perantaraan, memakai jalur, atau menggunakan sarana tertentu",
                "examples": [
                    "Pendaftaran beasiswa dapat dilakukan secara daring lewat laman resmi.",
                    "Ia menyampaikan pesan tersebut lewat sekretaris perusahaan.",
                ],
            },
        ],
        "lexicon": {
            "lewat_01": ["melintas", "berlalu", "melampaui"],
            "lewat_02": ["melalui", "via", "dengan"],
        },
        "hints": ["kendaraan lewat jalan waktu berlalu", "lewat internet surat perantara melalui", "sudah lewat"],
    },
    {
        "target": "bagi",
        "category": "homonym",
        "senses": [
            {
                "sense_id": "bagi_01",
                "label": "membagi",
                "upos": "VERB",
                "gloss": "memecah sesuatu menjadi beberapa bagian atau operasi pembagian matematika",
                "examples": [
                    "Guru meminta siswa bagi kelompok diskusi menjadi empat regu.",
                    "Operasi bagi pada bilangan bulat menghasilkan nilai hasil bagi dan sisa.",
                ],
            },
            {
                "sense_id": "bagi_02",
                "label": "untuk",
                "upos": "ADP",
                "gloss": "kata depan yang menyatakan peruntukan, manfaat, atau sudut pandang seseorang",
                "examples": [
                    "Olahraga teratur sangat bermanfaat bagi kesehatan jantung.",
                    "Bagi sebagian peneliti, metode ini terasa lebih efisien.",
                ],
            },
        ],
        "lexicon": {
            "bagi_01": ["pecah", "pisahkan", "distribusi"],
            "bagi_02": ["untuk", "buat", "terhadap"],
        },
        "hints": ["hasil bagi matematika pembagian kelompok", "bermanfaat bagi masyarakat untuk siswa", "bagi mereka"],
    },
    {
        "target": "buat",
        "category": "homonym",
        "senses": [
            {
                "sense_id": "buat_01",
                "label": "membuat",
                "upos": "VERB",
                "gloss": "menciptakan, menghasilkan, atau menyebabkan terjadinya suatu keadaan",
                "examples": [
                    "Mahasiswa diminta buat ringkasan materi sebelum perkuliahan dimulai.",
                    "Kabar gembira itu buat suasana rumah menjadi sangat meriah.",
                ],
            },
            {
                "sense_id": "buat_02",
                "label": "untuk",
                "upos": "ADP",
                "gloss": "kata depan penunjuk sasaran, peruntukan, atau penerima sesuatu",
                "examples": [
                    "Hadiah kecil ini khusus saya beli buat adik di rumah.",
                    "Ruangan tambahan disiapkan buat para tamu undangan.",
                ],
            },
        ],
        "lexicon": {
            "buat_01": ["cipta", "bikin", "kerjakan"],
            "buat_02": ["untuk", "bagi", "guna"],
        },
        "hints": ["buat karya rencana bikin cipta", "khusus buat kamu untuk masyarakat", "dapat buat"],
    },
    {
        "target": "akan",
        "category": "homonym",
        "senses": [
            {
                "sense_id": "akan_01",
                "label": "masa_depan",
                "upos": "AUX",
                "gloss": "kata bantu penanda bahwa suatu peristiwa terjadi pada waktu mendatang",
                "examples": [
                    "Konferensi internasional itu akan diselenggarakan bulan depan.",
                    "Tim peneliti akan menguji model pada data baru besok pagi.",
                ],
            },
            {
                "sense_id": "akan_02",
                "label": "terhadap",
                "upos": "ADP",
                "gloss": "kata depan yang bermakna mengenai, tentang, atau terhadap suatu hal",
                "examples": [
                    "Masyarakat mulai sadar akan pentingnya menjaga kelestarian lingkungan.",
                    "Ia masih teringat akan nasihat gurunya di masa sekolah.",
                ],
            },
        ],
        "lexicon": {
            "akan_01": ["bakal", "hendak"],
            "akan_02": ["terhadap", "mengenai", "tentang"],
        },
        "hints": ["akan dilaksanakan segera bakal terjadi", "sadar akan pentingnya teringat akan", "akan tetapi"],
    },
    {
        "target": "baru",
        "category": "homonym",
        "senses": [
            {
                "sense_id": "baru_01",
                "label": "belum_lama",
                "upos": "ADJ",
                "gloss": "belum pernah dipakai, belum lama dibuat, atau bersifat mutakhir",
                "examples": [
                    "Pemerintah meresmikan gedung perpustakaan baru di pusat kota.",
                    "Metode baru ini mampu mempercepat proses komputasi secara signifikan.",
                ],
            },
            {
                "sense_id": "baru_02",
                "label": "barusan_kemudian",
                "upos": "ADV",
                "gloss": "kata keterangan yang bermakna belum lama berselang atau hanya setelah syarat terpenuhi",
                "examples": [
                    "Peserta baru diperbolehkan masuk ruangan setelah menunjukkan kartu identitas.",
                    "Hujan baru saja reda beberapa menit yang lalu.",
                ],
            },
        ],
        "lexicon": {
            "baru_01": ["anyar", "mutakhir", "modern"],
            "baru_02": ["barusan", "kemudian", "hanya"],
        },
        "hints": ["gedung baru metode sistem terbaru", "baru saja baru dapat setelah itu", "yang baru"],
    },
    {
        "target": "lama",
        "category": "homonym",
        "senses": [
            {
                "sense_id": "lama_01",
                "label": "durasi_panjang",
                "upos": "ADJ",
                "gloss": "memakan rentang waktu yang panjang atau berlangsung terus-menerus",
                "examples": [
                    "Perjalanan laut menuju pulau terpencil itu memakan waktu cukup lama.",
                    "Ia sudah lama bekerja sebagai peneliti di lembaga tersebut.",
                ],
            },
            {
                "sense_id": "lama_02",
                "label": "terdahulu_usang",
                "upos": "ADJ",
                "gloss": "berasal dari zaman dahulu, bukan yang terbaru, atau sudah tua",
                "examples": [
                    "Arsip surat kabar lama tersimpan rapi di ruang koleksi langka.",
                    "Mereka merenovasi bangunan lama bergaya kolonial tersebut.",
                ],
            },
        ],
        "lexicon": {
            "lama_01": ["panjang", "berkepanjangan"],
            "lama_02": ["kuno", "terdahulu", "lawas", "usang"],
        },
        "hints": ["waktu lama bertahun cukup berlangsung", "bangunan lama naskah kuno versi lama", "lebih lama"],
    },
    {
        "target": "bangun",
        "category": "homonym",
        "senses": [
            {
                "sense_id": "bangun_01",
                "label": "terjaga_bangkit",
                "upos": "VERB",
                "gloss": "terjaga dari tidur atau bangkit berdiri kembali setelah jatuh",
                "examples": [
                    "Setiap hari ia bangun pukul lima pagi untuk berolahraga.",
                    "Pemain itu segera bangun setelah terjatuh di lapangan.",
                ],
            },
            {
                "sense_id": "bangun_02",
                "label": "bentuk_mendirikan",
                "upos": "NOUN",
                "gloss": "bentuk geometris suatu benda atau tindakan mendirikan struktur bangunan",
                "examples": [
                    "Kubus dan balok termasuk contoh bangun ruang dalam matematika.",
                    "Warga bergotong royong bangun jembatan kayu di desa.",
                ],
            },
        ],
        "lexicon": {
            "bangun_01": ["terjaga", "sadar", "bangkit"],
            "bangun_02": ["bentuk", "struktur", "dirikan"],
        },
        "hints": ["bangun tidur pagi bangkit terjaga", "bangun ruang datar geometri struktur", "bangun rumah"],
    },
    {
        "target": "bebek",
        "category": "homonym",
        "senses": [
            {
                "sense_id": "bebek_01",
                "label": "unggas",
                "upos": "NOUN",
                "gloss": "hewan unggas air berkaki berselaput dan berparuh pipih yang menghasilkan telur",
                "examples": [
                    "Peternak menggembalakan kawanan bebek di area persawahan.",
                    "Telur bebek asin merupakan oleh-oleh khas dari daerah Brebes.",
                ],
            },
            {
                "sense_id": "bebek_02",
                "label": "sepeda_motor",
                "upos": "NOUN",
                "gloss": "jenis sepeda motor berukuran kecil dengan rangka rendah dan transmisi semi-otomatis",
                "examples": [
                    "Sepeda motor bebek banyak digunakan masyarakat karena irit bahan bakar.",
                    "Pembalap muda itu tampil gemilang di kelas motor bebek.",
                ],
            },
        ],
        "lexicon": {
            "bebek_01": ["itik", "unggas"],
            "bebek_02": ["motor"],
        },
        "hints": ["bebek itik unggas telur peternakan", "sepeda motor bebek mesin transmisi", "daging bebek"],
    },
    {
        "target": "sel",
        "category": "homonym",
        "senses": [
            {
                "sense_id": "sel_01",
                "label": "unit_biologis",
                "upos": "NOUN",
                "gloss": "satuan struktural dan fungsional terkecil penyusun tubuh makhluk hidup atau komponen listrik",
                "examples": [
                    "Siswa mengamati struktur sel tumbuhan di bawah mikroskop.",
                    "Sel darah merah berfungsi mengangkut oksigen ke seluruh tubuh.",
                ],
            },
            {
                "sense_id": "sel_02",
                "label": "ruang_tahanan",
                "upos": "NOUN",
                "gloss": "ruangan kecil tertutup di lembaga pemasyarakatan tempat menahan narapidana",
                "examples": [
                    "Petugas memeriksa kebersihan setiap sel tahanan pada pagi hari.",
                    "Terdakwa dipindahkan ke sel khusus selama masa pemeriksaan.",
                ],
            },
        ],
        "lexicon": {
            "sel_01": ["unit", "elemen"],
            "sel_02": ["bilik", "tahanan", "penjara"],
        },
        "hints": ["sel darah tumbuhan biologis mikroskop", "sel tahanan penjara narapidana bilik", "sel surya"],
    },
    {
        "target": "pos",
        "category": "homonym",
        "senses": [
            {
                "sense_id": "pos_01",
                "label": "layanan_surat",
                "upos": "NOUN",
                "gloss": "layanan pengiriman surat, paket, dan barang melalui kantor pengiriman resmi",
                "examples": [
                    "Dokumen asli dikirimkan menggunakan layanan pos tercatat.",
                    "Kantor pos pusat tetap ramai menjelang hari raya.",
                ],
            },
            {
                "sense_id": "pos_02",
                "label": "tempat_jaga",
                "upos": "NOUN",
                "gloss": "tempat penjagaan, titik pemeriksaan, stasiun pengamatan, atau anggaran jabatan",
                "examples": [
                    "Pendaki wajib melapor di pos perizinan sebelum mendaki gunung.",
                    "Pemerintah menambah alokasi dana pada pos pendidikan dan kesehatan.",
                ],
            },
        ],
        "lexicon": {
            "pos_01": ["kurir", "pengiriman"],
            "pos_02": ["gardu", "stasiun", "titik"],
        },
        "hints": ["kantor pos surat paket prangko", "pos jaga pendakian pengamatan anggaran", "pos polisi"],
    },
    {
        "target": "gelar",
        "category": "homonym",
        "senses": [
            {
                "sense_id": "gelar_01",
                "label": "sebutan_kehormatan",
                "upos": "NOUN",
                "gloss": "sebutan kehormatan, kebangsawanan, kejuaraan, atau kesarjanaan akademik",
                "examples": [
                    "Ia berhasil meraih gelar sarjana komputer dengan predikat pujian.",
                    "Atlet tersebut sukses mempertahankan gelar juara dunia tahun ini.",
                ],
            },
            {
                "sense_id": "gelar_02",
                "label": "mengadakan",
                "upos": "VERB",
                "gloss": "membentangkan tikar atau menyelenggarakan suatu acara dan kegiatan",
                "examples": [
                    "Universitas akan gelar festival budaya mahasiswa akhir pekan ini.",
                    "Warga gelar tikar di halaman masjid untuk pengajian bersama.",
                ],
            },
        ],
        "lexicon": {
            "gelar_01": ["titel", "predikat", "julukan"],
            "gelar_02": ["selenggarakan", "adakan", "bentang"],
        },
        "hints": ["gelar sarjana doktor juara pahlawan", "gelar acara festival pameran tikar", "meraih gelar"],
    },
    {
        "target": "pangkat",
        "category": "homonym",
        "senses": [
            {
                "sense_id": "pangkat_01",
                "label": "tingkatan_jabatan",
                "upos": "NOUN",
                "gloss": "tingkatan kedudukan dalam kepegawaian, kemiliteran, atau struktur organisasi",
                "examples": [
                    "Perwira tersebut menerima kenaikan pangkat atas pengabdiannya.",
                    "Setiap jenjang pangkat memiliki tanggung jawab dan wewenang berbeda.",
                ],
            },
            {
                "sense_id": "pangkat_02",
                "label": "eksponen",
                "upos": "NOUN",
                "gloss": "bilangan eksponen yang menyatakan perkalian berulang suatu bilangan dalam matematika",
                "examples": [
                    "Dua pangkat tiga menghasilkan nilai delapan.",
                    "Rumus luas persegi menggunakan bilangan pangkat dua.",
                ],
            },
        ],
        "lexicon": {
            "pangkat_01": ["jenjang", "golongan", "jabatan"],
            "pangkat_02": ["eksponen", "kuadrat"],
        },
        "hints": ["kenaikan pangkat militer perwira jabatan", "pangkat dua tiga matematika bilangan eksponen", "berpangkat"],
    },
    {
        "target": "derajat",
        "category": "homonym",
        "senses": [
            {
                "sense_id": "derajat_01",
                "label": "satuan_ukur",
                "upos": "NOUN",
                "gloss": "satuan ukuran suhu pada termometer atau besaran sudut pada lingkaran",
                "examples": [
                    "Suhu udara di dataran tinggi itu turun hingga sepuluh derajat celsius.",
                    "Sudut siku-siku memiliki besar tepat sembilan puluh derajat.",
                ],
            },
            {
                "sense_id": "derajat_02",
                "label": "martabat",
                "upos": "NOUN",
                "gloss": "tingkatan martabat, kedudukan sosial, atau tingkat kualitas suatu hal",
                "examples": [
                    "Pendidikan yang baik dapat mengangkat derajat kehidupan suatu bangsa.",
                    "Semua warga memiliki derajat yang setara di hadapan hukum.",
                ],
            },
        ],
        "lexicon": {
            "derajat_01": ["satuan", "skala"],
            "derajat_02": ["martabat", "harkat", "kedudukan", "taraf"],
        },
        "hints": ["derajat celsius suhu sudut lintang", "derajat manusia martabat sosial taraf", "sembilan puluh derajat"],
    },
    {
        "target": "tim",
        "category": "homonym",
        "senses": [
            {
                "sense_id": "tim_01",
                "label": "kelompok",
                "upos": "NOUN",
                "gloss": "kelompok orang yang bekerja sama dalam olahraga, penelitian, atau tugas tertentu",
                "examples": [
                    "Tim peneliti berhasil merampungkan uji coba lapangan lebih cepat.",
                    "Pelatih menyiapkan strategi baru untuk memperkuat pertahanan tim.",
                ],
            },
            {
                "sense_id": "tim_02",
                "label": "kukus_masak",
                "upos": "VERB",
                "gloss": "cara memasak makanan lembut seperti nasi atau ikan dengan mengukus dalam wadah tertutup",
                "examples": [
                    "Ibu memasak nasi tim ayam lunak untuk sarapan adik yang sedang sakit.",
                    "Hidangan ikan tim jahe disajikan hangat bersama kuah kaldu.",
                ],
            },
        ],
        "lexicon": {
            "tim_01": ["regu", "kelompok", "skuad"],
            "tim_02": ["kukus"],
        },
        "hints": ["tim sepak bola peneliti kerja regu", "nasi tim ikan tim kukus makanan", "anggota tim"],
    },
    {
        "target": "bekas",
        "category": "homonym",
        "senses": [
            {
                "sense_id": "bekas_01",
                "label": "jejak",
                "upos": "NOUN",
                "gloss": "tanda, jejak, atau sisa peninggalan dari sesuatu yang pernah ada atau terjadi",
                "examples": [
                    "Arkeolog meneliti bekas permukiman kuno di tepi sungai.",
                    "Bekas luka di lengannya perlahan mulai memudar.",
                ],
            },
            {
                "sense_id": "bekas_02",
                "label": "pernah_dipakai",
                "upos": "ADJ",
                "gloss": "sudah pernah dipakai sebelumnya atau pernah memegang jabatan tertentu",
                "examples": [
                    "Mahasiswa sering membeli buku kuliah bekas yang kondisinya masih layak.",
                    "Ia adalah bekas ketua himpunan mahasiswa dua periode lalu.",
                ],
            },
        ],
        "lexicon": {
            "bekas_01": ["jejak", "sisa", "peninggalan"],
            "bekas_02": ["mantan", "loakan", "seken"],
        },
        "hints": ["bekas luka jejak peninggalan situs", "barang bekas mobil bekas mantan pejabat", "ada bekas"],
    },
    {
        "target": "masa",
        "category": "homonym",
        "senses": [
            {
                "sense_id": "masa_01",
                "label": "zaman_waktu",
                "upos": "NOUN",
                "gloss": "jangka waktu tertentu, zaman, periode, atau era berlangsungnya suatu keadaan",
                "examples": [
                    "Kerajaan itu mencapai puncak kejayaan pada masa pemerintahan raja ketiga.",
                    "Masa berlaku paspor elektronik umumnya lima hingga sepuluh tahun.",
                ],
            },
            {
                "sense_id": "masa_02",
                "label": "ungkapan_heran",
                "upos": "PART",
                "gloss": "kata seru untuk menyatakan rasa heran, tidak percaya, atau sanggahan halus",
                "examples": [
                    "Masa kamu sudah lupa dengan janji pertemuan kita kemarin?",
                    "Masa iya pekerjaan sepanjang itu bisa selesai dalam sepuluh menit?",
                ],
            },
        ],
        "lexicon": {
            "masa_01": ["zaman", "era", "periode", "kurun"],
            "masa_02": ["mustahil", "mana mungkin"],
        },
        "hints": ["pada masa zaman periode pemerintahan", "masa sih masa iya tidak mungkin", "masa depan"],
    },
    {
        "target": "kala",
        "category": "homonym",
        "senses": [
            {
                "sense_id": "kala_01",
                "label": "waktu_ketika",
                "upos": "NOUN",
                "gloss": "waktu, masa, ketika, atau penanda saat terjadinya suatu peristiwa",
                "examples": [
                    "Kala hujan turun deras, para petani berteduh di saung sawah.",
                    "Pada zaman dahulu kala, jalur rempah sangat ramai dilalui kapal dagang.",
                ],
            },
            {
                "sense_id": "kala_02",
                "label": "kalajengking",
                "upos": "NOUN",
                "gloss": "hewan berbuku-buku berekor melengkung yang memiliki sengat berbisa",
                "examples": [
                    "Seekor kala kecil ditemukan bersembunyi di balik tumpukan kayu kering.",
                    "Sengatan kala hutan dapat menimbulkan rasa nyeri hebat.",
                ],
            },
        ],
        "lexicon": {
            "kala_01": ["waktu", "ketika", "saat", "masa"],
            "kala_02": ["kalajengking"],
        },
        "hints": ["pada kala waktu ketika zaman", "kala jengking sengat hewan berbisa", "tatkala kala itu"],
    },
    # ======================== 30 NEW POLYSEMES ========================
    {
        "target": "jalan",
        "category": "polysemy",
        "senses": [
            {
                "sense_id": "jalan_01",
                "label": "prasarana_lintasan",
                "upos": "NOUN",
                "gloss": "tempat atau prasarana lalu lintas yang dilalui orang dan kendaraan",
                "examples": [
                    "Pemerintah memperbaiki jalan desa yang rusak akibat banjir.",
                    "Lalu lintas di jalan utama kota sangat padat pada jam pulang kerja.",
                ],
            },
            {
                "sense_id": "jalan_02",
                "label": "cara_solusi",
                "upos": "NOUN",
                "gloss": "cara, upaya, metode, atau pemecahan untuk mencapai tujuan dan mengatasi masalah",
                "examples": [
                    "Musyawarah menjadi jalan terbaik untuk menyelesaikan perselisihan itu.",
                    "Tim peneliti mencari jalan keluar dari keterbatasan data latih.",
                ],
            },
        ],
        "lexicon": {
            "jalan_01": ["jalur", "lintasan", "akses", "ruas"],
            "jalan_02": ["cara", "solusi", "upaya", "metode"],
        },
        "hints": ["jalan raya tol desa kendaraan", "jalan keluar terbaik cara solusi upaya", "di jalan"],
    },
    {
        "target": "mata",
        "category": "polysemy",
        "senses": [
            {
                "sense_id": "mata_01",
                "label": "indera_penglihatan",
                "upos": "NOUN",
                "gloss": "organ tubuh pada wajah yang berfungsi sebagai indera penglihatan",
                "examples": [
                    "Membaca di ruangan redup dapat membuat mata cepat lelah.",
                    "Dokter memeriksa kondisi retina mata pasien dengan alat khusus.",
                ],
            },
            {
                "sense_id": "mata_02",
                "label": "bagian_pusat_bidang",
                "upos": "NOUN",
                "gloss": "bagian tengah, sisi tajam benda, sumber air, atau satuan bidang seperti mata pelajaran",
                "examples": [
                    "Desa pegunungan itu memiliki mata air jernih yang tidak pernah kering.",
                    "Matematika merupakan salah satu mata pelajaran wajib di sekolah.",
                ],
            },
        ],
        "lexicon": {
            "mata_01": ["penglihatan", "netra", "indera"],
            "mata_02": ["pusat", "sumber", "bidang"],
        },
        "hints": ["mata penglihatan kacamata dokter retina", "mata air mata pelajaran mata uang mata pisau", "dengan mata"],
    },
    {
        "target": "tangan",
        "category": "polysemy",
        "senses": [
            {
                "sense_id": "tangan_01",
                "label": "anggota_tubuh",
                "upos": "NOUN",
                "gloss": "anggota tubuh bagian atas dari siku hingga jari yang dipakai untuk memegang",
                "examples": [
                    "Biasakan mencuci tangan dengan sabun sebelum menyantap makanan.",
                    "Pelukis itu menggoreskan kuas dengan gerakan tangan yang mantap.",
                ],
            },
            {
                "sense_id": "tangan_02",
                "label": "kekuasaan_pengaruh",
                "upos": "NOUN",
                "gloss": "kekuasaan, kendali, campur tangan, atau perantara dalam suatu urusan",
                "examples": [
                    "Keputusan akhir proyek sepenuhnya berada di tangan pimpinan lembaga.",
                    "Produk tersebut dibeli langsung dari tangan pertama tanpa perantara.",
                ],
            },
        ],
        "lexicon": {
            "tangan_01": ["lengan"],
            "tangan_02": ["kendali", "kekuasaan", "wewenang"],
        },
        "hints": ["cuci tangan jari lengan kanan kiri", "di tangan penguasa campur tangan pertama", "dengan tangan"],
    },
    {
        "target": "hati",
        "category": "polysemy",
        "senses": [
            {
                "sense_id": "hati_01",
                "label": "organ_tubuh",
                "upos": "NOUN",
                "gloss": "organ bagian dalam tubuh berwarna merah tua yang berfungsi menyaring racun dan empedu",
                "examples": [
                    "Penyakit hepatitis menyerang fungsi organ hati manusia.",
                    "Dokter menyarankan pola makan sehat untuk menjaga kinerja hati.",
                ],
            },
            {
                "sense_id": "hati_02",
                "label": "perasaan_batin",
                "upos": "NOUN",
                "gloss": "pusat perasaan, batin, niat, atau suasana emosional seseorang",
                "examples": [
                    "Kebaikan hatinya membuat ia dihormati oleh seluruh tetangga.",
                    "Pesan perpisahan itu menyentuh hati semua hadirin.",
                ],
            },
        ],
        "lexicon": {
            "hati_01": ["liver", "hepar"],
            "hati_02": ["kalbu", "batin", "perasaan", "nurani"],
        },
        "hints": ["organ hati liver hepatitis medis", "dalam hati perasaan senang sedih tulus", "isi hati"],
    },
    {
        "target": "mulut",
        "category": "polysemy",
        "senses": [
            {
                "sense_id": "mulut_01",
                "label": "organ_wajah",
                "upos": "NOUN",
                "gloss": "rongga pada wajah manusia dan hewan tempat masuknya makanan serta keluarnya suara",
                "examples": [
                    "Menjaga kebersihan gigi dan mulut mencegah timbulnya sariawan.",
                    "Dokter meminta pasien membuka mulut saat pemeriksaan tenggorokan.",
                ],
            },
            {
                "sense_id": "mulut_02",
                "label": "bukaan_lubang",
                "upos": "NOUN",
                "gloss": "lubang, pintu masuk, atau bagian bukaan paling depan dari suatu tempat maupun benda",
                "examples": [
                    "Tim ekspedisi mendirikan tenda tidak jauh dari mulut gua.",
                    "Endapan lumpur menumpuk di sekitar mulut muara sungai.",
                ],
            },
        ],
        "lexicon": {
            "mulut_01": ["rongga"],
            "mulut_02": ["bukaan", "muara", "pintu", "lubang"],
        },
        "hints": ["rongga mulut gigi lidah bicara", "mulut gua gunung merapi sungai lubang", "dari mulut"],
    },
    {
        "target": "badan",
        "category": "polysemy",
        "senses": [
            {
                "sense_id": "badan_01",
                "label": "tubuh_fisik",
                "upos": "NOUN",
                "gloss": "keseluruhan jasmani manusia, hewan, atau rangka utama suatu kendaraan",
                "examples": [
                    "Istirahat cukup membantu memulihkan kebugaran badan setelah bekerja.",
                    "Berat badan ideal dapat dijaga dengan olahraga teratur.",
                ],
            },
            {
                "sense_id": "badan_02",
                "label": "lembaga_instansi",
                "upos": "NOUN",
                "gloss": "lembaga, instansi, atau organisasi resmi yang dibentuk untuk tugas tertentu",
                "examples": [
                    "Badan Meteorologi mengeluarkan peringatan dini cuaca ekstrem.",
                    "Setiap badan usaha wajib melaporkan pajak tahunan secara transparan.",
                ],
            },
        ],
        "lexicon": {
            "badan_01": ["tubuh", "jasmani", "raga"],
            "badan_02": ["lembaga", "instansi", "organisasi"],
        },
        "hints": ["berat badan tubuh kesehatan olahraga", "badan usaha lembaga pemerintah nasional", "anggota badan"],
    },
    {
        "target": "buah",
        "category": "polysemy",
        "senses": [
            {
                "sense_id": "buah_01",
                "label": "hasil_tanaman",
                "upos": "NOUN",
                "gloss": "bagian tumbuhan yang berkembang dari bunga dan biasanya berdaging serta dapat dimakan",
                "examples": [
                    "Konsumsi buah segar setiap hari baik untuk asupan vitamin.",
                    "Petani memanen buah mangga yang sudah masak di kebun.",
                ],
            },
            {
                "sense_id": "buah_02",
                "label": "hasil_karya",
                "upos": "NOUN",
                "gloss": "hasil dari suatu pemikiran, usaha, atau kata penggolong bilangan benda",
                "examples": [
                    "Kemenangan ini merupakan buah kerja keras seluruh anggota tim.",
                    "Ia membeli tiga buah buku catatan di toko alat tulis.",
                ],
            },
        ],
        "lexicon": {
            "buah_01": ["hasil panen"],
            "buah_02": ["hasil", "dampak", "karya"],
        },
        "hints": ["buah segar mangga apel vitamin pohon", "buah pikiran kerja keras tiga buah", "sebuah buah"],
    },
    {
        "target": "cabang",
        "category": "polysemy",
        "senses": [
            {
                "sense_id": "cabang_01",
                "label": "dahan_pohon",
                "upos": "NOUN",
                "gloss": "bagian batang pohon yang tumbuh menjulur ke samping dari batang utama",
                "examples": [
                    "Seekor burung membangun sarang di cabang pohon mangga.",
                    "Petugas memangkas cabang pohon yang menjuntai ke kabel listrik.",
                ],
            },
            {
                "sense_id": "cabang_02",
                "label": "unit_bidang",
                "upos": "NOUN",
                "gloss": "kantor perwakilan perusahaan atau bagian bidang ilmu dan perlombaan olahraga",
                "examples": [
                    "Bank tersebut membuka kantor cabang baru di kota kecamatan.",
                    "Indonesia mengirimkan atlet terbaik pada cabang olahraga bulu tangkis.",
                ],
            },
        ],
        "lexicon": {
            "cabang_01": ["dahan", "ranting"],
            "cabang_02": ["bidang", "divisi", "perwakilan", "bagian"],
        },
        "hints": ["cabang pohon dahan ranting burung", "cabang olahraga ilmu kantor cabang bank", "berbagai cabang"],
    },
    {
        "target": "bintang",
        "category": "polysemy",
        "senses": [
            {
                "sense_id": "bintang_01",
                "label": "benda_langit",
                "upos": "NOUN",
                "gloss": "benda langit raksasa berpijar yang memancarkan cahaya sendiri di angkasa",
                "examples": [
                    "Langit malam di desa tampak cerah bertaburan ribuan bintang.",
                    "Astronom mengamati gugus bintang jauh menggunakan teleskop optik.",
                ],
            },
            {
                "sense_id": "bintang_02",
                "label": "tokoh_unggulan",
                "upos": "NOUN",
                "gloss": "orang yang sangat terkenal, pemeran utama, atau pemain berprestasi menonjol",
                "examples": [
                    "Pemain bintang klub itu mencetak dua gol pada babak kedua.",
                    "Ia dikenal sebagai bintang film legendaris pada era sembilan puluhan.",
                ],
            },
        ],
        "lexicon": {
            "bintang_01": ["kartika", "benda langit"],
            "bintang_02": ["idola", "selebritas", "unggulan", "ikon"],
        },
        "hints": ["bintang langit astronomi galaksi cahaya", "bintang film pemain bintang olahraga terkenal", "sebuah bintang"],
    },
    {
        "target": "kunci",
        "category": "polysemy",
        "senses": [
            {
                "sense_id": "kunci_01",
                "label": "alat_pembuka",
                "upos": "NOUN",
                "gloss": "alat dari logam untuk membuka atau mengunci pintu, gembok, maupun kendaraan",
                "examples": [
                    "Ia mencari kunci rumah yang terjatuh di dekat pagar.",
                    "Teknisi menggunakan kunci pas untuk mengencangkan baut mesin.",
                ],
            },
            {
                "sense_id": "kunci_02",
                "label": "faktor_utama",
                "upos": "NOUN",
                "gloss": "faktor paling penting, penentu keberhasilan, atau petunjuk jawaban persoalan",
                "examples": [
                    "Disiplin dan kerja sama tim menjadi kunci keberhasilan proyek ini.",
                    "Guru membagikan kunci jawaban setelah seluruh siswa mengumpulkan ujian.",
                ],
            },
        ],
        "lexicon": {
            "kunci_01": ["anak kunci", "pembuka"],
            "kunci_02": ["penentu", "inti", "rahasia", "faktor"],
        },
        "hints": ["kunci pintu gembok mobil pas alat", "kunci keberhasilan jawaban kata kunci peran", "menjadi kunci"],
    },
    {
        "target": "pasar",
        "category": "polysemy",
        "senses": [
            {
                "sense_id": "pasar_01",
                "label": "tempat_dagang",
                "upos": "NOUN",
                "gloss": "tempat fisik berkumpulnya pedagang dan pembeli untuk bertransaksi barang sehari-hari",
                "examples": [
                    "Ibu pergi ke pasar tradisional pagi-pagi untuk membeli sayuran segar.",
                    "Pemerintah daerah merenovasi bangunan pasar agar lebih bersih dan tertata.",
                ],
            },
            {
                "sense_id": "pasar_02",
                "label": "pangsa_ekonomi",
                "upos": "NOUN",
                "gloss": "mekanisme penawaran dan permintaan ekonomi atau kelompok konsumen potensial",
                "examples": [
                    "Perusahaan teknologi itu memperluas pangsa pasar hingga ke Asia Tenggara.",
                    "Harga komoditas ekspor sangat dipengaruhi oleh dinamika pasar global.",
                ],
            },
        ],
        "lexicon": {
            "pasar_01": ["pekan", "bazar", "pusat belanja"],
            "pasar_02": ["pangsa", "permintaan", "konsumen"],
        },
        "hints": ["pasar tradisional pedagang pembeli sayur", "pasar global saham modal pangsa ekonomi", "di pasar"],
    },
    {
        "target": "sumber",
        "category": "polysemy",
        "senses": [
            {
                "sense_id": "sumber_01",
                "label": "mata_air",
                "upos": "NOUN",
                "gloss": "tempat keluarnya air dari dalam tanah atau cadangan bahan alam",
                "examples": [
                    "Warga desa menjaga kelestarian hutan di sekitar sumber mata air.",
                    "Sungai besar itu berhulu dari beberapa sumber air pegunungan.",
                ],
            },
            {
                "sense_id": "sumber_02",
                "label": "rujukan_asal",
                "upos": "NOUN",
                "gloss": "asal mula, rujukan informasi, referensi ilmiah, atau penyedia daya dan tenaga",
                "examples": [
                    "Jurnalis wajib memverifikasi berita dari sumber yang tepercaya.",
                    "Matahari merupakan sumber energi terbarukan terbesar di bumi.",
                ],
            },
        ],
        "lexicon": {
            "sumber_01": ["mata air", "hulu"],
            "sumber_02": ["rujukan", "asal", "referensi", "pangkal"],
        },
        "hints": ["sumber air mata air pegunungan sungai", "sumber informasi energi data daya rujukan", "menjadi sumber"],
    },
    {
        "target": "panas",
        "category": "polysemy",
        "senses": [
            {
                "sense_id": "panas_01",
                "label": "suhu_tinggi",
                "upos": "ADJ",
                "gloss": "memiliki suhu tinggi, hangat menyengat, atau memancarkan kalor fisik",
                "examples": [
                    "Cuaca siang ini terasa sangat panas sehingga jalanan tampak lengang.",
                    "Hati-hati menuangkan air panas ke dalam gelas kaca tipis.",
                ],
            },
            {
                "sense_id": "panas_02",
                "label": "tegang_membara",
                "upos": "ADJ",
                "gloss": "bersifat tegang, sengit, penuh emosi, atau ramai diperselisihkan",
                "examples": [
                    "Debat publik antarkandidat berlangsung cukup panas sejak awal sesi.",
                    "Persaingan panas di papan atas liga menarik perhatian jutaan penonton.",
                ],
            },
        ],
        "lexicon": {
            "panas_01": ["terik", "gerah", "hangat"],
            "panas_02": ["sengit", "tegang", "membara"],
        },
        "hints": ["suhu panas air panas matahari cuaca", "persaingan panas debat situasi emosi", "sangat panas"],
    },
    {
        "target": "dingin",
        "category": "polysemy",
        "senses": [
            {
                "sense_id": "dingin_01",
                "label": "suhu_rendah",
                "upos": "ADJ",
                "gloss": "memiliki suhu rendah, sejuk menggigil, atau tidak hangat secara fisik",
                "examples": [
                    "Udara malam di kawasan puncak gunung terasa sangat dingin.",
                    "Ia menyegarkan tenggorokan dengan segelas air dingin setelah berlari.",
                ],
            },
            {
                "sense_id": "dingin_02",
                "label": "acuh_tenang",
                "upos": "ADJ",
                "gloss": "bersikap kaku, kurang ramah, acuh tak acuh, atau tetap tenang tanpa emosi",
                "examples": [
                    "Sikapnya yang dingin membuat tamu baru merasa kurang nyaman.",
                    "Pemimpin perlu mengambil keputusan dengan kepala dingin saat krisis.",
                ],
            },
        ],
        "lexicon": {
            "dingin_01": ["sejuk", "beku"],
            "dingin_02": ["acuh", "kaku", "cuek", "tenang"],
        },
        "hints": ["udara dingin suhu es salju cuaca", "sikap dingin kepala dingin perang dingin", "terasa dingin"],
    },
    {
        "target": "keras",
        "category": "polysemy",
        "senses": [
            {
                "sense_id": "keras_01",
                "label": "padat_kokoh",
                "upos": "ADJ",
                "gloss": "padat, kuat, tidak lunak, dan tidak mudah retak atau berubah bentuk",
                "examples": [
                    "Berlian dikenal sebagai mineral alami paling keras di bumi.",
                    "Batu granit yang keras banyak dimanfaatkan sebagai bahan konstruksi.",
                ],
            },
            {
                "sense_id": "keras_02",
                "label": "tegas_nyaring",
                "upos": "ADJ",
                "gloss": "bersifat sungguh-sungguh, tegas, ketat, atau bersuara sangat nyaring",
                "examples": [
                    "Ia berlatih keras setiap hari demi lolos seleksi nasional.",
                    "Suara musik yang terlalu keras mengganggu ketenangan warga sekitar.",
                ],
            },
        ],
        "lexicon": {
            "keras_01": ["padat", "kokoh", "kaku"],
            "keras_02": ["giat", "tegas", "nyaring", "ketat"],
        },
        "hints": ["batu keras logam padat permukaan", "kerja keras suara keras aturan tegas", "sangat keras"],
    },
    {
        "target": "halus",
        "category": "polysemy",
        "senses": [
            {
                "sense_id": "halus_01",
                "label": "lembut_kecil",
                "upos": "ADJ",
                "gloss": "berpermukaan licin, lembut diraba, atau terdiri atas butiran yang sangat kecil",
                "examples": [
                    "Kain sutra itu terasa sangat halus saat menyentuh kulit.",
                    "Bumbu rempah ditumbuk hingga halus sebelum ditumis.",
                ],
            },
            {
                "sense_id": "halus_02",
                "label": "sopan_beradab",
                "upos": "ADJ",
                "gloss": "bersifat sopan, ramah, lembut tutur katanya, atau tidak kasar dalam bersikap",
                "examples": [
                    "Ia menolak tawaran tersebut dengan bahasa yang sangat halus.",
                    "Tutur kata yang halus mencerminkan budi pekerti yang baik.",
                ],
            },
        ],
        "lexicon": {
            "halus_01": ["lembut", "licin", "lumat"],
            "halus_02": ["sopan", "santun", "ramah"],
        },
        "hints": ["kain halus pasir tepung tekstur lembut", "bahasa halus sopan santun sindiran", "sangat halus"],
    },
    {
        "target": "terang",
        "category": "polysemy",
        "senses": [
            {
                "sense_id": "terang_01",
                "label": "bercahaya",
                "upos": "ADJ",
                "gloss": "penuh cahaya, cerah, bersinar jelas, dan tidak gelap",
                "examples": [
                    "Ruang belajar sebaiknya memiliki pencahayaan yang terang dan merata.",
                    "Bintang paling terang di langit malam itu mudah dilihat tanpa alat bantu.",
                ],
            },
            {
                "sense_id": "terang_02",
                "label": "jelas_nyata",
                "upos": "ADJ",
                "gloss": "nyata, tegas, terbuka, atau mudah dipahami maknanya",
                "examples": [
                    "Saksi memberikan keterangan secara terang di hadapan majelis hakim.",
                    "Penjelasan dosen membuat konsep rumit itu menjadi terang benderang.",
                ],
            },
        ],
        "lexicon": {
            "terang_01": ["cerah", "bercahaya", "silau"],
            "terang_02": ["jelas", "nyata", "gamblang", "tegas"],
        },
        "hints": ["lampu terang cahaya bintang cerah", "secara terang jelas nyata gamblang", "lebih terang"],
    },
    {
        "target": "gelap",
        "category": "polysemy",
        "senses": [
            {
                "sense_id": "gelap_01",
                "label": "tidak_bercahaya",
                "upos": "ADJ",
                "gloss": "tidak ada cahaya, kelam, suram, atau berwarna pekat mendekati hitam",
                "examples": [
                    "Lorong kampus menjadi gelap gulita saat aliran listrik padam.",
                    "Awan gelap menggantung di langit menandakan hujan segera turun.",
                ],
            },
            {
                "sense_id": "gelap_02",
                "label": "ilegal_rahasia",
                "upos": "ADJ",
                "gloss": "bersifat tidak resmi, melanggar hukum, tersembunyi, atau misterius",
                "examples": [
                    "Aparat membongkar praktik perdagangan senjata di pasar gelap.",
                    "Penumpang gelap itu berhasil diamankan petugas di pelabuhan.",
                ],
            },
        ],
        "lexicon": {
            "gelap_01": ["kelam", "pekat", "suram", "gulita"],
            "gelap_02": ["ilegal", "liar", "terlarang", "rahasia"],
        },
        "hints": ["langit gelap malam warna gelap cahaya", "pasar gelap penumpang gelap ilegal rahasia", "sangat gelap"],
    },
    {
        "target": "manis",
        "category": "polysemy",
        "senses": [
            {
                "sense_id": "manis_01",
                "label": "rasa_gula",
                "upos": "ADJ",
                "gloss": "memiliki cita rasa seperti gula, madu, atau buah yang sudah matang sempurna",
                "examples": [
                    "Buah semangka hasil panen musim ini terasa sangat manis dan segar.",
                    "Ia mengurangi konsumsi minuman manis demi menjaga kadar gula darah.",
                ],
            },
            {
                "sense_id": "manis_02",
                "label": "menarik_indah",
                "upos": "ADJ",
                "gloss": "elok dipandang, ramah senyumnya, atau menyenangkan dikenang",
                "examples": [
                    "Senyum manisnya membuat suasana pertemuan terasa lebih akrab.",
                    "Masa kuliah meninggalkan banyak kenangan manis bagi para alumni.",
                ],
            },
        ],
        "lexicon": {
            "manis_01": ["legit"],
            "manis_02": ["elok", "indah", "menawan", "ramah"],
        },
        "hints": ["rasa manis gula buah kue minuman", "senyum manis kenangan manis wajah indah", "sangat manis"],
    },
    {
        "target": "pahit",
        "category": "polysemy",
        "senses": [
            {
                "sense_id": "pahit_01",
                "label": "rasa_getir",
                "upos": "ADJ",
                "gloss": "berasa getir dan tidak manis seperti kopi pekat, jamu, atau pare",
                "examples": [
                    "Sebagian orang menyukai kopi hitam pahit tanpa tambahan gula.",
                    "Daun pepaya terasa pahit jika tidak diolah dengan teknik yang tepat.",
                ],
            },
            {
                "sense_id": "pahit_02",
                "label": "menyedihkan_berat",
                "upos": "ADJ",
                "gloss": "menyakitkan hati, menyedihkan, atau berat untuk diterima sebagai kenyataan",
                "examples": [
                    "Kegagalan di babak final menjadi pengalaman pahit bagi seluruh pemain.",
                    "Mereka harus menerima kenyataan pahit bahwa proyek tersebut dihentikan.",
                ],
            },
        ],
        "lexicon": {
            "pahit_01": ["getir", "kelat"],
            "pahit_02": ["pedih", "pilu", "getir", "menyedihkan"],
        },
        "hints": ["rasa pahit kopi jamu obat pare", "pengalaman pahit kenyataan pahit pilu", "terasa pahit"],
    },
    {
        "target": "matang",
        "category": "polysemy",
        "senses": [
            {
                "sense_id": "matang_01",
                "label": "siap_dimakan",
                "upos": "ADJ",
                "gloss": "sudah masak sempurna di pohon atau selesai dimasak hingga layak disantap",
                "examples": [
                    "Mangga yang sudah matang mengeluarkan aroma harum khas.",
                    "Pastikan daging ayam sudah benar-benar matang sebelum dihidangkan.",
                ],
            },
            {
                "sense_id": "matang_02",
                "label": "dewasa_terencana",
                "upos": "ADJ",
                "gloss": "bersifat dewasa secara emosional, mantap, atau dipersiapkan secara menyeluruh",
                "examples": [
                    "Keputusan besar sebaiknya diambil melalui pertimbangan yang matang.",
                    "Persiapan matang membantu tim menghadapi ujian dengan percaya diri.",
                ],
            },
        ],
        "lexicon": {
            "matang_01": ["masak", "ranum"],
            "matang_02": ["dewasa", "mantap", "terencana"],
        },
        "hints": ["buah matang dimasak masak sempurna", "persiapan matang rencana dewasa pemikiran", "sudah matang"],
    },
    {
        "target": "hangat",
        "category": "polysemy",
        "senses": [
            {
                "sense_id": "hangat_01",
                "label": "agak_panas",
                "upos": "ADJ",
                "gloss": "bersuhu agak panas dan nyaman bagi tubuh, tidak dingin maupun mendidih",
                "examples": [
                    "Secangkir teh hangat sangat nikmat diminum saat cuaca hujan.",
                    "Mandi air hangat membantu meredakan ketegangan otot setelah berolahraga.",
                ],
            },
            {
                "sense_id": "hangat_02",
                "label": "akrab_ramai",
                "upos": "ADJ",
                "gloss": "bersifat ramah, penuh keakraban, atau sedang ramai diperbincangkan publik",
                "examples": [
                    "Tamu delegasi disambut dengan suasana yang sangat hangat.",
                    "Kebijakan pendidikan baru itu menjadi topik hangat di media sosial.",
                ],
            },
        ],
        "lexicon": {
            "hangat_01": ["suam", "panas"],
            "hangat_02": ["akrab", "ramah", "aktual", "ramai"],
        },
        "hints": ["air hangat teh suhu iklim cuaca", "sambutan hangat suasana akrab topik hangat", "tetap hangat"],
    },
    {
        "target": "cair",
        "category": "polysemy",
        "senses": [
            {
                "sense_id": "cair_01",
                "label": "berwujud_air",
                "upos": "ADJ",
                "gloss": "bersifat seperti air, dapat mengalir, tidak padat dan tidak berbentuk gas",
                "examples": [
                    "Air berada dalam wujud cair pada suhu ruangan normal.",
                    "Pupuk organik cair lebih mudah diserap oleh akar tanaman.",
                ],
            },
            {
                "sense_id": "cair_02",
                "label": "terbayar_akrab",
                "upos": "ADJ",
                "gloss": "telah dibayarkan untuk dana atau berubah menjadi santai dan akrab untuk suasana",
                "examples": [
                    "Dana bantuan beasiswa mahasiswa akhirnya cair pada awal bulan.",
                    "Candaan ringan membuat suasana rapat yang tegang menjadi lebih cair.",
                ],
            },
        ],
        "lexicon": {
            "cair_01": ["encer", "lumer", "leleh"],
            "cair_02": ["terealisasi", "santai", "akrab"],
        },
        "hints": ["zat cair benda cair pupuk logam cair", "dana cair bantuan suasana rapat cair", "berbentuk cair"],
    },
    {
        "target": "beku",
        "category": "polysemy",
        "senses": [
            {
                "sense_id": "beku_01",
                "label": "padat_es",
                "upos": "ADJ",
                "gloss": "berubah menjadi keras atau padat seperti es akibat suhu sangat rendah",
                "examples": [
                    "Permukaan danau di negara empat musim menjadi beku saat musim dingin.",
                    "Makanan beku perlu disimpan pada suhu di bawah nol derajat.",
                ],
            },
            {
                "sense_id": "beku_02",
                "label": "terhenti_kaku",
                "upos": "ADJ",
                "gloss": "terhenti sementara, tidak aktif, atau tidak mengalami perkembangan",
                "examples": [
                    "Hubungan diplomatik kedua negara sempat beku selama beberapa tahun.",
                    "Rekening yang dicurigai melanggar aturan berada dalam status beku.",
                ],
            },
        ],
        "lexicon": {
            "beku_01": ["padat", "membeku", "dingin"],
            "beku_02": ["terhenti", "mandek", "nonaktif", "kaku"],
        },
        "hints": ["es beku titik beku batuan beku makanan", "hubungan beku status beku terhenti kaku", "menjadi beku"],
    },
    {
        "target": "jatuh",
        "category": "polysemy",
        "senses": [
            {
                "sense_id": "jatuh_01",
                "label": "meluncur_ke_bawah",
                "upos": "VERB",
                "gloss": "terlepas dan bergerak turun cepat ke bawah karena gaya gravitasi",
                "examples": [
                    "Buah kelapa yang sudah tua jatuh ke tanah saat angin bertiup.",
                    "Ia hampir jatuh karena lantai lorong masih licin setelah dipel.",
                ],
            },
            {
                "sense_id": "jatuh_02",
                "label": "merosot_bertepatan",
                "upos": "VERB",
                "gloss": "mengalami penurunan drastis, tumbang kekuasaan, atau bertepatan pada waktu tertentu",
                "examples": [
                    "Nilai tukar mata uang sempat jatuh akibat gejolak ekonomi global.",
                    "Hari libur nasional tahun ini jatuh pada hari Kamis.",
                ],
            },
        ],
        "lexicon": {
            "jatuh_01": ["terjatuh", "roboh", "meluncur"],
            "jatuh_02": ["merosot", "tumbang", "bertepatan"],
        },
        "hints": ["jatuh ke tanah pesawat terjatuh pohon", "jatuh tempo jatuh pada hari harga jatuh", "telah jatuh"],
    },
    {
        "target": "naik",
        "category": "polysemy",
        "senses": [
            {
                "sense_id": "naik_01",
                "label": "bergerak_ke_atas",
                "upos": "VERB",
                "gloss": "bergerak menuju tempat yang lebih tinggi atau menumpangi suatu kendaraan",
                "examples": [
                    "Para pendaki mulai naik menuju puncak gunung sejak dini hari.",
                    "Ia memilih naik kereta komuter untuk menghindari kemacetan jalan.",
                ],
            },
            {
                "sense_id": "naik_02",
                "label": "meningkat",
                "upos": "VERB",
                "gloss": "bertambah tinggi jumlah, harga, suhu, peringkat, atau jenjang jabatannya",
                "examples": [
                    "Harga kebutuhan pokok cenderung naik menjelang hari raya.",
                    "Prestasi akademik siswa tersebut terus naik setiap semester.",
                ],
            },
        ],
        "lexicon": {
            "naik_01": ["mendaki", "memanjat", "menumpangi"],
            "naik_02": ["meningkat", "melonjak", "bertambah"],
        },
        "hints": ["naik gunung tangga kereta pesawat", "harga naik pangkat kelas suhu meningkat", "terus naik"],
    },
    {
        "target": "turun",
        "category": "polysemy",
        "senses": [
            {
                "sense_id": "turun_01",
                "label": "bergerak_ke_bawah",
                "upos": "VERB",
                "gloss": "bergerak dari tempat tinggi ke rendah, keluar dari kendaraan, atau jatuh dari langit",
                "examples": [
                    "Penumpang diminta turun secara tertib di stasiun akhir.",
                    "Hujan deras mulai turun membasahi seluruh kota sejak sore.",
                ],
            },
            {
                "sense_id": "turun_02",
                "label": "berkurang_merosot",
                "upos": "VERB",
                "gloss": "berkurang jumlah, harga, kualitas, atau melemah intensitasnya",
                "examples": [
                    "Angka inflasi tahunan dilaporkan turun dibandingkan kuartal sebelumnya.",
                    "Minat baca di kalangan remaja jangan sampai turun.",
                ],
            },
        ],
        "lexicon": {
            "turun_01": ["meluncur", "keluar", "jatuh"],
            "turun_02": ["menurun", "merosot", "menyusut", "berkurang"],
        },
        "hints": ["turun gunung tangga hujan penumpang", "harga turun angka inflasi menurun jabatan", "mulai turun"],
    },
    {
        "target": "pecah",
        "category": "polysemy",
        "senses": [
            {
                "sense_id": "pecah_01",
                "label": "terbelah_fisik",
                "upos": "VERB",
                "gloss": "terbelah atau hancur menjadi beberapa kepingan akibat benturan atau tekanan",
                "examples": [
                    "Gelas kaca itu pecah berkeping-keping setelah tersenggol dari meja.",
                    "Ban depan kendaraan pecah saat melintas di jalan berlubang.",
                ],
            },
            {
                "sense_id": "pecah_02",
                "label": "meletus_terbagi",
                "upos": "VERB",
                "gloss": "meletus secara tiba-tiba seperti konflik, terpecah persatuannya, atau terlampaui rekornya",
                "examples": [
                    "Perang besar pecah di kawasan tersebut pada awal abad kedua puluh.",
                    "Konsentrasi belajarnya pecah akibat suara bising dari luar ruangan.",
                ],
            },
        ],
        "lexicon": {
            "pecah_01": ["retak", "hancur", "belah"],
            "pecah_02": ["meletus", "terbagi", "buyar", "terbelah"],
        },
        "hints": ["gelas pecah kaca ban telur terbelah", "perang pecah kerusuhan rekor konsentrasi", "akhirnya pecah"],
    },
    {
        "target": "putus",
        "category": "polysemy",
        "senses": [
            {
                "sense_id": "putus_01",
                "label": "terpotong_fisik",
                "upos": "VERB",
                "gloss": "terpotong, terlepas, atau tidak bersambung lagi secara fisik seperti tali dan jembatan",
                "examples": [
                    "Tali layang-layang itu putus tertiup angin kencang.",
                    "Jembatan penghubung antardesa putus diterjang banjir bandang.",
                ],
            },
            {
                "sense_id": "putus_02",
                "label": "berakhir_terhenti",
                "upos": "VERB",
                "gloss": "berakhir atau terhenti untuk hubungan, komunikasi, pendidikan, maupun harapan",
                "examples": [
                    "Komunikasi radio sempat putus saat kapal memasuki wilayah badai.",
                    "Program beasiswa membantu menekan angka anak putus sekolah.",
                ],
            },
        ],
        "lexicon": {
            "putus_01": ["terpotong", "terlepas", "patah"],
            "putus_02": ["terhenti", "berakhir", "terputus"],
        },
        "hints": ["tali putus jembatan kabel terpotong", "putus sekolah komunikasi hubungan asa", "sempat putus"],
    },
    {
        "target": "virus",
        "category": "polysemy",
        "senses": [
            {
                "sense_id": "virus_01",
                "label": "patogen_biologis",
                "upos": "NOUN",
                "gloss": "mikroorganisme sangat kecil yang menginfeksi sel hidup dan menyebabkan penyakit",
                "examples": [
                    "Vaksinasi membantu tubuh membentuk kekebalan terhadap infeksi virus.",
                    "Peneliti biologi mempelajari mutasi virus influenza di laboratorium.",
                ],
            },
            {
                "sense_id": "virus_02",
                "label": "program_perusak",
                "upos": "NOUN",
                "gloss": "program perangkat lunak berbahaya yang menyebar dan merusak sistem atau data komputer",
                "examples": [
                    "Perangkat lunak antivirus mampu mendeteksi virus komputer sejak dini.",
                    "Jangan membuka lampiran surel mencurigakan karena dapat membawa virus.",
                ],
            },
        ],
        "lexicon": {
            "virus_01": ["patogen", "kuman", "mikroba"],
            "virus_02": ["malware", "trojan"],
        },
        "hints": ["virus penyakit infeksi vaksin biologi", "virus komputer perangkat lunak malware sistem", "penyebaran virus"],
    },
]


def main() -> None:
    senses_path = Path("research/dataset/wsd/senses.jsonl")
    lexicon_path = Path("research/dataset/lexicon_seed.json")
    hints_path = Path("research/dataset/sense_search_hints_100.json")

    existing_rows = [
        json.loads(line)
        for line in senses_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    existing_targets = {r["target"] for r in existing_rows}

    lex_doc = json.loads(lexicon_path.read_text(encoding="utf-8"))
    lex_map: Dict[str, Dict[str, List[str]]] = lex_doc["lexicon"]

    # Validate new words
    assert len(NEW_WORDS) == 70, f"Expected 70 new words, got {len(NEW_WORDS)}"
    new_targets = [w["target"] for w in NEW_WORDS]
    assert len(new_targets) == len(set(new_targets)), "Duplicate targets in NEW_WORDS!"
    overlap = existing_targets.intersection(new_targets)
    assert not overlap, f"Overlap with existing targets: {overlap}"

    added = 0
    hints_extra: Dict[str, List[str]] = {}
    for item in NEW_WORDS:
        target = item["target"]
        senses_row = {
            "target": target,
            "category": item["category"],
            "senses": item["senses"],
        }
        # Validate schema
        assert len(senses_row["senses"]) >= 2
        for s in senses_row["senses"]:
            assert s["sense_id"].startswith(f"{target}_")
            assert len(s["examples"]) >= 2
        existing_rows.append(senses_row)
        lex_map[target] = item["lexicon"]
        hints_extra[target] = item["hints"]
        added += 1

    # Write updated senses.jsonl
    senses_path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in existing_rows) + "\n",
        encoding="utf-8",
    )

    # Write updated lexicon_seed.json
    lex_doc["version"] = "0.3"
    lex_doc["notes"] = (
        "Seed synonym lexicon aligned with research/dataset/wsd/senses.jsonl "
        "(100 target words: 60 homonyms + 40 polysemes, sense_id format word_01/word_02)."
    )
    lex_doc["lexicon"] = lex_map
    lexicon_path.write_text(json.dumps(lex_doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # Write search hints for the 70 new words
    hints_path.write_text(json.dumps(hints_extra, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    n_hom = sum(1 for r in existing_rows if r["category"] == "homonym")
    n_pol = sum(1 for r in existing_rows if r["category"] == "polysemy")
    print(f"[OK] Expanded inventory: {len(existing_rows)} total words ({n_hom} homonyms, {n_pol} polysemes).")
    print(f"     Added {added} words -> {senses_path}, {lexicon_path}, {hints_path}")


if __name__ == "__main__":
    main()
