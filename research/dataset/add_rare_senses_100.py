"""Add curated rare-sense sentences so all 100 words (200 senses) have >=3 items each.

Transparently tagged with `source: "authored_rare_sense"` and `annotators: ["A_LLM"]`,
matching the 30-word baseline protocol documented in DATASHEET.md.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from datetime import date
import json
from pathlib import Path
import sys
from typing import Dict, List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from nlp_engine.preprocessing.tokenizer import tokenize_words

SENSES_PATH = Path("research/dataset/wsd/senses.jsonl")
RAW_PATH = Path("research/dataset/raw/bertual_corpus_raw.jsonl")
WSD_CLEAN_PATH = Path("research/dataset/wsd/bertual_wsd_silver.jsonl")
WSD_ALL_PATH = Path("research/dataset/wsd/bertual_wsd_silver_all.jsonl")
LS_CLEAN_PATH = Path("research/dataset/ls/bertual_ls_silver.jsonl")
STATS_PATH = Path("research/dataset/wsd/silver_stats.json")

# (target, sense_id, sentence, single_word_substitutes)
CURATED_RARE: List[Tuple[str, str, str, List[str]]] = [
    # tawar_02
    ("tawar", "tawar_02", "Pembeli di pasar tradisional sering tawar harga sayuran sebelum menyepakati transaksi.", ["runding"]),
    ("tawar", "tawar_02", "Jangan tawar terlalu jauh di bawah harga pokok agar pedagang tidak merugi.", ["runding"]),
    # pacar_01
    ("pacar", "pacar_01", "Ia memperkenalkan pacar barunya kepada orang tua pada acara makan malam keluarga.", ["kekasih", "pasangan"]),
    ("pacar", "pacar_01", "Setelah lulus kuliah, mereka berencana menikah dengan pacar masing-masing.", ["kekasih", "pasangan"]),
    # dara_01 & dara_02
    ("dara", "dara_01", "Para dara di kampung itu mengenakan kebaya tradisional saat menyambut tamu kehormatan.", ["gadis", "pemudi"]),
    ("dara", "dara_01", "Sosok dara muda tersebut dikenal pandai memainkan alat musik tradisional.", ["gadis", "perawan"]),
    ("dara", "dara_01", "Tarian penyambutan dibawakan oleh enam orang dara yang berlatih sejak pagi.", ["gadis", "pemudi"]),
    ("dara", "dara_02", "Kawanan burung dara hinggap di atap balai kota setiap sore menjelang senja.", ["merpati"]),
    ("dara", "dara_02", "Peternak melatih burung dara pos agar mampu kembali ke kandangnya dari jarak jauh.", ["merpati"]),
    # baku_02
    ("baku", "baku_02", "Kedua kelompok pemuda sempat terlibat baku hantam sebelum petugas keamanan melerai.", ["saling"]),
    ("baku", "baku_02", "Aparat gabungan terlibat baku tembak singkat dengan gerombolan bersenjata di perbatasan.", ["saling"]),
    # kembang_02
    ("kembang", "kembang_02", "Pemantauan tumbuh kembang balita dilakukan secara rutin setiap bulan di posyandu.", ["tumbuh", "berkembang"]),
    ("kembang", "kembang_02", "Adonan roti itu akan kembang sempurna setelah didiamkan di ruangan hangat.", ["mekar", "mengembang"]),
    ("kembang", "kembang_02", "Klinik anak menyediakan layanan konsultasi tumbuh kembang bagi orang tua muda.", ["berkembang"]),
    # seri_02
    ("seri", "seri_02", "Pertandingan sepak bola antaruniversitas itu berakhir seri dengan skor satu sama.", ["imbang", "draw"]),
    ("seri", "seri_02", "Kedua tim bermain sangat disiplin sehingga kedudukan tetap seri hingga peluit akhir.", ["imbang", "draw"]),
    ("seri", "seri_02", "Hasil seri di kandang lawan sudah cukup membawa klub tersebut lolos ke semifinal.", ["imbang", "draw"]),
    # kapal_02
    ("kapal", "kapal_02", "Telapak tangannya dipenuhi kapal keras karena bertahun-tahun bekerja memanggul kayu.", ["kalus", "belulang"]),
    ("kapal", "kapal_02", "Sepatu kerja yang terlalu sempit sering menimbulkan kapal pada bagian tumit kaki.", ["kalus"]),
    ("kapal", "kapal_02", "Dokter kulit menyarankan pelembap khusus untuk melunakkan kapal di telapak kaki.", ["kalus"]),
    # peluru_02
    ("peluru", "peluru_02", "Atlet nasional itu meraih medali emas pada nomor tolak peluru putra.", ["bola"]),
    ("peluru", "peluru_02", "Latihan kekuatan otot bahu sangat dibutuhkan oleh atlet cabang tolak peluru.", ["bola"]),
    # perak_02
    ("perak", "perak_02", "Harga sepotong tempe goreng di kantin sekolah hanya seribu perak saja.", ["rupiah"]),
    ("perak", "perak_02", "Ia masih menyimpan uang receh lima ratus perak di dalam dompet kecilnya.", ["rupiah"]),
    ("perak", "perak_02", "Biaya parkir sepeda motor di pasar itu cuma dua ribu perak per kunjungan.", ["rupiah"]),
    # pinang_02
    ("pinang", "pinang_02", "Keluarga besar pihak pria datang ke rumah untuk pinang putri sulung mereka.", ["lamar", "meminang"]),
    ("pinang", "pinang_02", "Klub besar Eropa dikabarkan siap pinang penyerang muda berbakat tersebut musim depan.", ["ajak", "rekrut"]),
    ("pinang", "pinang_02", "Perusahaan teknologi itu ingin pinang peneliti kecerdasan buatan dari kampus ternama.", ["rekrut", "ajak"]),
    # sari_02
    ("sari", "sari_02", "Para penari mengenakan kain sari sutra berwarna merah cerah pada festival budaya India.", ["busana"]),
    ("sari", "sari_02", "Busana sari tradisional dengan sulaman benang emas tampak anggun dikenakan pengantin.", ["busana"]),
    ("sari", "sari_02", "Toko tekstil di kawasan pasar baru menjual aneka kain sari impor berkualitas tinggi.", ["busana"]),
    # kaca_02
    ("kaca", "kaca_02", "Penjelasan mengenai peristiwa sejarah itu dapat dibaca pada kaca kedua puluh buku tersebut.", ["halaman", "muka"]),
    ("kaca", "kaca_02", "Pembaca diminta membuka kaca terakhir naskah untuk memeriksa daftar rujukan lengkap.", ["halaman", "muka"]),
    ("kaca", "kaca_02", "Kutipan penting dari tokoh sastra itu tercantum tepat di bagian atas kaca lima.", ["halaman", "muka"]),
    # ban_02
    ("ban", "ban_02", "Bek tengah senior itu mengenakan ban kapten berwarna kuning di lengan kirinya.", ["pita", "sabuk"]),
    ("ban", "ban_02", "Seluruh koper penumpang bergerak otomatis di atas ban berjalan menuju ruang pengambilan.", ["sabuk"]),
    # gas_02
    ("gas", "gas_02", "Pengemudi menginjak pedal gas secara perlahan saat mobil mulai menaiki tanjakan curam.", ["akselerator"]),
    ("gas", "gas_02", "Pengendara dilarang menarik tuas gas secara mendadak ketika jalanan licin akibat hujan.", ["akselerator"]),
    # aki_02
    ("aki", "aki_02", "Anak-anak kampung senang mendengarkan dongeng masa lalu dari seorang aki yang ramah.", ["kakek", "eyang"]),
    ("aki", "aki_02", "Aki itu masih sehat dan rutin menyiram kebun sayurnya setiap pagi.", ["kakek", "eyang"]),
    ("aki", "aki_02", "Warga desa menghormati sang aki sebagai sesepuh yang memahami adat setempat.", ["kakek", "datuk"]),
    # titik_02
    ("titik", "titik_02", "Para pejuang mempertahankan kota itu hingga titik darah penghabisan.", ["tetes"]),
    ("titik", "titik_02", "Titik embun pagi berkilauan di ujung dedaunan hijau setelah malam yang dingin.", ["tetes", "butir"]),
    ("titik", "titik_02", "Titik hujan pertama mulai jatuh membasahi halaman sekolah menjelang sore.", ["tetes", "rintik"]),
    # dalam_01
    ("dalam", "dalam_01", "Palung laut di timur nusantara itu sangat dalam sehingga sulit dijelajahi penyelam.", ["curam", "mendalam"]),
    ("dalam", "dalam_01", "Peneliti melakukan analisis yang dalam terhadap perubahan iklim di wilayah tropis.", ["mendalam"]),
    ("dalam", "dalam_01", "Sumur tua di belakang rumah itu cukup dalam dan airnya tetap jernih saat kemarau.", ["curam"]),
    # sampai_01
    ("sampai", "sampai_01", "Kereta eksekutif dari Surabaya akhirnya sampai di stasiun tujuan tepat pukul tujuh.", ["tiba", "datang"]),
    ("sampai", "sampai_01", "Paket buku pesanan mahasiswa sudah sampai ke alamat asrama kemarin siang.", ["tiba", "datang"]),
    ("sampai", "sampai_01", "Rombongan pendaki berhasil sampai di puncak gunung sebelum matahari terbit.", ["tiba", "mencapai"]),
    # lewat_01
    ("lewat", "lewat_01", "Banyak truk pengangkut barang lewat di jalan lingkar kota pada malam hari.", ["melintas"]),
    ("lewat", "lewat_01", "Batas waktu pengumpulan laporan praktikum sudah lewat dua hari yang lalu.", ["berlalu", "melampaui"]),
    ("lewat", "lewat_01", "Kereta barang baru saja lewat di perlintasan dekat stasiun lama.", ["melintas"]),
    # bangun_01
    ("bangun", "bangun_01", "Setiap hari ia selalu bangun sebelum fajar untuk menyiapkan bahan kuliah.", ["terjaga"]),
    ("bangun", "bangun_01", "Pemain sayap itu segera bangun setelah terjatuh akibat benturan di kotak penalti.", ["bangkit"]),
    ("bangun", "bangun_01", "Adik sulit bangun pagi jika tidur terlalu larut pada malam sebelumnya.", ["terjaga"]),
    # sel_02
    ("sel", "sel_02", "Petugas memeriksa keamanan setiap sel tahanan di lembaga pemasyarakatan setiap malam.", ["bilik", "penjara"]),
    ("sel", "sel_02", "Terdakwa kasus korupsi itu ditempatkan di sel khusus selama proses persidangan.", ["bilik", "tahanan"]),
    ("sel", "sel_02", "Kapasitas ruang sel penjara tersebut diperluas agar memenuhi standar kemanusiaan.", ["bilik", "tahanan"]),
    # gelar_02
    ("gelar", "gelar_02", "Universitas akan gelar pameran inovasi teknologi mahasiswa pada akhir bulan ini.", ["selenggarakan", "adakan"]),
    ("gelar", "gelar_02", "Warga bergotong royong gelar tikar di halaman masjid untuk pengajian akbar.", ["bentang"]),
    ("gelar", "gelar_02", "Panitia daerah siap gelar festival kuliner nusantara selama tiga hari berturut-turut.", ["adakan", "selenggarakan"]),
    # tim_02
    ("tim", "tim_02", "Ibu memasak nasi tim ayam lunak untuk sarapan adik yang baru sembuh dari demam.", ["kukus"]),
    ("tim", "tim_02", "Hidangan ikan tim jahe hangat sangat cocok disantap saat cuaca hujan.", ["kukus"]),
    # masa_02
    ("masa", "masa_02", "Masa kamu sudah lupa dengan jadwal rapat penting yang kita sepakati kemarin?", ["mustahil"]),
    ("masa", "masa_02", "Masa iya pekerjaan serumit itu bisa diselesaikan seorang diri dalam lima menit?", ["mustahil"]),
    ("masa", "masa_02", "Masa tidak ada satu pun peserta yang membawa salinan dokumen pendaftaran?", ["mustahil"]),
    # kala_02
    ("kala", "kala_02", "Seekor kala hitam ditemukan bersembunyi di bawah tumpukan kayu kering di gudang.", ["kalajengking"]),
    ("kala", "kala_02", "Sengatan kala gurun dapat menyebabkan rasa nyeri hebat pada bagian yang terkena.", ["kalajengking"]),
    ("kala", "kala_02", "Pendaki dianjurkan memeriksa sepatu sebelum dipakai agar terhindar dari sengatan kala.", ["kalajengking"]),
    # jalan_02
    ("jalan", "jalan_02", "Musyawarah mufakat merupakan jalan terbaik untuk menyelesaikan perbedaan pendapat.", ["cara", "solusi", "upaya"]),
    ("jalan", "jalan_02", "Para peneliti terus mencari jalan keluar dari keterbatasan data latih bahasa daerah.", ["solusi", "cara"]),
    ("jalan", "jalan_02", "Kerja keras dan ketekunan membuka jalan menuju keberhasilan di masa depan.", ["cara", "peluang"]),
    # mulut_02
    ("mulut", "mulut_02", "Tim penjelajah mendirikan tenda tidak jauh dari mulut gua di lereng kapur.", ["bukaan", "pintu", "lubang"]),
    ("mulut", "mulut_02", "Endapan sedimen menumpuk di sekitar mulut sungai menjelang muara laut.", ["muara", "bukaan"]),
    ("mulut", "mulut_02", "Petugas memasang pembatas pengaman di tepi mulut sumur tua tersebut.", ["lubang", "bukaan"]),
    # buah_02
    ("buah", "buah_02", "Keberhasilan riset ini merupakan buah kerja keras seluruh anggota laboratorium.", ["hasil", "dampak"]),
    ("buah", "buah_02", "Buku tersebut adalah buah pemikiran panjang sang penulis selama sepuluh tahun.", ["hasil", "karya"]),
    ("buah", "buah_02", "Kemenangan tim nasional menjadi buah manis dari latihan disiplin sepanjang musim.", ["hasil"]),
    # cabang_01
    ("cabang", "cabang_01", "Seekor burung kutilang membuat sarang kecil di cabang pohon mangga belakang rumah.", ["dahan", "ranting"]),
    ("cabang", "cabang_01", "Petugas taman memangkas cabang pohon tua yang menjuntai ke arah jalan raya.", ["dahan", "ranting"]),
    # panas_02
    ("panas", "panas_02", "Debat terbuka antarkandidat berlangsung cukup panas sejak sesi pertama dimulai.", ["sengit", "tegang"]),
    ("panas", "panas_02", "Persaingan panas di papan atas klasemen membuat setiap laga terasa seperti final.", ["sengit", "ketat"]),
    ("panas", "panas_02", "Suasana rapat sempat memanas namun akhirnya reda setelah jeda istirahat singkat.", ["tegang"]),
    # manis_02
    ("manis", "manis_02", "Senyum manisnya membuat para tamu merasa disambut dengan sangat ramah.", ["elok", "indah", "menawan"]),
    ("manis", "manis_02", "Masa pengabdian di desa meninggalkan banyak kenangan manis bagi mahasiswa.", ["indah", "menyenangkan"]),
    ("manis", "manis_02", "Jangan mudah percaya pada janji manis tanpa bukti kerja yang nyata.", ["indah"]),
    # pahit_02
    ("pahit", "pahit_02", "Kekalahan tipis pada menit terakhir menjadi pengalaman pahit bagi seluruh pemain.", ["pedih", "pilu", "getir"]),
    ("pahit", "pahit_02", "Mereka terpaksa menerima kenyataan pahit bahwa proyek jembatan itu ditunda.", ["pedih", "getir"]),
    # hangat_02
    ("hangat", "hangat_02", "Delegasi tamu disambut dengan suasana hangat dan penuh keakraban oleh tuan rumah.", ["akrab", "ramah"]),
    ("hangat", "hangat_02", "Kebijakan transportasi baru itu menjadi perbincangan hangat di kalangan warga kota.", ["ramai", "aktual"]),
    # cair_02
    ("cair", "cair_02", "Dana bantuan beasiswa mahasiswa akhirnya cair ke rekening penerima minggu ini.", ["terealisasi", "dibayarkan"]),
    ("cair", "cair_02", "Candaan ringan moderator membuat suasana diskusi yang semula kaku menjadi lebih cair.", ["santai", "akrab"]),
    ("cair", "cair_02", "Pemerintah memastikan anggaran perbaikan sekolah segera cair sebelum semester baru.", ["terealisasi"]),
    # beku_02
    ("beku", "beku_02", "Rekening yang terindikasi pelanggaran hukum masih berada dalam status beku.", ["nonaktif", "terhenti"]),
    ("beku", "beku_02", "Hubungan diplomatik kedua negara sempat beku selama beberapa tahun akibat konflik.", ["terhenti", "kaku"]),
    # putus_01
    ("putus", "putus_01", "Tali layang-layang itu putus seketika saat tertiup angin kencang di lapangan.", ["terpotong", "terlepas"]),
    ("putus", "putus_01", "Jembatan gantung antardesa putus diterjang arus banjir bandang semalam.", ["patah", "terputus"]),
    ("putus", "putus_01", "Kabel listrik yang putus akibat pohon tumbang segera diperbaiki petugas teknis.", ["terpotong", "terputus"]),
]


def load_jsonl(path: Path) -> List[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> None:
    senses_rows = load_jsonl(SENSES_PATH)
    sense_upos: Dict[str, str] = {}
    word_cat: Dict[str, str] = {}
    for r in senses_rows:
        word_cat[r["target"]] = r["category"]
        for s in r["senses"]:
            sense_upos[s["sense_id"]] = s["upos"]

    # Load existing and strip any previous authored_rare_sense for the 70 new words (idempotent)
    orig_30 = {r["target"] for r in senses_rows[:30]}
    wsd_clean = [
        r for r in load_jsonl(WSD_CLEAN_PATH)
        if not (r["target"] not in orig_30 and r.get("source") == "authored_rare_sense")
    ]
    wsd_all = [
        r for r in load_jsonl(WSD_ALL_PATH)
        if not (r["target"] not in orig_30 and r.get("source") == "authored_rare_sense")
    ]
    ls_clean = [
        r for r in load_jsonl(LS_CLEAN_PATH)
        if not (r["target"] not in orig_30 and r.get("source") == "authored_rare_sense")
    ]

    today = date.today().isoformat()
    added = 0
    per_target_idx: Dict[str, int] = defaultdict(lambda: 900)

    for target, sense_id, sent, subs in CURATED_RARE:
        tokens = tokenize_words(sent)
        matches = [i for i, t in enumerate(tokens) if t.lower() == target.lower()]
        if not matches:
            print(f"[SKIP] Target '{target}' not found in: {sent}")
            continue
        per_target_idx[target] += 1
        n = per_target_idx[target]
        pos_gold = sense_upos[sense_id]
        cat = word_cat[target]

        wsd_rec = {
            "id": f"wsd_{target}_{n:04d}",
            "sentence": sent,
            "target": target,
            "target_index": matches[0],
            "sense_id": sense_id,
            "pos_gold": pos_gold,
            "category": cat,
            "source": "authored_rare_sense",
            "access_date": today,
            "license": "CC-BY-SA-4.0",
            "annotators": ["A_LLM"],
            "adjudicated": False,
        }
        ls_rec = {
            "id": f"ls_{target}_{n:04d}",
            "sentence": sent,
            "target": target,
            "target_index": matches[0],
            "sense_id": sense_id,
            "pos_gold": pos_gold,
            "category": cat,
            "substitutes": [{"word": s, "votes": 1} for s in subs if s != target],
            "multiword_substitutes": [],
            "n_annotators": 1,
            "annotators": ["A_LLM"],
            "source": "authored_rare_sense",
            "access_date": today,
            "license": "CC-BY-SA-4.0",
        }
        wsd_clean.append(wsd_rec)
        wsd_all.append(wsd_rec)
        ls_clean.append(ls_rec)
        added += 1

    # Write updated files
    WSD_CLEAN_PATH.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in wsd_clean) + "\n", encoding="utf-8"
    )
    WSD_ALL_PATH.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in wsd_all) + "\n", encoding="utf-8"
    )
    LS_CLEAN_PATH.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in ls_clean) + "\n", encoding="utf-8"
    )

    # Recompute silver_stats.json
    raw_rows = load_jsonl(RAW_PATH)
    special_counts = Counter(
        r["sense_id"] for r in wsd_all if r["sense_id"] in {"PROPER_NOUN", "TIDAK_ADA", "AMBIGU"}
    )
    cat_counts = Counter(r["category"] for r in wsd_clean)
    per_word: Dict[str, Dict[str, int]] = defaultdict(dict)
    for r in wsd_clean:
        w = r["target"]
        sid = r["sense_id"]
        per_word[w][sid] = per_word[w].get(sid, 0) + 1

    words_ge2 = sum(1 for w, d in per_word.items() if len(d) >= 2)
    ls_with_sub = sum(1 for r in ls_clean if r.get("substitutes"))
    stats = {
        "total_target_words": len(senses_rows),
        "words_with_ge2_senses": words_ge2,
        "total_raw_wikipedia": len(raw_rows),
        "total_authored_rare_sense": sum(1 for r in wsd_clean if r.get("source") == "authored_rare_sense"),
        "total_clean_in_sense": len(wsd_clean),
        "special_filtered": dict(special_counts),
        "clean_by_category": dict(cat_counts),
        "ls_items_with_single_word_substitutes": ls_with_sub,
        "ls_items_no_single_word_substitute": len(ls_clean) - ls_with_sub,
        "per_word_sense_distribution": dict(sorted(per_word.items())),
    }
    STATS_PATH.write_text(json.dumps(stats, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(f"[OK] Added {added} curated rare-sense sentences.")
    print(f"     Total clean in-sense: {len(wsd_clean)} across {len(per_word)} words ({words_ge2}/100 with >=2 senses).")
    print(f"     Clean by category: {dict(cat_counts)}")
    print(f"     LS items with >=1 single-word sub: {ls_with_sub} / {len(ls_clean)}")


if __name__ == "__main__":
    main()
