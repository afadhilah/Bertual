"""Fetch balanced Indonesian sentences from Wikipedia ID API (CC BY-SA 4.0) for all 30 words.

Improvements from pilot analysis:
- Sense-balancing search hints for all 30 target words in `senses.jsonl`.
- Filters out Wikipedia disambiguation sentences ("dapat mengacu pada...").
- Filters obvious proper-noun phrases (e.g., "Kali Angke", "Genting Highlands", "Curug Genting",
  "Bandar Udara ...", title-cased entities when target is capitalized mid-sentence or followed by
  a capitalized proper name).
- Deduplicates near-identical sentences (Jaccard >= 0.65) and limits to 1 sentence per article.

Usage:
    python research/dataset/fetch_wikipedia_id.py --all-words --max-per-word 30 \
        --output research/dataset/raw/bertual_corpus_raw.jsonl
"""

from __future__ import annotations

import argparse
from datetime import date
import json
from pathlib import Path
import re
import sys
import time
from typing import Dict, List, Optional, Set, Tuple
from urllib.parse import quote

import requests

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from nlp_engine.preprocessing.tokenizer import tokenize_words
from research.annotation.pilot_sheet_tools import export_jsonl_to_csv, load_senses_index
from research.dataset.collect_sentences import is_near_duplicate, split_sentences

WIKI_API_URL = "https://id.wikipedia.org/w/api.php"
USER_AGENT = "BERTualResearchBot/0.3 (https://github.com/afadhilah/Bertual; academic thesis)"

_DISAMBIG_PATTERNS = (
    "dapat mengacu pada beberapa hal",
    "dapat merujuk kepada",
    "halaman disambiguasi",
)

# Words commonly preceding a proper noun when target is part of a named entity
_ENTITY_PREFIXES = {
    "curug", "bandar", "bandara", "kabupaten", "kota", "kecamatan", "desa",
    "kelurahan", "provinsi", "wisma", "dataran", "gunung", "sungai", "jalan",
    "pt", "cv", "bhd", "bank", "universitas", "institut", "stadion",
}

SENSE_SEARCH_HINTS: Dict[str, List[str]] = {
    "bisa": ["bisa ular racun kalajengking", "bisa mampu dapat dilakukan", "bisa terjadi"],
    "apel": ["apel buah pohon malus", "apel pagi upacara barisan pegawai", "buah apel"],
    "bulan": ["bulan satelit bumi gerhana", "bulan kalender januari tahun", "setiap bulan"],
    "tahu": ["tahu kedelai goreng makanan", "tidak tahu mengerti mengetahui", "memberi tahu"],
    "kali": ["air kali sungai banjir", "tiga kali beberapa kali pertama kali", "dua kali"],
    "genting": ["genting atap rumah tanah liat", "situasi genting kritis darurat", "keadaan genting"],
    "rapat": ["rapat sidang pertemuan dewan", "tertutup rapat berjarak padat", "rapat umum"],
    "pukul": ["pukul pagi sore WIB waktu", "pukul bola memukul pukulan", "pada pukul"],
    "semi": ["musim semi bunga tunas", "semi final semi baku profesional", "semi otomatis"],
    "paku": ["paku kayu logam palu", "tumbuhan paku spora hutan", "paku besi"],
    "buku": ["buku perpustakaan terbitan penulis", "buku bambu ruas tebu batang", "sebuah buku"],
    "hak": ["hak asasi hukum warga negara", "hak sepatu tumit tinggi", "memiliki hak"],
    "jarak": ["jarak kilometer meter antara", "pohon jarak biji minyak tumbuhan", "menjaga jarak"],
    "karang": ["terumbu karang laut batu", "karang cerita lagu karya tulis", "batu karang"],
    "selang": ["selang air pipa karet plastik", "selang waktu menit jam jeda", "dalam selang"],
    "gugur": ["daun gugur musim kemarau rontok", "gugur pertempuran pahlawan babak", "gugur di"],
    "jam": ["jam waktu menit perjalanan", "jam dinding tangan arloji penunjuk", "selama jam"],
    "mental": ["kesehatan mental psikologis jiwa", "bola mental memantul terpelanting", "gangguan mental"],
    "sedang": ["sedang berlangsung melakukan mengerjakan", "ukuran sedang menengah intensitas", "yang sedang"],
    "beruang": ["beruang madu kutub hewan hutan", "keluarga beruang kaya harta uang", "seekor beruang"],
    "teras": ["teras rumah depan serambi", "pejabat teras kayu inti utama", "di teras"],
    "pesan": ["pesan moral informasi singkat amanat", "pesan makanan tiket barang", "menyampaikan pesan"],
    "bandar": ["kota bandar pelabuhan laut dagang", "bandar narkoba judi pemodal sayur", "di bandar"],
    "membaca": ["membaca buku tulisan teks surat", "membaca situasi strategi peluang pasar", "suka membaca"],
    "kepala": ["kepala tubuh otak helm cedera", "kepala sekolah daerah negara bagian", "di kepala"],
    "kaki": ["kaki tubuh berjalan cedera otot", "kaki gunung bukit meja bawah", "dengan kaki"],
    "bunga": ["bunga tanaman kelopak mekar harum", "suku bunga bank pinjaman kredit", "bunga hias"],
    "akar": ["akar pohon tanah serabut tanaman", "akar masalah persoalan konflik penyebab", "akar tumbuhan"],
    "berat": ["berat benda massa kilogram gravitasi", "hukuman berat luka tantangan parah", "sangat berat"],
    "tajam": ["pisau tajam benda runcing memotong", "kritik tajam analisis pengamatan cerdas", "ujung tajam"],
}

_EXTRA_HINTS_PATH = Path(__file__).resolve().parent / "sense_search_hints_100.json"
if _EXTRA_HINTS_PATH.exists():
    SENSE_SEARCH_HINTS.update(json.loads(_EXTRA_HINTS_PATH.read_text(encoding="utf-8")))


def is_likely_proper_noun(tokens: List[str], idx: int) -> bool:
    """Heuristic filter to skip obvious proper-noun occurrences in Wikipedia text."""
    tok = tokens[idx]
    prev_tok = tokens[idx - 1] if idx > 0 else ""
    next_tok = tokens[idx + 1] if idx + 1 < len(tokens) else ""

    # Preceded by known geographic/org prefix (e.g. "Curug Genting", "Bandar Udara Genting")
    if prev_tok.lower() in _ENTITY_PREFIXES and tok[0].isupper():
        return True

    # Target at sentence start followed immediately by another capitalized word
    # (e.g., "Kali Angke", "Apel Ginting", "Genting Bhd", "Tahu Sumedang" -> keep only lowercase or non-name)
    if idx == 0 and tok[0].isupper() and next_tok and next_tok[0].isupper():
        # Allow common Indonesian multi-word non-proper phrases only rarely; safer to skip in automated fetch
        return True

    # Mid-sentence capitalized target adjacent to another capitalized word (e.g., "Aku Tidak Bisa Berpaling", "Genting Highlands")
    if idx > 0 and tok[0].isupper():
        if (prev_tok and prev_tok[0].isupper()) or (next_tok and next_tok[0].isupper()):
            return True

    return False


def search_and_extract_batch(
    session: requests.Session,
    query: str,
    limit: int = 20,
    max_retries: int = 4,
) -> List[Tuple[str, str]]:
    """Fetch (title, plain_extract) for up to `limit` articles in ONE API request."""
    params = {
        "action": "query",
        "generator": "search",
        "gsrsearch": query,
        "gsrlimit": limit,
        "gsrnamespace": 0,
        "prop": "extracts",
        "explaintext": 1,
        "exintro": 0,
        "exlimit": limit,
        "exchars": 4500,
        "format": "json",
    }

    for attempt in range(max_retries):
        resp = session.get(WIKI_API_URL, params=params, timeout=25)
        if resp.status_code == 429:
            retry_after = float(resp.headers.get("Retry-After", 4.0 * (attempt + 1)))
            time.sleep(min(retry_after, 15.0))
            continue
        resp.raise_for_status()
        pages = resp.json().get("query", {}).get("pages", {})
        results: List[Tuple[str, str]] = []
        for page in pages.values():
            title = page.get("title", "")
            extract = page.get("extract", "") or ""
            if title and extract and "(disambiguasi)" not in title.lower():
                results.append((title, extract))
        return results

    raise requests.HTTPError(f"429 Too Many Requests persisted for query='{query}'")


def collect_for_word(
    session: requests.Session,
    word: str,
    category: str,
    max_sentences: int,
    access_date: str,
    id_prefix: str = "raw",
    delay_sec: float = 1.1,
) -> List[dict]:
    """Fetch up to `max_sentences` clean, diverse sentences for one target word."""
    base_queries = list(SENSE_SEARCH_HINTS.get(word.lower(), [word]))
    quota_per_query = max(1, (max_sentences + len(base_queries) - 1) // len(base_queries))
    queries_with_quotas: List[Tuple[str, int]] = [(q, quota_per_query) for q in base_queries]
    if word.lower() not in base_queries:
        queries_with_quotas.append((word.lower(), max_sentences))

    collected: List[dict] = []
    seen_token_sets: List[Set[str]] = []
    seen_titles: Set[str] = set()
    counter = 0

    for query, q_quota in queries_with_quotas:
        if len(collected) >= max_sentences:
            break
        q_count = 0
        try:
            batch = search_and_extract_batch(session, query, limit=20)
        except requests.RequestException as exc:
            print(f"[WARN] Batch failed for query='{query}': {exc}")
            time.sleep(delay_sec * 2)
            continue
        time.sleep(delay_sec)

        for title, text in batch:
            if len(collected) >= max_sentences or q_count >= q_quota:
                break
            if title in seen_titles:
                continue
            seen_titles.add(title)

            page_url = f"https://id.wikipedia.org/wiki/{quote(title.replace(' ', '_'))}"
            for sent in split_sentences(text):
                if len(collected) >= max_sentences or q_count >= q_quota:
                    break
                sent_low = sent.lower()
                if sent.startswith("=") or len(sent) < 25:
                    continue
                if any(pat in sent_low for pat in _DISAMBIG_PATTERNS):
                    continue

                tokens = tokenize_words(sent)
                word_tokens = [t for t in tokens if any(ch.isalnum() for ch in t)]
                if len(word_tokens) < 7 or len(word_tokens) > 35:
                    continue

                match_indices = [
                    i
                    for i, t in enumerate(tokens)
                    if t.lower() == word.lower() and not is_likely_proper_noun(tokens, i)
                ]
                if not match_indices:
                    continue

                lower_set = {t.lower() for t in word_tokens}
                if is_near_duplicate(lower_set, seen_token_sets, threshold=0.65):
                    continue

                seen_token_sets.append(lower_set)
                counter += 1
                q_count += 1
                collected.append(
                    {
                        "id": f"{id_prefix}_{word.lower()}_{counter:04d}",
                        "sentence": sent,
                        "target": word.lower(),
                        "target_index": match_indices[0],
                        "category": category,
                        "source": page_url,
                        "access_date": access_date,
                        "license": "CC-BY-SA-4.0",
                    }
                )
                break  # 1 sentence per Wikipedia article to prevent domain/split leakage

    return collected


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch Indonesian Wikipedia corpus for BERTual.")
    parser.add_argument("--words", nargs="+", default=None)
    parser.add_argument("--all-words", action="store_true", help="Fetch all words from senses.jsonl")
    parser.add_argument("--resume", action="store_true", help="Load existing output JSONL and skip words already present")
    parser.add_argument("--max-per-word", type=int, default=30)
    parser.add_argument("--id-prefix", type=str, default="raw")
    parser.add_argument("--senses", type=Path, default=Path("research/dataset/wsd/senses.jsonl"))
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("research/dataset/raw/bertual_corpus_raw.jsonl"),
    )
    parser.add_argument("--export-csv", type=Path, default=None)
    args = parser.parse_args()

    senses_index = load_senses_index(args.senses)
    if args.all_words:
        words = list(senses_index.keys())
    elif args.words:
        words = [w.lower() for w in args.words]
    else:
        words = ["bisa", "apel", "bulan", "tahu", "kali", "genting", "rapat", "kepala", "bunga", "berat"]

    access_date = date.today().isoformat()
    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT})

    args.output.parent.mkdir(parents=True, exist_ok=True)
    all_records: List[dict] = []
    done_words: Set[str] = set()
    if args.resume and args.output.exists():
        for line in args.output.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                all_records.append(rec)
                done_words.add(rec["target"].lower())
        print(f"[INFO] Resuming: loaded {len(all_records)} existing rows across {len(done_words)} words.", flush=True)

    pending_words = [w for w in words if w.lower() not in done_words]
    for idx, word in enumerate(pending_words, start=1):
        cat = senses_index.get(word, {}).get("category", "unknown")
        print(f"[{idx}/{len(pending_words)}] Fetching '{word}' ({cat}) ...", flush=True)
        recs = collect_for_word(
            session=session,
            word=word,
            category=cat,
            max_sentences=args.max_per_word,
            access_date=access_date,
            id_prefix=args.id_prefix,
        )
        print(f"  -> collected {len(recs)}/{args.max_per_word}", flush=True)
        all_records.extend(recs)
        # Incremental save after every word
        args.output.write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in all_records)
            + ("\n" if all_records else ""),
            encoding="utf-8",
        )

    print(f"[INFO] Total saved: {len(all_records)} sentences -> {args.output}")
    if args.export_csv:
        n_csv = export_jsonl_to_csv(args.output, args.export_csv, args.senses, prefill_labels=False)
        print(f"[INFO] Exported {n_csv} CSV rows -> {args.export_csv}")


if __name__ == "__main__":
    main()
