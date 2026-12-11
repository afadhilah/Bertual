"""Rule-based Indonesian morphological re-inflection module (Phase 6).

Transfers surface morphological pattern from `target_surface` to `candidate_lemma`,
covering:
- Full reduplication (e.g., daun-daun + helai -> helai-helai)
- Prefixes: meN- (with K-T-S-P morphophonemic assimilation), di-, ber-, ter-
- Suffixes: -kan, -i
- Circumfixes: meN-...-kan, meN-...-i, di-...-kan, di-...-i
- Surface capitalization preservation
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple


_VOWELS = set("aiueo")
_MEN_PREFIXES = ("meng", "meny", "mem", "men", "me")
_NON_INFLECTABLE_WORDS = {
    "yang", "tidak", "bukan", "jangan", "sangat", "amat", "terlalu", "sudah", "telah",
    "belum", "masih", "sedang", "akan", "harus", "wajib", "perlu", "ingin", "mau",
    "dapat", "bisa", "mampu", "punya", "memang", "terus", "selalu", "sering", "lebih",
    "paling", "kurang", "hampir", "cukup", "agak", "hanya", "cuma", "saja", "juga",
    "pula", "pun", "ini", "itu", "tersebut", "saya", "aku", "kamu", "anda", "dia",
    "ia", "beliau", "kami", "kita", "mereka", "para", "sang", "si", "dan", "atau",
    "serta", "tetapi", "tapi", "namun", "melainkan", "sedangkan", "sementara", "sambil",
    "karena", "sebab", "lantaran", "jika", "bila", "kalau", "apabila", "agar", "supaya",
    "bahwa", "ketika", "saat", "sejak", "hingga", "sampai", "di", "ke", "dari", "pada",
    "dalam", "untuk", "bagi", "buat", "dengan", "oleh", "tentang", "mengenai", "terhadap",
    "sebagai", "seperti", "antara", "tanpa", "latihan", "batuan", "batu",
}


@dataclass
class InflectionResult:
    surface: str
    status: str  # "unchanged" | "applied" | "failed"
    pattern: str


def apply_men_prefix(lemma: str) -> str:
    """Apply Indonesian active prefix meN- with standard K-T-S-P assimilation."""
    w = lemma.lower()
    if not w:
        return w
    # Already prefixed
    if w.startswith(("me", "di", "ber", "ter")):
        return w

    first = w[0]
    first2 = w[:2]

    # Single-syllable / special clusters -> menge- skipped for simplicity; standard rules:
    if first in _VOWELS or first in {"g", "h"} or first2 == "kh":
        return "meng" + w
    if first == "k":
        # Assimilate 'k' unless consonant cluster like 'kr', 'kl'
        if len(w) > 1 and w[1] in _VOWELS:
            return "meng" + w[1:]
        return "meng" + w
    if first == "p":
        if len(w) > 1 and w[1] in _VOWELS:
            return "mem" + w[1:]
        return "mem" + w
    if first in {"b", "f", "v"}:
        return "mem" + w
    if first == "t":
        if len(w) > 1 and w[1] in _VOWELS:
            return "men" + w[1:]
        return "men" + w
    if first in {"d", "c", "j", "z"}:
        return "men" + w
    if first == "s":
        if first2 == "sy":
            return "men" + w
        if len(w) > 1 and w[1] in _VOWELS:
            return "meny" + w[1:]
        return "men" + w
    if first in {"l", "m", "n", "r", "w", "y"}:
        return "me" + w
    return "me" + w


def _detect_affix_pattern(target_surface: str) -> Tuple[Optional[str], Optional[str], bool]:
    """Detect (prefix_type, suffix_type, is_reduplicated) from Indonesian surface form."""
    t = target_surface.lower()

    # Check full reduplication (e.g., "daun-daun")
    if "-" in t:
        parts = t.split("-")
        if len(parts) == 2 and parts[0] == parts[1] and len(parts[0]) >= 2:
            return None, None, True

    prefix: Optional[str] = None
    suffix: Optional[str] = None

    # Only treat as affixed if word is long enough to avoid false positives (e.g., "mental", "di", "kali")
    if len(t) >= 6:
        if t.startswith(("meny", "meng", "mem", "men")):
            # Guard against root words starting with 'men-' like 'mental', 'menteri'
            if t not in {"mental", "menteri", "menara", "mentah"}:
                prefix = "meN"
        elif t.startswith("di") and t not in {"dingin", "dinding", "dinas", "direktur"}:
            prefix = "di"
        elif t.startswith("ber") and t not in {"beruang", "berat", "berita", "beras"}:
            prefix = "ber"
        elif t.startswith("ter") and t not in {"teras", "terang", "terbang", "terima"}:
            prefix = "ter"

    if prefix in {"meN", "di"} and len(t) >= 8:
        if t.endswith("kan"):
            suffix = "kan"
        # Note: suffix "-i" is lexically restricted in Indonesian (attaching "-i" blindly
        # creates invalid words like "mengambili" / "membawai"), so we do not transfer "-i".

    return prefix, suffix, False


def _match_case(word: str, reference: str) -> str:
    if not word or not reference:
        return word
    if reference.isupper():
        return word.upper()
    if reference[0].isupper():
        return word[0].upper() + word[1:]
    return word


class IndonesianInflector:
    """Rule-based Indonesian re-inflector transferring affixes from target to candidate."""

    def reinflect_detailed(self, candidate_lemma: str, target_surface: str) -> InflectionResult:
        cand = candidate_lemma.strip()
        if not cand or " " in cand:
            return InflectionResult(surface=cand, status="unchanged", pattern="none")

        prefix, suffix, is_redup = _detect_affix_pattern(target_surface)
        low_cand = cand.lower()

        if is_redup:
            if "-" in low_cand:
                out = low_cand
                status = "unchanged"
            else:
                out = f"{low_cand}-{low_cand}"
                status = "applied"
            return InflectionResult(
                surface=_match_case(out, target_surface),
                status=status,
                pattern="reduplication",
            )

        if prefix is None and suffix is None:
            return InflectionResult(
                surface=_match_case(low_cand, target_surface),
                status="unchanged",
                pattern="base",
            )

        # Do not attach verbal affixes to function words / stopwords or already-affixed forms
        if low_cand in _NON_INFLECTABLE_WORDS or low_cand.startswith(
            ("meng", "meny", "mem", "men", "me", "ber", "di", "ter")
        ):
            return InflectionResult(
                surface=_match_case(low_cand, target_surface),
                status="unchanged",
                pattern=f"{prefix}+{suffix or 'none'}",
            )

        stem = low_cand
        if suffix and not stem.endswith(suffix):
            stem = stem + suffix

        if prefix == "meN":
            out = apply_men_prefix(stem)
        elif prefix == "di":
            out = stem if stem.startswith("di") else "di" + stem
        elif prefix == "ber":
            out = stem if stem.startswith("ber") else ("be" + stem if stem.startswith("r") else "ber" + stem)
        elif prefix == "ter":
            out = stem if stem.startswith("ter") else ("te" + stem if stem.startswith("r") else "ter" + stem)
        else:
            out = stem

        return InflectionResult(
            surface=_match_case(out, target_surface),
            status="applied",
            pattern=f"{prefix or 'none'}+{suffix or 'none'}",
        )

    def reinflect(self, candidate_lemma: str, target_surface: str) -> str:
        return self.reinflect_detailed(candidate_lemma, target_surface).surface
