import re
import unicodedata

# 32 Türkçe harf (şapkalı ünlüler dahil)
TR_CHARS = "abcçdefgğhıijklmnoöprsştuüvyzâîû"

# 34 sınıf: 0=<blank>, 1..32=harfler, 33=boşluk
VOCAB = ["<blank>"] + list(TR_CHARS) + [" "]
BLANK_IDX = 0

CHAR2IDX = {ch: idx for idx, ch in enumerate(VOCAB)}
IDX2CHAR = {idx: ch for idx, ch in enumerate(VOCAB)}
ALLOWED = set(TR_CHARS + " ")

_APOSTROPHES_RE = re.compile(r"['’‘`]")
_PUNCT_RE = re.compile(r"[.,!?;:\"“”«»()\[\]\-–—…]")
_SPACES_RE = re.compile(r"\s+")


def tr_lower(text: str) -> str:
    # Türkçe küçük harf (İ->i, I->ı)
    return text.replace("İ", "i").replace("I", "ı").lower()


def clean_text(text: str) -> str | None:
    # Metin temizleme
    if not isinstance(text, str):
        return None
    s = unicodedata.normalize("NFC", text)
    s = tr_lower(s)
    s = _APOSTROPHES_RE.sub("", s)
    s = _PUNCT_RE.sub(" ", s)
    s = _SPACES_RE.sub(" ", s).strip()

    if not s or any(ch not in ALLOWED for ch in s):
        return None
    return s


def encode_text(text: str) -> list[int]:
    # Metin -> indeks listesi
    return [CHAR2IDX[ch] for ch in text]


def decode_indices(indices: list[int]) -> str:
    # İndeks -> metin
    return "".join(IDX2CHAR[i] for i in indices if i != BLANK_IDX)


def ctc_greedy_collapse(indices: list[int]) -> str:
    # CTC daraltma (tekrarları birleştir, blank sil)
    out = []
    prev = None
    for idx in indices:
        if idx != prev:
            if idx != BLANK_IDX:
                out.append(IDX2CHAR[idx])
            prev = idx
    return "".join(out)
