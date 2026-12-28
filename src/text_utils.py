import re
import unicodedata

# 29 resmi Türkçe harf + Common Voice datasheet'inin korunmasını önerdiği şapkalı ünlüler (â, î, û)
TR_CHARS = "abcçdefgğhıijklmnoöprsştuüvyzâîû"  # 32 harf

# 0 numaralı indeks her zaman CTC'nin <blank> tokeni olmalıdır (boşluk karakteri ile karıştırılmaz!)
VOCAB = ["<blank>"] + list(TR_CHARS) + [" "]    # Toplam 34 sınıf
BLANK_IDX = 0

CHAR2IDX = {ch: idx for idx, ch in enumerate(VOCAB)}
IDX2CHAR = {idx: ch for idx, ch in enumerate(VOCAB)}
ALLOWED = set(TR_CHARS + " ")

# Kesme işaretleri silinir (Almanya'nın -> almanyanın), diğer noktalamalar boşluğa döner
_APOSTROPHES_RE = re.compile(r"['’‘`]")
_PUNCT_RE = re.compile(r"[.,!?;:\"“”«»()\[\]\-–—…]")
_SPACES_RE = re.compile(r"\s+")


def tr_lower(text: str) -> str:
    """
    Türkçe kurallarına uygun küçük harfe çevirme.
    Standart Python .lower() metodunda 'İ' -> 'i\\u0307' (bozuk iki karakter) ve 'I' -> 'i' olur.
    """
    return text.replace("İ", "i").replace("I", "ı").lower()


def clean_text(text: str) -> str | None:
    """
    Cümleyi temizler. Rakam veya Türkçe alfabe dışı harf (q, w, x vb.) içeriyorsa
    ses-metin uyumsuzluğu yaratmamak için None döndürür (bu cümle atılır).
    """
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
    """Temizlenmiş metni sayı dizisine çevirir. Örn: 'ab' -> [1, 2]"""
    return [CHAR2IDX[ch] for ch in text]


def decode_indices(indices: list[int]) -> str:
    """Sayı dizisini metne çevirir (blank atlanır)."""
    return "".join(IDX2CHAR[i] for i in indices if i != BLANK_IDX)


def ctc_greedy_collapse(indices: list[int]) -> str:
    """
    CTC daraltma kuralı B(.):
      1) Ardışık aynı indeksleri teke indirir: [1, 1, 0, 1] -> [1, 0, 1]
      2) <blank> (0) tokenlerini siler:       [1, 0, 1]    -> [1, 1] -> 'aa'
    """
    out = []
    prev = None
    for idx in indices:
        if idx != prev:
            if idx != BLANK_IDX:
                out.append(IDX2CHAR[idx])
            prev = idx
    return "".join(out)
