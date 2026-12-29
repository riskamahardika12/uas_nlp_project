"""
nlp_utils.py - preprocessing bersama untuk tahap offline dan online.

Fungsi dan kamus UTS dipertahankan apa adanya sebagai varian "uts".
Perbaikan UAS (Tabel 9 laporan UTS) ditambahkan sebagai opsi yang bisa
dinyalakan satu per satu, sehingga dampaknya dapat diukur.
Stemming sengaja TIDAK dipakai (alasan sama dengan UTS).
"""
import hashlib
import re
import unicodedata

NEGATIONS = {"tidak", "bukan", "belum", "jangan", "tanpa"}
APP_NAME_TOKENS = {"dana"}

# ---------------------------------------------------------------- kamus UTS
SLANG = {
    "gk": "tidak", "ga": "tidak", "gak": "tidak", "nggak": "tidak", "ngga": "tidak",
    "enggak": "tidak", "engga": "tidak", "tdk": "tidak", "tak": "tidak", "gx": "tidak",
    "blm": "belum", "blom": "belum", "jgn": "jangan",
    "gabisa": "tidak bisa", "gbs": "tidak bisa", "gabsa": "tidak bisa", "ngga bisa": "tidak bisa",
    "bgt": "banget", "bngt": "banget", "bgd": "banget",
    "udh": "sudah", "udah": "sudah", "sdh": "sudah", "sudh": "sudah", "dah": "sudah",
    "yg": "yang", "dgn": "dengan", "dg": "dengan", "utk": "untuk", "untk": "untuk",
    "krn": "karena", "karna": "karena", "tp": "tapi", "tapi": "tapi", "jd": "jadi",
    "aja": "saja", "sj": "saja", "sy": "saya", "gue": "saya", "gw": "saya",
    "lg": "lagi", "lgi": "lagi", "kalo": "kalau", "klo": "kalau", "klu": "kalau",
    "bs": "bisa", "bisaa": "bisa", "trs": "terus", "trus": "terus", "sm": "sama",
    "dr": "dari", "hrs": "harus", "bnyk": "banyak", "msh": "masih", "sll": "selalu",
    "slalu": "selalu", "bgs": "bagus", "mantul": "mantap", "plis": "tolong", "pls": "tolong",
    "tolongg": "tolong", "knp": "kenapa", "kenapa": "kenapa", "gmn": "bagaimana",
    "gimana": "bagaimana", "emg": "memang", "emang": "memang", "bkn": "bukan",
    "org": "orang", "dlm": "dalam", "pd": "pada", "spt": "seperti", "sprti": "seperti",
    "tdi": "tadi", "kmrn": "kemarin", "skrg": "sekarang", "skg": "sekarang",
    "lmyn": "lumayan", "lemot": "lambat", "lola": "lambat", "ribet": "ribet",
    "mksh": "terima kasih", "makasih": "terima kasih", "thanks": "terima kasih",
    "thx": "terima kasih", "tks": "terima kasih",
    "pasword": "password", "pass": "password", "passwrd": "password", "pw": "password",
    "verif": "verifikasi", "verifikasi": "verifikasi", "login": "login", "log": "log",
    "topup": "topup", "isi saldo": "topup", "ewallet": "e-wallet", "apk": "aplikasi",
    "app": "aplikasi", "apps": "aplikasi", "apknya": "aplikasinya", "hp": "hp",
    "wa": "whatsapp", "cs": "cs", "trx": "transaksi", "transaksinya": "transaksinya",
    "tf": "transfer", "trf": "transfer", "saldonya": "saldonya", "acc": "akun",
    "akunnya": "akunnya", "limitnya": "limitnya", "kyc": "kyc", "otp": "otp",
}

STOPWORDS = {
    "dan", "yang", "di", "ke", "dari", "untuk", "dengan", "atau", "itu", "ini",
    "pada", "adalah", "oleh", "dalam", "nya", "lah", "kah", "pun", "yaa", "yah",
    "deh", "sih", "dong", "nih",
}

_RE_URL = re.compile(r"(https?://\S+|www\.\S+)")
_RE_EMAIL = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")
_RE_PHONE = re.compile(r"(?:\+?62|0)8\d[\d\s.-]{7,}\d")
_RE_LONGNUM = re.compile(r"\d{8,}")
_RE_NOMINAL = re.compile(r"\brp\.?\s*\d[\d.,]*(?:\s?(?:rb|ribu|k|jt|juta))?\b")
_RE_REPEAT = re.compile(r"(.)\1{2,}")
_RE_REDUP = re.compile(r"\b([a-z]{3,})2(nya)?\b")
_RE_NONWORD = re.compile(r"[^\w\s]|_", flags=re.UNICODE)
_RE_NUMTOKEN = re.compile(r"^\d+$")


def mask_privacy(text: str) -> str:
    """Samarkan URL, e-mail, nomor telepon, dan deretan angka panjang."""
    t = unicodedata.normalize("NFKC", str(text))
    t = _RE_URL.sub("[URL]", t)
    t = _RE_EMAIL.sub("[EMAIL]", t)
    t = _RE_PHONE.sub("[NOMOR]", t)
    t = _RE_LONGNUM.sub("[NOMOR]", t)
    return t.strip()


def _apply_slang(tokens, kamus):
    out = []
    for tok in tokens:
        out.extend(kamus.get(tok, tok).split())
    return out


def _join_negation(tokens):
    out, i = [], 0
    while i < len(tokens):
        tok = tokens[i]
        if tok in NEGATIONS and i + 1 < len(tokens) and tokens[i + 1] not in NEGATIONS:
            out.append(f"{tok}_{tokens[i + 1]}")
            i += 2
        else:
            out.append(tok)
            i += 1
    return out


def clean_text(text: str) -> str:
    """Preprocessing persis seperti UTS."""
    t = unicodedata.normalize("NFKC", str(text)).lower()
    for pola in (_RE_URL, _RE_EMAIL, _RE_PHONE, _RE_LONGNUM):
        t = pola.sub(" ", t)
    t = _RE_NOMINAL.sub(" nominal ", t)
    t = _RE_NONWORD.sub(" ", t)
    t = _RE_REDUP.sub(r"\1\2", t)
    t = _RE_REPEAT.sub(r"\1", t)
    tokens = ["angka" if _RE_NUMTOKEN.match(tok) else tok for tok in t.split()]
    tokens = _join_negation(_apply_slang(tokens, SLANG))
    return " ".join(tok for tok in tokens if tok not in STOPWORDS)


def text_hash(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:12]


LABEL_MAP = {"negatif": 0, "netral": 1, "positif": 2}
ID2LABEL = {v: k for k, v in LABEL_MAP.items()}


# ------------------------------------------------- perbaikan UAS (opsional)
# Kata tambahan hanya diambil dari train+validation dan Tabel 9 laporan UTS,
# bukan dari data test.
SLANG_TAMBAHAN = {
    # disebut pada Tabel 9 laporan UTS
    "kl": "kalau", "jg": "juga", "gt": "gitu", "thn": "tahun", "sampe": "sampai",
    "ad": "ada", "aj": "saja", "gajelas": "tidak jelas",
    # negasi
    "ngk": "tidak", "ngak": "tidak", "nggk": "tidak", "ndak": "tidak", "ndk": "tidak",
    "kaga": "tidak", "kg": "tidak", "gg": "tidak", "tida": "tidak", "tfk": "tidak",
    "gbisa": "tidak bisa", "gbsaa": "tidak bisa", "gada": "tidak ada",
    "gapernah": "tidak pernah", "gapunya": "tidak punya", "gatau": "tidak tahu",
    "blum": "belum", "belom": "belum", "jngan": "jangan",
    # umum
    "bsa": "bisa", "erorr": "error", "eror": "error", "lelet": "lambat", "lemod": "lambat",
    "pdhl": "padahal", "pdahal": "padahal", "uda": "sudah", "knpa": "kenapa",
    "knapa": "kenapa", "gmna": "bagaimana", "gimna": "bagaimana", "cuman": "cuma",
    "tpi": "tapi", "cepet": "cepat", "bgus": "bagus", "baguss": "bagus", "baikk": "baik",
    "sya": "saya", "gua": "saya", "dlu": "dulu", "ttp": "tetap", "tetep": "tetap",
    "bgtt": "banget", "bnyak": "banyak", "mntap": "mantap", "muantapp": "mantap",
    "mantaap": "mantap", "sngt": "sangat", "mmbantu": "membantu", "simple": "simpel",
    "terimakasih": "terima kasih", "terimakssih": "terima kasih",
    "trimakasih": "terima kasih", "josss": "jos", "bln": "bulan", "byr": "bayar",
    "pake": "pakai", "dipake": "dipakai", "ewalet": "ewallet", "ewallet": "ewallet",
}
EMOJI_POSITIF = set("👍😍😁🤝😊🥰❤")
EMOJI_NEGATIF = set("😡😭👎😪😔🤦😢😠🤬")
_RE_UANG = re.compile(r"\b\d[\d.,]*\s?(?:rb|rbu|ribu|k|jt|juta)\b")
_RE_EWALLET = re.compile(r"\be[\s-]+wallet\b")


class Preprocessor:
    """Preprocessing dengan opsi. Semua opsi False = persis UTS."""

    OPSI = ("kamus_tambahan", "stopword_dulu", "emoji_token", "hapus_dana")

    def __init__(self, kamus_tambahan=False, stopword_dulu=False,
                 emoji_token=False, hapus_dana=False, kamus_ekstra=None):
        self.kamus_tambahan = kamus_tambahan
        self.stopword_dulu = stopword_dulu
        self.emoji_token = emoji_token
        self.hapus_dana = hapus_dana
        self.kamus_ekstra = dict(kamus_ekstra or {})
        self.kamus = dict(SLANG)
        self.stopwords = set(STOPWORDS)
        if kamus_tambahan:
            self.kamus.pop("dah")             # "dah" = partikel, bukan "sudah"
            self.stopwords.discard("dalam")   # "paling dalam" kehilangan makna
            self.kamus.update(SLANG_TAMBAHAN)
        self.kamus.update(self.kamus_ekstra)

    def konfigurasi(self):
        return {**{o: getattr(self, o) for o in self.OPSI},
                "kamus_ekstra": self.kamus_ekstra}

    def __call__(self, text: str) -> str:
        t = unicodedata.normalize("NFKC", str(text)).lower()
        for pola in (_RE_URL, _RE_EMAIL, _RE_PHONE, _RE_LONGNUM):
            t = pola.sub(" ", t)
        t = _RE_NOMINAL.sub(" nominal ", t)
        if self.kamus_tambahan:
            t = _RE_EWALLET.sub("ewallet", _RE_UANG.sub(" nominal ", t))
        emo = []
        if self.emoji_token:
            emo = ["emojipositif"] * any(c in EMOJI_POSITIF for c in t) \
                + ["emojinegatif"] * any(c in EMOJI_NEGATIF for c in t)
        t = _RE_NONWORD.sub(" ", t)
        t = _RE_REDUP.sub(r"\1\2", t)
        t = _RE_REPEAT.sub(r"\1", t)
        tokens = ["angka" if _RE_NUMTOKEN.match(k) else k for k in t.split()]
        tokens = _apply_slang(tokens, self.kamus)
        if self.stopword_dulu:
            tokens = _join_negation([k for k in tokens if k not in self.stopwords])
        else:
            tokens = [k for k in _join_negation(tokens) if k not in self.stopwords]
        if self.hapus_dana:
            tokens = [k for k in tokens if k not in APP_NAME_TOKENS]
        return " ".join(tokens + emo)
