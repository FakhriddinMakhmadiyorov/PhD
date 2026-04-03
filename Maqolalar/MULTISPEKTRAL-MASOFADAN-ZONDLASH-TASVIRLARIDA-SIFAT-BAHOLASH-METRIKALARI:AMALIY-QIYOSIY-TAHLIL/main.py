"""
==============================================================================
MULTISPEKTRAL MASOFADAN ZONDLASH TASVIRLARIDA SIFAT BAHOLASH METRIKALARI:
AMALIY QIYOSIY TAHLIL
==============================================================================
Muallif : Yusupov Ozod, Maxmadiyorov Faxriddin
Tashkilot: AIRI, Toshkent, O'zbekiston

Fayl maqsadi
------------
Maqolaning "Tadqiqot Metodologiyasi" va "Natijalar" bo'limlarida keltirilgan
barcha hisob-kitoblarni to'liq qayta ishlab chiqaradi:

  1. Sintetik 6-band Sentinel-2 sahna generatsiyasi (Perlin/fBm noise)
  2. 5 turdagi buzilish simulatsiyasi (13 variant)
  3. 6 ta sifat metrikasi: PSNR, SSIM, SAM, ERGAS, SNR, BRISQUE
  4. Samaradorlik matritsasi (heatmap)
  5. Metrika-buzilish tahlil grafiklariu
  6. Barcha natijalarni CSV va NPY formatida saqlash

Ishga tushirish
---------------
  pip install numpy matplotlib scipy pillow scikit-image pandas seaborn
  python main.py

Chiqish fayllari
----------------
  results/all_distortions.png   — 3×5 panel: buzilgan tasvirlar
  results/metrics_heatmap.png   — samaradorlik matritsasi
  results/metrics_analysis.png  — har bir metrika bo'yicha tahlil
  results/metrics_table.csv     — barcha metrika qiymatlari jadvali
  results/npy/                  — sahna massivlari (etalon + buzilishlar)
==============================================================================
"""

# ── Kutubxonalar ──────────────────────────────────────────────────────────────
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import LinearSegmentedColormap
from scipy.ndimage import gaussian_filter
from skimage.metrics import structural_similarity as ssim_func
from PIL import Image
import pandas as pd
import seaborn as sns
import io
import os
from pathlib import Path

# Chiqish katalogi
BASE = Path(__file__).parent   # ← main.py ning o'z papkasi
OUT  = BASE / "results"
OUT.mkdir(parents=True, exist_ok=True)
(OUT / "npy").mkdir(exist_ok=True)


# ==============================================================================
# 1. PERLIN NOISE — SAHNA GENERATSIYASI
# ==============================================================================

def build_perm(seed: int = 42) -> np.ndarray:
    """256-elementli permutatsiya jadvalini yaratadi (Perlin uchun)."""
    rng = np.random.default_rng(seed)
    p = np.arange(256, dtype=int)
    rng.shuffle(p)
    return np.concatenate([p, p])


PERM = build_perm()


def _fade(t: float) -> float:
    """Ken Perlinning silliqlashtirish funksiyasi: 6t⁵ − 15t⁴ + 10t³."""
    return t * t * t * (t * (t * 6 - 15) + 10)


def _lerp(a: float, b: float, t: float) -> float:
    """Chiziqli interpolatsiya."""
    return a + t * (b - a)


def _grad(h: int, x: float, y: float) -> float:
    """Gradient vektori bilan nuqta ko'paytmasi."""
    v = h & 3
    u = x if v < 2 else y
    w = y if v < 2 else x
    return (u if not (v & 1) else -u) + (w if not (v & 2) else -w)


def perlin(x: float, y: float) -> float:
    """
    Bitta Perlin noise qiymatini hisoblaydi.

    Parametrlar
    -----------
    x, y : float
        Koordinatalar (ixtiyoriy haqiqiy son)

    Qaytaradi
    ---------
    float : taxminan [-1, 1] oralig'idagi shovqin qiymati
    """
    X = int(np.floor(x)) & 255
    Y = int(np.floor(y)) & 255
    x -= np.floor(x)
    y -= np.floor(y)
    u = _fade(x)
    v = _fade(y)
    a  = PERM[X]     + Y
    b  = PERM[X + 1] + Y
    return _lerp(
        _lerp(_grad(PERM[a],     x,     y),
              _grad(PERM[b],     x - 1, y),     u),
        _lerp(_grad(PERM[a + 1], x,     y - 1),
              _grad(PERM[b + 1], x - 1, y - 1), u),
        v,
    )


def fbm(X: np.ndarray, Y: np.ndarray, octaves: int = 6) -> np.ndarray:
    """
    Fraktal Brounian Motion (fBm) — ko'p oktavali Perlin noise.

    Har bir oktavada amplituda ikki barobarga kamayadi (persistence=0.5),
    chastota esa ikki barobarga ortadi (lacunarity=2.0). Bu tabiatdagi
    ko'plab tabiiy hodisalar — bulutlar, yerosti relyefi, o'simlik zichligi —
    uchun realistik tekstura hosil qiladi.

    Parametrlar
    -----------
    X, Y    : ndarray   — meshgrid koordinatalari
    octaves : int       — oktavalar soni (ko'proq → mayda tafsilotlar)

    Qaytaradi
    ---------
    ndarray : normallashtirilgan fBm massivi
    """
    val  = np.zeros_like(X)
    amp, freq, total = 0.5, 1.0, 0.0
    for _ in range(octaves):
        for i in range(X.shape[0]):
            for j in range(X.shape[1]):
                val[i, j] += perlin(X[i, j] * freq, Y[i, j] * freq) * amp
        total += amp
        amp   *= 0.5
        freq  *= 2.0
    return val / total


def generate_scene(H: int = 256, W: int = 256, seed: int = 42) -> np.ndarray:
    """
    6-bandli sintetik Sentinel-2 sahnasini generatsiya qiladi.

    Sahna tarkibi
    -------------
    Perlin fBm noise asosida quyidagi yer qoplami sinflari modellanadi:
      - Suv (t < 0.13)       : past reflektansli, barcha bandlarda past
      - Bo'sh yer (0.13–0.28): o'rta reflektans, barcha bandlarda tekis
      - Bug'doy (0.28–0.48)  : NIR bandda yuqori (fotosintez aktivligi)
      - Paxta (0.48–0.65)    : NIR/SWIR bandlarda yuqori
      - Aralash (0.65–0.80)  : o'rta NIR faolligi
      - Quruq (≥ 0.80)       : barcha bandlarda o'rta, tekis spektr

    Band tarkibi (Sentinel-2 B2–B7 analogiyasi)
    --------------------------------------------
      Band 0 → B2 (Ko'k,  490 nm)
      Band 1 → B3 (Yashil, 560 nm)
      Band 2 → B4 (Qizil,  665 nm)
      Band 3 → B8 (NIR,    842 nm)
      Band 4 → B11 (SWIR1, 1610 nm)
      Band 5 → B12 (SWIR2, 2190 nm)

    Parametrlar
    -----------
    H, W : int  — tasvir o'lchami (piksel)
    seed : int  — takrorlanadigan natija uchun tasodifiy urug'

    Qaytaradi
    ---------
    ndarray, shape=(H, W, 6), dtype=float32
        Normallashtirilgan [0, 1] oralig'idagi reflektans qiymatlari
    """
    np.random.seed(seed)
    nx = np.linspace(0, 1, W)
    ny = np.linspace(0, 1, H)
    NX, NY = np.meshgrid(nx, ny)

    print("  [1/3] Perlin fBm noise hisoblanmoqda (256×256×6)...")
    n1  = fbm(NX * 3.5,       NY * 3.5,       6)
    n2  = fbm(NX * 5.2 + 3.1, NY * 5.2 + 1.7, 5)
    n3  = fbm(NX * 7.8 + 6.3, NY * 7.8 + 4.2, 4)
    tex = fbm(NX * 22,        NY * 22,         3) * 0.06   # nozik tekstura

    # Yer qoplami indeksi: [0, 1] oralig'ida
    t = np.clip(n1 * 0.6 + n2 * 0.3 + n3 * 0.1 + 0.5, 0, 1)

    # Har bir sinf uchun spektral imzolar (6 ta band, [0,1] oraliq)
    specs = {
        "water":  (t < 0.13,                [0.05, 0.08, 0.04, 0.02, 0.01, 0.01]),
        "fallow": ((t >= 0.13) & (t < 0.28),[0.25, 0.24, 0.22, 0.20, 0.18, 0.15]),
        "wheat":  ((t >= 0.28) & (t < 0.48),[0.10, 0.14, 0.12, 0.38, 0.22, 0.14]),
        "cotton": ((t >= 0.48) & (t < 0.65),[0.06, 0.11, 0.08, 0.50, 0.25, 0.18]),
        "mixed":  ((t >= 0.65) & (t < 0.80),[0.10, 0.16, 0.12, 0.32, 0.20, 0.14]),
        "dry":    (t >= 0.80,               [0.20, 0.20, 0.18, 0.22, 0.20, 0.16]),
    }

    img = np.zeros((H, W, 6), dtype=np.float32)
    for mask, base in specs.values():
        for b, val in enumerate(base):
            img[:, :, b][mask] = val

    # Realistik tekstura va shovqin qo'shish
    print("  [2/3] Tekstura va shovqin qo'shilmoqda...")
    for b in range(6):
        img[:, :, b] += tex * 0.6
        img[:, :, b] += np.random.normal(0, 0.008, (H, W))
        img[:, :, b]  = gaussian_filter(img[:, :, b], sigma=0.8)

    print("  [3/3] Sahna tayyor.")
    return np.clip(img, 0, 1)


# ==============================================================================
# 2. KO'RINISH YORDAMCHISI
# ==============================================================================

def to_rgb(img: np.ndarray) -> np.ndarray:
    """
    6-bandli multispektral tasvirni RGB ko'rinish uchun konvertatsiya qiladi.

    RGB xaritasi: B4(qizil) → R, B3(yashil) → G, B2(ko'k) → B
    Gamma korreksiyasi (γ=0.5) dinamik diapazonni vizual jihatdan
    muvozanatlash uchun ishlatiladi.

    Parametrlar
    -----------
    img : ndarray, shape=(H, W, 6)

    Qaytaradi
    ---------
    ndarray, shape=(H, W, 3), dtype=float32, qiymatlar [0, 1]
    """
    rgb = img[:, :, [2, 1, 0]].copy()
    rgb = np.power(np.clip(rgb / 0.3, 0, 1), 0.5)
    return np.clip(rgb, 0, 1)


# ==============================================================================
# 3. BUZILISH FUNKSIYALARI
# ==============================================================================

B = 6   # Bandlar soni


def gaussian_noise(img: np.ndarray, sigma: float) -> np.ndarray:
    """
    Qo'shimcha Gaussian (oq) shovqin.

    Atmosfera turbulentligi va sensor elektron shovqinini modellashtiradi.
    Har bir piksel mustaqil N(0, σ²) taqsimotdan qiymat oladi.

    Parametrlar
    -----------
    img   : ndarray, shape=(H, W, 6)
    sigma : float — shovqin standart og'ishi (masalan, 0.02, 0.05, 0.10)
    """
    return np.clip(img + np.random.normal(0, sigma, img.shape), 0, 1)


def blur(img: np.ndarray, sigma: float) -> np.ndarray:
    """
    Gaussian xiralashtirish (defocus yoki atmosfera turbulentligi).

    Har bir band mustaqil ravishda Gaussian yadro bilan konvolюtsiya qilinadi.
    Fazoviy aniqlikni yo'qotish va fokus xatolarini modellashtiradi.

    Parametrlar
    -----------
    img   : ndarray, shape=(H, W, 6)
    sigma : float — xiralashtirish radiusi (masalan, 1, 2, 3)
    """
    out = np.zeros_like(img)
    for b in range(B):
        out[:, :, b] = gaussian_filter(img[:, :, b], sigma=sigma)
    return np.clip(out, 0, 1)


def compression(img: np.ndarray, quality: int) -> np.ndarray:
    """
    JPEG siqish artefaktlari.

    Har bir bandga alohida JPEG siqish tatbiq etiladi. Past quality qiymati
    kuchli siqishni — ya'ni blokli artefaktlar va spektral deformatsiyani
    anglatadi. Masofadan zondlash ma'lumotlarini uzatishda keng tarqalgan.

    Parametrlar
    -----------
    img     : ndarray, shape=(H, W, 6)
    quality : int — JPEG sifat koeffitsienti [1–95]
                    20 → kuchli siqish, 60 → o'rtacha siqish
    """
    out = np.zeros_like(img)
    for b in range(B):
        u8  = (img[:, :, b] * 255).astype(np.uint8)
        pil = Image.fromarray(u8, mode='L')
        buf = io.BytesIO()
        pil.save(buf, format='JPEG', quality=quality)
        buf.seek(0)
        out[:, :, b] = np.array(Image.open(buf), dtype=float) / 255.0
    return np.clip(out, 0, 1)


def stripe_noise(img: np.ndarray, sigma: float) -> np.ndarray:
    """
    Vertikal chiziqli shovqin (sensor noto'g'riligi).

    Real multispektral sensorchuvalarda ustun (column) bo'yicha notekis
    sezgirlik tufayli paydo bo'ladigan chiziqli artefaktlarni modellashtiradi.
    Har bir ustun uchun tasodifiy offset qo'shiladi, ammo qator bo'yicha
    konstantlik saqlanadi.

    Parametrlar
    -----------
    img   : ndarray, shape=(H, W, 6)
    sigma : float — chiziq amplitudasi standart og'ishi
    """
    out = img.copy()
    H, W = img.shape[:2]
    for b in range(B):
        stripes = np.random.normal(0, sigma, (1, W))
        out[:, :, b] = np.clip(out[:, :, b] + np.repeat(stripes, H, axis=0), 0, 1)
    return out


def salt_pepper(img: np.ndarray, amount: float) -> np.ndarray:
    """
    Tuz-murch (impulsiv) shovqin.

    Kosmik nurlanish yoki sensor nosozligi natijasida ayrim piksellarning
    ekstremal qiymatlarga o'zgarishini modellashtiradi. Piksellarning
    `amount` ulushi 0 (murch) yoki 1 (tuz) qiymatiga o'zgartiriladi.

    Parametrlar
    -----------
    img    : ndarray, shape=(H, W, 6)
    amount : float — buzilgan piksellar ulushi [0, 1]
                     0.02 → 2% piksel buzilgan
    """
    out = img.copy()
    H, W = img.shape[:2]
    n = int(amount * H * W)
    r, c = np.random.randint(0, H, n), np.random.randint(0, W, n)
    out[r, c, :] = 1.0
    r, c = np.random.randint(0, H, n), np.random.randint(0, W, n)
    out[r, c, :] = 0.0
    return np.clip(out, 0, 1)


# ==============================================================================
# 4. SIFAT METRIKALARI
# ==============================================================================

def compute_psnr(ref: np.ndarray, img: np.ndarray) -> float:
    """
    PSNR — Peak Signal-to-Noise Ratio (dB).

    Piksel darajasidagi o'rtacha kvadratik xatoni (MSE) logarifmik
    shkalada ifodalaydi. Har bir band uchun alohida hisoblanib, o'rtacha
    qiymat qaytariladi.

        PSNR = 10 · log₁₀(MAX² / MSE)

    bu yerda MAX = 1.0 (normallashtirilgan tasvir).

    Baholash shkalasi
    -----------------
    PSNR > 40 dB  → a'lo  (ko'z bilan deyarli farqlanmaydi)
    30–40 dB      → yaxshi
    < 30 dB       → qoniqarsiz

    Parametrlar
    -----------
    ref, img : ndarray, shape=(H, W, B), qiymatlar [0, 1]

    Qaytaradi
    ---------
    float : o'rtacha PSNR (dB)
    """
    vals = []
    for b in range(ref.shape[2]):
        mse = np.mean((ref[:, :, b] - img[:, :, b]) ** 2)
        vals.append(100.0 if mse == 0 else 10 * np.log10(1.0 / mse))
    return float(np.mean(vals))


def compute_ssim(ref: np.ndarray, img: np.ndarray) -> float:
    """
    SSIM — Structural Similarity Index (0–1).

    Strukturaviy o'xshashlikni uch komponent orqali baholaydi:
      - Yorug'lik (luminance)  l(x,y)
      - Kontrast (contrast)    c(x,y)
      - Struktura (structure)  s(x,y)

        SSIM(x, y) = l(x,y)^α · c(x,y)^β · s(x,y)^γ

    Inson ko'zining idrokiga PSNR ga qaraganda ancha yaqin.
    SSIM = 1 → ideal mos kelish.

    Parametrlar
    -----------
    ref, img : ndarray, shape=(H, W, B), qiymatlar [0, 1]

    Qaytaradi
    ---------
    float : o'rtacha SSIM barcha bandlar bo'yicha
    """
    vals = []
    for b in range(ref.shape[2]):
        val = ssim_func(
            ref[:, :, b], img[:, :, b],
            data_range=1.0,
            gaussian_weights=True,
            use_sample_covariance=False,
        )
        vals.append(val)
    return float(np.mean(vals))


def compute_sam(ref: np.ndarray, img: np.ndarray) -> float:
    """
    SAM — Spectral Angle Mapper (daraja).

    Remote sensing uchun maxsus ishlab chiqilgan metrika.
    Har bir pikseldagi referens va buzilgan spektral vektorlar
    orasidagi burchakni hisoblaydi:

        SAM = arccos( ⟨x, y⟩ / (‖x‖ · ‖y‖) )  [daraja]

    SAM → 0° : spektral imzo to'liq saqlanган
    SAM ko'p : spektral sinflanish xatoligi ehtimoli yuqori

    Foyda: spektral shaklni to'g'ri baholaydi, intensivlik o'zgarishiga
    befarq (scale-invariant).

    Parametrlar
    -----------
    ref, img : ndarray, shape=(H, W, B)

    Qaytaradi
    ---------
    float : o'rtacha SAM (daraja)
    """
    dot      = np.sum(ref * img, axis=2)
    norm_ref = np.linalg.norm(ref, axis=2)
    norm_img = np.linalg.norm(img, axis=2)
    cos_a    = np.clip(dot / (norm_ref * norm_img + 1e-10), -1.0, 1.0)
    return float(np.mean(np.arccos(cos_a) * 180.0 / np.pi))


def compute_ergas(ref: np.ndarray, img: np.ndarray, ratio: float = 1.0) -> float:
    """
    ERGAS — Erreur Relative Globale Adimensionnelle de Synthèse.

    Pansharpening va data fusion sifatini baholashda standart metrika.
    Har bir bandning RMSE sini o'sha bandning o'rtacha qiymatiga
    normallaydi — bu har xil intensivlikdagi bandlarni tenglashtiradi:

        ERGAS = (h/l) · 100 · √( (1/N) · Σ (RMSE_k / μ_k)² )

    bu yerda h/l — fazoviy aniqlik nisbati (ushbu ishda = 1).

    Baholash shkalasi
    -----------------
    ERGAS < 3  → a'lo
    3–5        → yaxshi
    > 5        → qoniqarsiz

    Parametrlar
    -----------
    ref, img : ndarray, shape=(H, W, B)
    ratio    : float — h/l nisbat (default 1.0)

    Qaytaradi
    ---------
    float : ERGAS qiymati
    """
    B_ = ref.shape[2]
    terms = []
    for b in range(B_):
        rmse = np.sqrt(np.mean((ref[:, :, b] - img[:, :, b]) ** 2))
        mu   = np.mean(ref[:, :, b])
        if mu > 1e-10:
            terms.append((rmse / mu) ** 2)
    return float(ratio * 100.0 * np.sqrt(np.mean(terms))) if terms else 0.0


def compute_snr(ref: np.ndarray, img: np.ndarray) -> float:
    """
    SNR — Signal-to-Noise Ratio (dB).

    Signal energiyasini shovqin energiyasiga nisbatini hisoblaydi.
    PSNR dan farqi: referens signal energiyasiga normallaydi
    (maksimum qiymatga emas):

        SNR = 10 · log₁₀( Σx² / Σ(x−y)² )

    Bu metrika sensor kalibratsiyasi va radiometrik tahlil uchun
    muhim — chunki past intensivlikli bandlardagi shovqin ta'sirini
    to'g'riroq aks ettiradi.

    Parametrlar
    -----------
    ref, img : ndarray, shape=(H, W, B)

    Qaytaradi
    ---------
    float : o'rtacha SNR (dB)
    """
    vals = []
    for b in range(ref.shape[2]):
        signal_power = np.sum(ref[:, :, b] ** 2)
        noise_power  = np.sum((ref[:, :, b] - img[:, :, b]) ** 2)
        if noise_power < 1e-20:
            vals.append(100.0)
        else:
            vals.append(10.0 * np.log10(signal_power / noise_power))
    return float(np.mean(vals))


def compute_brisque_approx(img: np.ndarray) -> float:
    """
    BRISQUE (taxminiy) — Blind/Referenceless Image Spatial Quality Evaluator.

    To'liq BRISQUE modeli SVM klassifikatorini talab qiladi (libsvm).
    Ushbu amalgamda statistik xususiyatlarga asoslangan soddalashtirilgan
    versiya ishlatiladi:

      1. MSCN (Mean Subtracted Contrast Normalized) koeffitsiyentlari
         Gauss taqsimotidan og'ishini o'lchaydi (kurtosis + skewness)
      2. Har bir band uchun o'rtacha qiymat hisoblanadi
      3. Barcha bandlar bo'yicha o'rtacha qaytariladi

    BRISQUE past qiymati → yuqori sifat (etalon ≈ 15–25)
    BRISQUE yuqori qiymati → past sifat

    Eslatma: Bu referenssiz (no-reference, blind) metrika — etalon tasvir
    talab qilinmaydi.

    Parametrlar
    -----------
    img : ndarray, shape=(H, W, B), qiymatlar [0, 1]

    Qaytaradi
    ---------
    float : taxminiy BRISQUE bali
    """
    scores = []
    for b in range(img.shape[2]):
        band = img[:, :, b].astype(np.float64)
        # MSCN hisoblash
        mu      = gaussian_filter(band, sigma=7.0)
        mu_sq   = gaussian_filter(band ** 2, sigma=7.0)
        sigma   = np.sqrt(np.abs(mu_sq - mu ** 2))
        mscn    = (band - mu) / (sigma + 1.0)
        # Statistik xususiyatlar
        kurt    = float(np.mean(mscn ** 4))          # kurtosis
        skew    = float(abs(np.mean(mscn ** 3)))     # |skewness|
        score   = (kurt - 3.0) ** 2 + skew ** 2      # Gauss normadan og'ish
        scores.append(score)
    return float(np.mean(scores))


def compute_all_metrics(ref: np.ndarray, img: np.ndarray) -> dict:
    """
    Barcha 6 ta metrikani hisoblaydi va lug'at qaytaradi.

    Parametrlar
    -----------
    ref, img : ndarray, shape=(H, W, 6)

    Qaytaradi
    ---------
    dict : {'PSNR': float, 'SSIM': float, 'SAM': float,
            'ERGAS': float, 'SNR': float, 'BRISQUE': float}
    """
    return {
        "PSNR"   : compute_psnr(ref, img),
        "SSIM"   : compute_ssim(ref, img),
        "SAM"    : compute_sam(ref, img),
        "ERGAS"  : compute_ergas(ref, img),
        "SNR"    : compute_snr(ref, img),
        "BRISQUE": compute_brisque_approx(img),
    }


# ==============================================================================
# 5. BUZILISH HOLATLARI
# ==============================================================================

def build_cases(scene: np.ndarray) -> list:
    """
    13 ta buzilish variantini tayyorlaydi.

    Qaytaradi
    ---------
    list of tuples: (sarlavha, tasvir, param, tur)
      tur kodlari: None=etalon, 'g'=gaussian, 'b'=blur,
                   'k'=kompressiya, 's'=stripe, 't'=tuz-murch
    """
    print("Buzilishlar hisoblanmoqda...")
    return [
        ("ETALON",               scene,                         None,  None),
        ("Gaussian (σ=0.02)",    gaussian_noise(scene, 0.02),   0.02,  "g"),
        ("Gaussian (σ=0.05)",    gaussian_noise(scene, 0.05),   0.05,  "g"),
        ("Gaussian (σ=0.10)",    gaussian_noise(scene, 0.10),   0.10,  "g"),
        ("Blur (σ=1)",           blur(scene, 1),                1,     "b"),
        ("Blur (σ=2)",           blur(scene, 2),                2,     "b"),
        ("Blur (σ=3)",           blur(scene, 3),                3,     "b"),
        ("Kompressiya (20%)",    compression(scene, 20),        20,    "k"),
        ("Kompressiya (40%)",    compression(scene, 40),        40,    "k"),
        ("Kompressiya (60%)",    compression(scene, 60),        60,    "k"),
        ("Stripe (σ=0.02)",      stripe_noise(scene, 0.02),     0.02,  "s"),
        ("Stripe (σ=0.05)",      stripe_noise(scene, 0.05),     0.05,  "s"),
        ("Tuz-Murch (p=0.02)",   salt_pepper(scene, 0.02),      0.02,  "t"),
    ]


# ==============================================================================
# 6. VIZUALIZATSIYA FUNKSIYALARI
# ==============================================================================

# Rang palitasi
BG     = "#0f1117"
WHITE  = "#e8eaf6"
MUTED  = "#7986cb"
GREEN  = "#81c784"
AMBER  = "#ffb74d"
RED    = "#ef5350"

KIND_COLOR = {
    None: "#64b5f6",
    "g" : "#ef5350",
    "b" : "#42a5f5",
    "k" : "#ffa726",
    "s" : "#26c6da",
    "t" : "#ab47bc",
}

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "text.color" : WHITE,
})


def plot_distortions(cases: list, scene: np.ndarray) -> None:
    """
    3×5 panel: barcha buzilgan tasvirlarni RGB ko'rinishda chizadi.
    Har bir panelda PSNR va SAM qiymatlari ko'rsatiladi.
    Fayl: results/all_distortions.png
    """
    print("  Buzilishlar paneli chizilmoqda...")
    fig, axes = plt.subplots(3, 5, figsize=(22, 14), facecolor=BG)
    fig.subplots_adjust(left=0.02, right=0.98, top=0.92, bottom=0.05,
                        hspace=0.45, wspace=0.05)

    for idx, (title, img_arr, param, kind) in enumerate(cases):
        if idx >= 15:
            break
        row, col = divmod(idx, 5)
        ax  = axes[row, col]
        rgb = to_rgb(img_arr)
        ax.imshow(rgb, aspect="equal", interpolation="bilinear")
        ax.set_xticks([])
        ax.set_yticks([])
        color = KIND_COLOR.get(kind, MUTED)
        for spine in ax.spines.values():
            spine.set_edgecolor(color)
            spine.set_linewidth(1.8)
        ax.set_title(title, color=color, fontsize=9, fontweight="bold", pad=4)
        if kind is not None:
            p = compute_psnr(scene, img_arr)
            s = compute_sam(scene, img_arr)
            psnr_c = GREEN if p >= 40 else (AMBER if p >= 30 else RED)
            ax.text(0.5, -0.03, f"PSNR {p:.1f} dB  |  SAM {s:.2f}°",
                    transform=ax.transAxes, ha="center", va="top",
                    fontsize=7.5, color=MUTED, fontfamily="monospace")
            ax.text(0.97, 0.97, f"{p:.0f}",
                    transform=ax.transAxes, ha="right", va="top",
                    fontsize=8.5, fontweight="bold", color=psnr_c,
                    bbox=dict(boxstyle="round,pad=0.25", facecolor="#00000099",
                              edgecolor=psnr_c, linewidth=0.8))
        else:
            ax.text(0.5, 0.5, "ETALON\n(Reference)",
                    transform=ax.transAxes, ha="center", va="center",
                    fontsize=10, fontweight="bold", color=color, alpha=0.15)

    axes[2, 3].set_visible(False)
    axes[2, 4].set_visible(False)

    fig.text(0.5, 0.96,
             "Sintetik Multispektral Tasvir — Buzilish Turlari Tahlili",
             ha="center", fontsize=14, fontweight="bold", color=WHITE)
    fig.text(0.5, 0.945,
             "6-band Sentinel-2 sahnasi (Perlin fBm)  ·  RGB ko'rinish (B4–B3–B2)",
             ha="center", fontsize=8.5, color=MUTED)

    legend_items = [
        ("#64b5f6", "Etalon"), ("#ef5350", "Gaussian"),
        ("#42a5f5", "Blur"),   ("#ffa726", "Kompressiya"),
        ("#26c6da", "Stripe"), ("#ab47bc", "Tuz-Murch"),
    ]
    x = 0.18
    for clr, lbl in legend_items:
        fig.text(x,          0.025, "■",  color=clr,  fontsize=11, ha="center")
        fig.text(x + 0.018,  0.025, lbl, color=MUTED, fontsize=8,
                 ha="left", va="center")
        x += 0.13

    plt.savefig(OUT / "all_distortions.png", dpi=160,
                bbox_inches="tight", facecolor=BG)
    plt.close()
    print("  → results/all_distortions.png saqlandi")


def plot_metrics_heatmap(df: pd.DataFrame) -> None:
    """
    Samaradorlik matritsasi — heatmap.

    Har bir metrikani [0, 1] oralig'iga normallaydi va
    buzilish × metrika issiqlik xaritasini chizadi.
    Fayl: results/metrics_heatmap.png
    """
    print("  Samaradorlik matritsasi (heatmap) chizilmoqda...")
    metrics = ["PSNR", "SSIM", "SAM", "ERGAS", "SNR", "BRISQUE"]
    df_plot = df[df["Tur"] != "etalon"].copy()
    pivot   = df_plot.set_index("Sarlavha")[metrics]

    # Normallash: yuqori qiymat = yaxshi (PSNR, SSIM, SNR)
    # Teskari: SAM, ERGAS, BRISQUE uchun past = yaxshi
    norm = pivot.copy()
    for col in metrics:
        mn, mx = pivot[col].min(), pivot[col].max()
        if mx > mn:
            if col in ("SAM", "ERGAS", "BRISQUE"):
                norm[col] = 1.0 - (pivot[col] - mn) / (mx - mn)
            else:
                norm[col] = (pivot[col] - mn) / (mx - mn)
        else:
            norm[col] = 1.0

    cmap = LinearSegmentedColormap.from_list(
        "quality", ["#ef5350", "#ffb74d", "#81c784"], N=256
    )

    fig, ax = plt.subplots(figsize=(14, 9), facecolor=BG)
    im = ax.imshow(norm.values, cmap=cmap, aspect="auto", vmin=0, vmax=1)

    ax.set_xticks(range(len(metrics)))
    ax.set_xticklabels(metrics, color=WHITE, fontsize=11, fontweight="bold")
    ax.set_yticks(range(len(norm)))
    ax.set_yticklabels(norm.index, color=WHITE, fontsize=8.5)
    ax.tick_params(colors=WHITE)
    ax.set_facecolor(BG)

    # Qiymatlarni katakchalarga yozish
    for i in range(len(norm)):
        for j, col in enumerate(metrics):
            raw = pivot.iloc[i, j]
            fmt = f"{raw:.1f}" if col in ("PSNR", "SNR") else f"{raw:.3f}"
            ax.text(j, i, fmt, ha="center", va="center",
                    fontsize=7, color="white", fontweight="bold")

    cbar = fig.colorbar(im, ax=ax, fraction=0.02, pad=0.02)
    cbar.ax.yaxis.set_tick_params(color=WHITE)
    cbar.set_label("Normallashtirilgan sifat (1 = yaxshi)", color=WHITE, fontsize=9)
    plt.setp(cbar.ax.yaxis.get_ticklabels(), color=WHITE)

    ax.set_title("Samaradorlik Matritsasi: Buzilish × Metrika",
                 color=WHITE, fontsize=14, fontweight="bold", pad=16)
    ax.set_xlabel("Metrika", color=WHITE, fontsize=11)
    ax.set_ylabel("Buzilish varianti", color=WHITE, fontsize=11)

    for spine in ax.spines.values():
        spine.set_edgecolor(MUTED)

    plt.tight_layout()
    plt.savefig(OUT / "metrics_heatmap.png", dpi=160,
                bbox_inches="tight", facecolor=BG)
    plt.close()
    print("  → results/metrics_heatmap.png saqlandi")


def plot_metrics_analysis(df: pd.DataFrame) -> None:
    """
    Har bir metrika bo'yicha tahlil grafiklari (2×3 panel).

    Buzilish turi bo'yicha ranglanган nöqtali-chiziqli grafiklar.
    Fayl: results/metrics_analysis.png
    """
    print("  Metrika tahlil grafiklari chizilmoqda...")
    metrics     = ["PSNR", "SSIM", "SAM", "ERGAS", "SNR", "BRISQUE"]
    metric_info = {
        "PSNR"   : ("dB",  True,  "> 40 a'lo"),
        "SSIM"   : ("",    True,  "→ 1 ideal"),
        "SAM"    : ("°",   False, "→ 0 ideal"),
        "ERGAS"  : ("",    False, "< 3 a'lo"),
        "SNR"    : ("dB",  True,  "yuqori = yaxshi"),
        "BRISQUE": ("",    False, "past = yaxshi"),
    }
    tur_label = {
        "g": "Gaussian", "b": "Blur",
        "k": "Kompressiya", "s": "Stripe", "t": "Tuz-Murch",
    }
    tur_color = {
        "g": "#ef5350", "b": "#42a5f5",
        "k": "#ffa726", "s": "#26c6da", "t": "#ab47bc",
    }

    df_sub = df[df["Tur"] != "etalon"].copy()

    fig, axes = plt.subplots(2, 3, figsize=(18, 11), facecolor=BG)
    fig.subplots_adjust(hspace=0.45, wspace=0.35, top=0.90, bottom=0.08)

    for ax, metric in zip(axes.flat, metrics):
        ax.set_facecolor("#1a1d27")
        for spine in ax.spines.values():
            spine.set_edgecolor(MUTED)
        ax.tick_params(colors=WHITE, labelsize=8)

        for tur, group in df_sub.groupby("Tur"):
            color = tur_color.get(tur, MUTED)
            label = tur_label.get(tur, tur)
            xs = range(len(group))
            ax.plot(xs, group[metric], "o-", color=color, linewidth=1.8,
                    markersize=6, label=label, alpha=0.9)
            for x, (_, row) in enumerate(group.iterrows()):
                val = row[metric]
                fmt = f"{val:.1f}" if metric in ("PSNR", "SNR") else f"{val:.3f}"
                ax.text(x, val, fmt, ha="center", va="bottom",
                        fontsize=6.5, color=color, alpha=0.8)

        unit, higher_better, hint = metric_info[metric]
        ax.set_title(f"{metric}  [{unit}]  {hint}" if unit else f"{metric}  {hint}",
                     color=WHITE, fontsize=10, fontweight="bold")
        ax.set_xlabel("Variant indeksi", color=MUTED, fontsize=8)
        ax.set_ylabel(metric, color=MUTED, fontsize=8)
        ax.legend(fontsize=7, framealpha=0.3,
                  labelcolor=WHITE, facecolor="#2a2d3a")
        ax.grid(True, color=MUTED, alpha=0.2, linestyle="--")

    fig.text(0.5, 0.95,
             "Metrikalar bo'yicha Buzilish Tahlili",
             ha="center", fontsize=14, fontweight="bold", color=WHITE)
    fig.text(0.5, 0.935,
             "Har bir rang — buzilish turi  ·  Har bir nuqta — intensivlik varianti",
             ha="center", fontsize=8.5, color=MUTED)

    plt.savefig(OUT / "metrics_analysis.png", dpi=160,
                bbox_inches="tight", facecolor=BG)
    plt.close()
    print("  → results/metrics_analysis.png saqlandi")


# ==============================================================================
# 7. ASOSIY DASTUR
# ==============================================================================

def main() -> None:
    """
    To'liq metodologiya quvuri (pipeline):

      1. Sahna generatsiyasi
      2. Buzilishlar hisoblash
      3. Barcha metrikalar hisoblash
      4. Grafik vizualizatsiya
      5. CSV va NPY saqlash
    """
    print("=" * 70)
    print("MULTISPEKTRAL TASVIR SIFAT BAHOLASH — TO'LIQ METODOLOGIYA")
    print("=" * 70)

    # ── 1. Sahna ──────────────────────────────────────────────────────────────
    print("\n[1/5] Sintetik sahna generatsiyasi (256×256×6)...")
    scene = generate_scene(H=256, W=256, seed=42)

    # ── 2. Buzilishlar ────────────────────────────────────────────────────────
    print("\n[2/5] Buzilishlar yaratilmoqda...")
    cases = build_cases(scene)

    # ── 3. Metrikalar hisoblash ───────────────────────────────────────────────
    print("\n[3/5] Barcha metrikalar hisoblanmoqda...")
    rows = []
    for title, img_arr, param, kind in cases:
        tur = kind if kind is not None else "etalon"
        print(f"  ▶ {title:25s} ", end="", flush=True)
        if kind is None:
            metrics = {
                "PSNR"   : 100.0,
                "SSIM"   : 1.0,
                "SAM"    : 0.0,
                "ERGAS"  : 0.0,
                "SNR"    : 100.0,
                "BRISQUE": compute_brisque_approx(img_arr),
            }
        else:
            metrics = compute_all_metrics(scene, img_arr)
        print(f"PSNR={metrics['PSNR']:.1f}  SSIM={metrics['SSIM']:.4f}  "
              f"SAM={metrics['SAM']:.2f}°  ERGAS={metrics['ERGAS']:.2f}  "
              f"SNR={metrics['SNR']:.1f}  BRISQUE={metrics['BRISQUE']:.2f}")
        rows.append({"Sarlavha": title, "Tur": tur, "Param": param, **metrics})

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "metrics_table.csv", index=False, float_format="%.4f")
    print(f"\n  → results/metrics_table.csv saqlandi ({len(df)} qator)")

    # ── 4. Vizualizatsiya ─────────────────────────────────────────────────────
    print("\n[4/5] Grafiklar chizilmoqda...")
    plot_distortions(cases, scene)
    plot_metrics_heatmap(df)
    plot_metrics_analysis(df)

    # ── 5. NPY saqlash ────────────────────────────────────────────────────────
    print("\n[5/5] NPY massivlar saqlanmoqda...")
    npy_map = {
        "etalon"      : cases[0][1],
        "gaussian_002": cases[1][1],
        "gaussian_005": cases[2][1],
        "gaussian_010": cases[3][1],
        "blur_1"      : cases[4][1],
        "blur_2"      : cases[5][1],
        "blur_3"      : cases[6][1],
        "compress_20" : cases[7][1],
        "compress_40" : cases[8][1],
        "compress_60" : cases[9][1],
        "stripe_002"  : cases[10][1],
        "stripe_005"  : cases[11][1],
        "salt_pepper" : cases[12][1],
    }
    for name, arr in npy_map.items():
        np.save(OUT / "npy" / f"{name}.npy", arr)
    print(f"  → results/npy/ ({len(npy_map)} fayl saqlandi)")

    # ── Yakuniy natijalar jadvali ─────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("YAKUNIY METRIKALAR JADVALI")
    print("=" * 70)
    pd.set_option("display.max_columns", 10)
    pd.set_option("display.width", 120)
    pd.set_option("display.float_format", "{:.4f}".format)
    print(df[["Sarlavha", "PSNR", "SSIM", "SAM", "ERGAS", "SNR", "BRISQUE"]]
          .to_string(index=False))

    print("\n" + "=" * 70)
    print("BARCHA FAYLLAR SAQLANDI:")
    print(f"  results/all_distortions.png  — buzilgan tasvirlar paneli")
    print(f"  results/metrics_heatmap.png  — samaradorlik matritsasi")
    print(f"  results/metrics_analysis.png — metrika tahlil grafiklari")
    print(f"  results/metrics_table.csv    — barcha metrikalar jadvali")
    print(f"  results/npy/                 — NPY massivlar (13 fayl)")
    print("=" * 70)


if __name__ == "__main__":
    main()
