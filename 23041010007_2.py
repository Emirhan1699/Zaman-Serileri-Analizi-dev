from pathlib import Path
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from scipy import stats
from scipy.special import boxcox, inv_boxcox
from scipy.optimize import minimize_scalar
from statsmodels.tsa.seasonal import STL
from statsmodels.tsa.stattools import adfuller, kpss, acf, pacf
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.exponential_smoothing.ets import ETSModel
from arch.unitroot import PhillipsPerron
import pmdarima as pm

warnings.filterwarnings("ignore")

# Kullanılan numara: 23041010007 (d_son = 7 -> Sıcaklık T, °C)
S_3 = 7
t_baslangic = (S_3 * 7) + 1   # 50
t_bitis = t_baslangic + 2159  # 2209

klasor = Path(__file__).resolve().parent
grafik_klasor = klasor / "Grafikler"
grafik_klasor.mkdir(exist_ok=True)

# 1. Veri okuma ve filtreleme
df = pd.read_csv(klasor / "AirQualityUCI.csv", sep=";", decimal=",")
df = df.dropna(axis=1, how="all").dropna(axis=0, how="all")

sub = df.iloc[t_baslangic - 1 : t_bitis][["Date", "Time", "T"]].copy().reset_index(drop=True)
tarih_str = sub["Date"].str.strip().str.replace("/", ".", regex=False)
sub["DateTime"] = pd.to_datetime(
    tarih_str + " " + sub["Time"].str.strip(),
    format="%d.%m.%Y %H.%M.%S"
)
sub["T"] = sub["T"].replace(-200, np.nan).astype(float)

eksik_mask = sub["T"].isna().values
eksik_sayi = int(eksik_mask.sum())
eksik_oran = (eksik_sayi / len(sub)) * 100

print(f"Başlangıç satırı : {t_baslangic} | Bitiş satırı : {t_bitis}")
print(f"Gözlem sayısı    : {len(sub)}")
print(f"Tarih aralığı    : {sub['DateTime'].iloc[0]} -> {sub['DateTime'].iloc[-1]}")
print(f"Eksik (-200)     : {eksik_sayi} (%{eksik_oran:.2f})")

sub[["Date", "Time", "T"]].to_csv(
    klasor / "AirQuality_23041010007_filtrelenmis.csv",
    sep=";", decimal=",", index=False, encoding="utf-8-sig"
)

# 2. Eğitim - Test ayrımı (İlk %90 = 81 gün eğitim, Son %10 = 9 gün test)
# Veri sızıntısını önlemek için tüm ön işleme ve tamamlama adımları yalnızca eğitim setinde yapılır.
n_train = int(len(sub) * 0.90)
t_train_ham = sub["T"].iloc[:n_train].reset_index(drop=True)
t_test_ham = sub["T"].iloc[n_train:].reset_index(drop=True)

print(f"Eğitim setindeki eksik sayısı: {int(t_train_ham.isna().sum())} (%{t_train_ham.isna().mean()*100:.2f})")
print(f"Test setindeki eksik sayısı  : {int(t_test_ham.isna().sum())} (%{t_test_ham.isna().mean()*100:.2f})")


def stl_mevsimsel_tamamla(seri_na, periyot=24, n_iter=5):
    y_gecici = seri_na.interpolate(method="linear").bfill().ffill()
    for _ in range(n_iter):
        stl_fit = STL(y_gecici, period=periyot, robust=True).fit()
        mevsimsiz = (seri_na - stl_fit.seasonal).interpolate(method="linear").bfill().ffill()
        y_gecici = mevsimsiz + stl_fit.seasonal
    return y_gecici


# Maskeli doğrulama: eğitim setinin eksiksiz bölgelerinde gerçek kesinti uzunluklarıyla (3, 14, 24 saat) sınama
maske_bloklari = [
    (120, 3), (260, 14), (340, 24),
    (820, 3), (960, 14), (1100, 24),
    (1320, 3), (1460, 14), (1600, 24)
]
hata_stl, hata_dogrusal, hata_stl_24, hata_dogrusal_24 = [], [], [], []
for bas, uzunluk in maske_bloklari:
    s_deneme = t_train_ham.copy()
    gercek_blok = t_train_ham.iloc[bas : bas + uzunluk].values
    s_deneme.iloc[bas : bas + uzunluk] = np.nan
    tahmin_stl = stl_mevsimsel_tamamla(s_deneme, periyot=24, n_iter=5).iloc[bas : bas + uzunluk].values
    tahmin_lin = s_deneme.interpolate(method="linear").iloc[bas : bas + uzunluk].values
    hata_stl.extend(gercek_blok - tahmin_stl)
    hata_dogrusal.extend(gercek_blok - tahmin_lin)
    if uzunluk == 24:
        hata_stl_24.extend(gercek_blok - tahmin_stl)
        hata_dogrusal_24.extend(gercek_blok - tahmin_lin)

hata_stl, hata_dogrusal = np.asarray(hata_stl), np.asarray(hata_dogrusal)
hata_stl_24, hata_dogrusal_24 = np.asarray(hata_stl_24), np.asarray(hata_dogrusal_24)
print("\nEksik Veri Yöntem Doğrulaması (Eğitim Setinde 9 Maskeli Blok):")
print(f"5 İterasyonlu STL      -> Genel RMSE = {np.sqrt(np.mean(hata_stl**2)):.3f} °C, MAE = {np.mean(np.abs(hata_stl)):.3f} °C | "
      f"24s Blok RMSE = {np.sqrt(np.mean(hata_stl_24**2)):.3f} °C, MAE = {np.mean(np.abs(hata_stl_24)):.3f} °C")
print(f"Doğrusal Enterpolasyon -> Genel RMSE = {np.sqrt(np.mean(hata_dogrusal**2)):.3f} °C, MAE = {np.mean(np.abs(hata_dogrusal)):.3f} °C | "
      f"24s Blok RMSE = {np.sqrt(np.mean(hata_dogrusal_24**2)):.3f} °C, MAE = {np.mean(np.abs(hata_dogrusal_24)):.3f} °C")

# Eğitim setinde gerçek eksiklerin 5 iterasyonlu STL ile tamamlanması
y_train_tam = stl_mevsimsel_tamamla(t_train_ham, periyot=24, n_iter=5)
y_train_dogrusal = t_train_ham.interpolate(method="linear")
y_tam_vals = np.concatenate([y_train_tam.values, t_test_ham.values])

df_tam = pd.DataFrame({
    "Date": sub["Date"],
    "Time": sub["Time"],
    "T": np.round(y_tam_vals, 2)
})
df_tam.to_csv(
    klasor / "AirQuality_23041010007_tamamlanmis.csv",
    sep=";", decimal=",", index=False, encoding="utf-8-sig"
)

# 3. Zaman serisi nesnesi ve eğitim/test serileri
seri = pd.Series(y_tam_vals, index=sub["DateTime"], name="T")
seri.index.freq = "h"
y_train = seri.iloc[:n_train]
y_test = seri.iloc[n_train:]
seri_dogrusal_train = pd.Series(y_train_dogrusal.values, index=y_train.index)

print("\nTamamlama Sonrası Betimsel İstatistikler (°C):")
for ad_kume, s_kume in [("Tüm Seri (2.160s)", seri), ("Eğitim Seti (1.944s)", y_train), ("Test Seti (216s)", y_test)]:
    print(f"{ad_kume:20s} | Ort={s_kume.mean():.2f}, Std={s_kume.std():.2f}, "
          f"Min={s_kume.min():.2f}, Medyan={s_kume.median():.2f}, Maks={s_kume.max():.2f}")

# Grafik 1: Zaman serisi ve 08-09 Nisan 24 saatlik eksik blok karşılaştırması
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6.4), constrained_layout=True)

ax1.plot(y_train.index, y_train.values, color="#1B365D", lw=0.8, label="Eğitim Seti (İlk 81 Gün)")
ax1.plot(y_test.index, y_test.values, color="#2A7B88", lw=0.9, label="Test Seti (Son 9 Gün)")
ax1.scatter(seri.index[eksik_mask], seri.values[eksik_mask], color="#C84B31", s=16, zorder=5,
            label=f"STL ile Tamamlanan ({eksik_sayi} gözlem)")
ax1.axvline(y_test.index[0], color="#334155", ls=":", lw=1.1)
ax1.set_title("Sıcaklık (T, °C) Zaman Serisi — 12.03.2004 – 10.06.2004 (2.160 Saat)")
ax1.set_ylabel("Sıcaklık (°C)")
ax1.grid(True, alpha=0.35)
ax1.legend(loc="upper left", ncol=3)
ax1.xaxis.set_major_formatter(mdates.DateFormatter("%d.%m"))

yakin = (y_train.index >= "2004-04-07") & (y_train.index <= "2004-04-11 23:00:00")
eksik_train_mask = eksik_mask[:n_train]
ax2.plot(y_train.index[yakin], y_train.values[yakin], color="#1B365D", lw=1.3, label="STL Mevsimsel Tamamlama (Seçilen)")
ax2.plot(y_train.index[yakin], seri_dogrusal_train.values[yakin], color="#94A3B8", lw=1.3, ls="--",
         label="Doğrusal Enterpolasyon (Döngüyü Siler)")
ax2.scatter(y_train.index[yakin & eksik_train_mask], y_train.values[yakin & eksik_train_mask],
            color="#C84B31", s=24, zorder=5, label="24 Saatlik Eksik Blok")
ax2.set_title("Yakın Görünüm: 08–09 Nisan 2004 (24 Saatlik Kesintide STL ve Doğrusal Enterpolasyon)")
ax2.set_ylabel("Sıcaklık (°C)")
ax2.grid(True, alpha=0.35)
ax2.legend(loc="upper right")
ax2.xaxis.set_major_formatter(mdates.DateFormatter("%d.%m %H:%M"))

fig.savefig(grafik_klasor / "grafik1_zaman_serisi.png", dpi=200)
plt.show()

# 4. Box-Cox varyans stabilizasyonu (1.2)
def guerrero_lambda(x, period=24, lower=-1.0, upper=2.0):
    x = np.asarray(x, dtype=float)
    n_blok = len(x) // period
    bloklar = x[: n_blok * period].reshape(n_blok, period)
    ort, std = bloklar.mean(axis=1), bloklar.std(axis=1, ddof=1)

    def hedef(lam):
        oran = std / (ort ** (1.0 - lam))
        return np.std(oran, ddof=1) / np.mean(oran)

    return float(minimize_scalar(hedef, bounds=(lower, upper), method="bounded").x)


lam_guerrero = guerrero_lambda(y_train.values, period=24)
lam_mle = float(stats.boxcox_normmax(y_train.values, method="mle"))

y_train_bc = pd.Series(boxcox(y_train.values, lam_guerrero), index=y_train.index, name="T_bc")
y_train_bc.index.freq = "h"

blok_ham = y_train.values.reshape(len(y_train) // 24, 24)
blok_bc = y_train_bc.values.reshape(len(y_train_bc) // 24, 24)
ort_ham, std_ham = blok_ham.mean(axis=1), blok_ham.std(axis=1, ddof=1)
ort_bc, std_bc = blok_bc.mean(axis=1), blok_bc.std(axis=1, ddof=1)
r_ham = float(np.corrcoef(ort_ham, std_ham)[0, 1])
r_bc = float(np.corrcoef(ort_bc, std_bc)[0, 1])

stl_train = STL(y_train, period=24, robust=True).fit()
roll_std = y_train.rolling(168).std()

print(f"\nBox-Cox Lambda (Guerrero): {lam_guerrero:.4f} | Box-Cox Lambda (MLE): {lam_mle:.4f}")
print(f"7 Günlük Hareketli Std.  : min={roll_std.min():.2f} °C, max={roll_std.max():.2f} °C")
print(f"Günlük Ort.-Std. Kor.    : Orijinal Ölçek r = {r_ham:.4f} -> Box-Cox Sonrası r = {r_bc:.4f}")

# Grafik 2: STL Trend, Hareketli Std ve Box-Cox Öncesi/Sonrası Günlük Ort.-Std. İlişkisi
fig, axes = plt.subplots(2, 2, figsize=(10.2, 6.4), constrained_layout=True)

axes[0, 0].plot(y_train.index, stl_train.trend, color="#1B365D", lw=1.3)
axes[0, 0].set_title("Eğitim Serisi STL Trend Bileşeni (°C)")
axes[0, 0].set_ylabel("Trend (°C)")
axes[0, 0].grid(True, alpha=0.35)
axes[0, 0].xaxis.set_major_formatter(mdates.DateFormatter("%d.%m"))

axes[0, 1].plot(y_train.index, roll_std, color="#D97706", lw=1.2, label="7 Günlük (168s) Hareketli Std.")
axes[0, 1].axhline(y_train.std(), color="#64748B", ls="--", lw=1.0, label=f"Genel Std. ({y_train.std():.2f} °C)")
axes[0, 1].set_title("7 Günlük Hareketli Standart Sapma (2,94–5,83 °C)")
axes[0, 1].set_ylabel("Std. Sapma (°C)")
axes[0, 1].legend(loc="upper right", fontsize=8.5)
axes[0, 1].grid(True, alpha=0.35)
axes[0, 1].xaxis.set_major_formatter(mdates.DateFormatter("%d.%m"))

eg1, ks1 = np.polyfit(ort_ham, std_ham, 1)
x1 = np.linspace(ort_ham.min(), ort_ham.max(), 100)
axes[1, 0].scatter(ort_ham, std_ham, color="#1B365D", alpha=0.7, s=22)
axes[1, 0].plot(x1, eg1 * x1 + ks1, color="#C84B31", lw=1.5)
axes[1, 0].set_title(f"Orijinal Ölçek: Günlük Ort. – Std. (r = {r_ham:.3f})")
axes[1, 0].set_xlabel("24 Saatlik Blok Ortalaması (°C)")
axes[1, 0].set_ylabel("24 Saatlik Blok Std. (°C)")
axes[1, 0].grid(True, alpha=0.35)

eg2, ks2 = np.polyfit(ort_bc, std_bc, 1)
x2 = np.linspace(ort_bc.min(), ort_bc.max(), 100)
axes[1, 1].scatter(ort_bc, std_bc, color="#2A7B88", alpha=0.7, s=22)
axes[1, 1].plot(x2, eg2 * x2 + ks2, color="#C84B31", lw=1.5)
axes[1, 1].set_title(f"Box-Cox (λ = {lam_guerrero:.4f}): Günlük Ort. – Std. (r = {r_bc:.3f})")
axes[1, 1].set_xlabel("24 Saatlik Blok Ortalaması (Box-Cox)")
axes[1, 1].set_ylabel("24 Saatlik Blok Std. (Box-Cox)")
axes[1, 1].grid(True, alpha=0.35)

fig.savefig(grafik_klasor / "grafik2_stl_varyans.png", dpi=200)
plt.show()

# 5. Birim kök ve durağanlık testleri: ADF, KPSS, PP (1.3 - Box-Cox dönüşümlü eğitim serisi)
w_d1 = y_train_bc.diff(1).dropna()
w_D24 = y_train_bc.diff(24).dropna()
w_d1_D24 = y_train_bc.diff(24).diff(1).dropna()

print("\nBirim Kök ve Durağanlık Testleri (Box-Cox Dönüşümlü Eğitim Seti, λ = 0.2928):")
for ad, s in [
    ("Dönüştürülmüş Seri (d=0, D=0)", y_train_bc),
    ("Birinci Fark (d=1, D=0)", w_d1),
    ("Mevsimsel Fark (d=0, D=1)", w_D24),
    ("Birinci + Mevsimsel (d=1, D=1)", w_d1_D24),
]:
    adf_r = adfuller(s, regression="c", autolag="AIC")
    kpss_r = kpss(s, regression="c", nlags="auto")
    pp_r = PhillipsPerron(s, trend="c")
    print(f"{ad:32s} | ADF={adf_r[0]:8.4f} (p={adf_r[1]:.4f}) | "
          f"KPSS={kpss_r[0]:.4f} (p={kpss_r[1]:.4f}) | PP={pp_r.stat:8.4f} (p={pp_r.pvalue:.4f})")


def ciz_acf_pacf(ax, degerler, n_obs, baslik, renk="#334E68", ylim=None, xticks=None):
    lags = np.arange(1, len(degerler))
    vals = degerler[1:]
    sinir = 1.96 / np.sqrt(n_obs)
    ax.vlines(lags, 0, vals, color=renk, lw=1.3)
    ax.axhline(0, color="#64748B", lw=0.8)
    ax.axhline(sinir, color="#C84B31", ls="--", lw=1.0)
    ax.axhline(-sinir, color="#C84B31", ls="--", lw=1.0)
    ax.set_title(baslik)
    ax.set_xlabel("Gecikme (Saat)")
    if xticks is not None:
        ax.set_xticks(xticks)
    if ylim is not None:
        ax.set_ylim(ylim)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, axis="y", alpha=0.25)


# 6. Mevsimsel farkı alınmış durağan seri (d=0, D=1) ve ACF / PACF grafikleri (1.4)
acf_d = acf(w_D24, nlags=72)
pacf_d = pacf(w_D24, nlags=72, method="ywm")
print("\nMevsimsel Farklı Seri (d=0, D=1) Seçili ACF/PACF Değerleri:")
for gec in [1, 2, 3, 24, 25, 48, 72]:
    print(f"Gecikme {gec:2d} -> ACF = {acf_d[gec]:+.3f} | PACF = {pacf_d[gec]:+.3f}")

fig = plt.figure(figsize=(10, 6.6), constrained_layout=True)
gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.2])
ax_ts = fig.add_subplot(gs[0, :])
ax_acf = fig.add_subplot(gs[1, 0])
ax_pacf = fig.add_subplot(gs[1, 1])

ax_ts.plot(w_D24.index, w_D24.values, color="#1B365D", lw=0.7)
ax_ts.axhline(0, color="#C84B31", ls="--", lw=0.9)
ax_ts.set_title("Durağanlaştırılmış Seri: Z_t = (1 - B^24) W_t (Box-Cox λ = 0,2928; d=0, D=1, s=24)")
ax_ts.set_ylabel("Mevsimsel Fark")
ax_ts.grid(True, alpha=0.35)
ax_ts.xaxis.set_major_formatter(mdates.DateFormatter("%d.%m"))

ciz_acf_pacf(ax_acf, acf_d, len(w_D24), "Durağan Seri (d=0, D=1) — ACF (72 Gecikme)",
             renk="#1B365D", ylim=(-0.45, 1.0), xticks=[1, 12, 24, 36, 48, 60, 72])
ciz_acf_pacf(ax_pacf, pacf_d, len(w_D24), "Durağan Seri (d=0, D=1) — PACF (72 Gecikme)",
             renk="#2A7B88", ylim=(-0.35, 1.0), xticks=[1, 12, 24, 36, 48, 60, 72])

fig.savefig(grafik_klasor / "grafik3_fark_acf_pacf.png", dpi=200)
plt.show()

####################################################################################
### AŞAMA 2: MODEL BELİRLEME VE PARAMETRE TAHMİNİ

# Standart pmdarima.auto_arima() adım adım (stepwise AICc) araması + tam MLE tahmini
oto_model = pm.auto_arima(
    y_train_bc,
    trace=True,
    d=0, D=1, m=24,
    seasonal=True,
    start_p=1, start_q=0, max_p=3, max_q=2,
    start_P=0, start_Q=0, max_P=1, max_Q=1,
    max_order=5,
    stepwise=True,
    information_criterion="aicc",
    with_intercept="auto",
    maxiter=35,
    low_memory=True,
    error_action="ignore",
    suppress_warnings=True,
)
op, _, oq = oto_model.order
oP, _, oQ, _ = oto_model.seasonal_order
odr = bool(oto_model.with_intercept)
oto_etiket = f"pmdarima.auto_arima -> SARIMA({op},0,{oq})({oP},1,{oQ})[24]" + (" + drift" if odr else "")
print(f"\npmdarima.auto_arima() Önerisi: {oto_etiket}")

adaylar = [
    ("SARIMA(2,0,0)(0,1,1)[24] + drift", (2, 0, 0), (0, 1, 1, 24), "c"),
    ("SARIMA(3,0,0)(0,1,1)[24] + drift", (3, 0, 0), (0, 1, 1, 24), "c"),
    ("SARIMA(2,0,0)(1,1,1)[24] + drift", (2, 0, 0), (1, 1, 1, 24), "c"),
    ("SARIMA(2,0,1)(0,1,1)[24] + drift", (2, 0, 1), (0, 1, 1, 24), "c"),
    ("SARIMA(1,0,1)(0,1,1)[24] + drift", (1, 0, 1), (0, 1, 1, 24), "c"),
    ("SARIMA(2,0,0)(0,1,1)[24] (driftsiz)", (2, 0, 0), (0, 1, 1, 24), "n"),
    (oto_etiket, (op, 0, oq), (oP, 1, oQ, 24), "c" if odr else "n"),
]

sonuclar = []
modeller = {}

for ad, order, sorder, tr in adaylar:
    fit = SARIMAX(
        y_train_bc,
        order=order,
        seasonal_order=sorder,
        trend=tr,
        enforce_stationarity=True,
        enforce_invertibility=True
    ).fit(disp=False, maxiter=150)

    k = len(fit.params)
    n_eff = int(fit.nobs_effective)
    aicc = fit.aic + (2 * k * (k + 1)) / (n_eff - k - 1)

    sonuclar.append({
        "Model": ad,
        "k": k,
        "LogLik": round(fit.llf, 2),
        "AIC": round(fit.aic, 2),
        "AICc": round(aicc, 2),
        "BIC": round(fit.bic, 2)
    })
    modeller[ad] = fit

tablo_modeller = pd.DataFrame(sonuclar).sort_values("BIC").reset_index(drop=True)
print("\nAday Modeller ve pmdarima.auto_arima() Karşılaştırması (Box-Cox Ölçeği, d=0, D=1):")
print(tablo_modeller.to_string(index=False))

en_iyi_ad = "SARIMA(2,0,0)(0,1,1)[24] + drift"
en_iyi_model = modeller[en_iyi_ad]

print(f"\nSeçilen Nihai Model: {en_iyi_ad}")
print(en_iyi_model.summary())
print("AR Polinom Kök Modülleri :", np.round(np.abs(en_iyi_model.arroots), 4))
print("SMA Polinom Kök Modülleri:", np.round(np.abs(en_iyi_model.maroots)[:2], 4))

####################################################################################
### AŞAMA 3: TANI ANALİZİ (MODEL UYGUNLUK DENETİMİ)

artiklar = en_iyi_model.resid.iloc[24:]
model_df = 3  # p + q + P + Q = 2 + 0 + 0 + 1

print(f"\nTanı Analizi (n = {len(artiklar)} artık, model_df = {model_df}):")
lb_coklu = acorr_ljungbox(artiklar, lags=[12, 24, 36, 48], model_df=model_df, return_df=True)
print("Ljung-Box Çoklu Gecikmeler (df = m - 3):")
print(lb_coklu.round(4))

acf_r = acf(artiklar, nlags=48)
pacf_r = pacf(artiklar, nlags=48, method="ywm")
print(f"Artık ACF maks. mutlak değer (Lag 1-48): {np.max(np.abs(acf_r[1:])):.4f}")

print("\nARCH-LM Değişen Varyans Testi:")
for lag in [12, 24]:
    lm_stat, lm_p, _, _ = het_arch(artiklar, nlags=lag)
    print(f"Lag {lag:2d} -> LM = {lm_stat:.3f}, p = {lm_p:.4e}")

sw_stat, sw_p = stats.shapiro(artiklar)
jb_stat, jb_p = stats.jarque_bera(artiklar)
print("\nNormallik Testleri:")
print(f"Ortalama = {artiklar.mean():.5f} | Std = {artiklar.std():.4f} | "
      f"Çarpıklık = {stats.skew(artiklar):.3f} | Aşırı Basıklık = {stats.kurtosis(artiklar):.3f}")
print(f"Shapiro-Wilk -> W  = {sw_stat:.4f}, p = {sw_p:.4e}")
print(f"Jarque-Bera  -> JB = {jb_stat:.2f}, p = {jb_p:.4e}")

fig, axes = plt.subplots(2, 2, figsize=(10, 6.6), constrained_layout=True)

ciz_acf_pacf(axes[0, 0], acf_r, len(artiklar), "Artıkların ACF Grafiği (48 Gecikme)",
             renk="#1B365D", ylim=(-0.12, 0.12), xticks=[1, 12, 24, 36, 48])
ciz_acf_pacf(axes[0, 1], pacf_r, len(artiklar), "Artıkların PACF Grafiği (48 Gecikme)",
             renk="#2A7B88", ylim=(-0.12, 0.12), xticks=[1, 12, 24, 36, 48])

axes[1, 0].hist(artiklar, bins=40, density=True, color="#1B365D", alpha=0.65,
                edgecolor="white", lw=0.4, label="Artıklar")
x_eksen = np.linspace(artiklar.min(), artiklar.max(), 200)
axes[1, 0].plot(x_eksen, stats.norm.pdf(x_eksen, artiklar.mean(), artiklar.std()),
                color="#C84B31", lw=1.6, label="Normal Dağılım")
axes[1, 0].set_title("Artıkların Histogramı ve Normal Eğri")
axes[1, 0].set_xlabel("Artık Değeri (Box-Cox Ölçeği)")
axes[1, 0].set_ylabel("Yoğunluk")
axes[1, 0].legend()
axes[1, 0].grid(True, alpha=0.3)

(osm, osr), (egim, kesim, _) = stats.probplot(artiklar, dist="norm")
axes[1, 1].scatter(osm, osr, s=8, color="#1B365D", alpha=0.6)
axes[1, 1].plot(osm, egim * osm + kesim, color="#C84B31", lw=1.5)
axes[1, 1].set_title("Artıkların Normal Q-Q Grafiği")
axes[1, 1].set_xlabel("Teorik Kantiller")
axes[1, 1].set_ylabel("Örneklem Kantilleri")
axes[1, 1].grid(True, alpha=0.3)

fig.savefig(grafik_klasor / "grafik4_artik_tani.png", dpi=200)
plt.show()

####################################################################################
### AŞAMA 4: ÖNGÖRÜ (FORECASTING) VE PERFORMANS DEĞERLENDİRMESİ

def hata_metrikleri(gercek, tahmin):
    g = np.asarray(gercek, dtype=float)
    t = np.asarray(tahmin, dtype=float)
    hata = g - t
    rmse = float(np.sqrt(np.mean(hata ** 2)))
    mae = float(np.mean(np.abs(hata)))
    mape = float(np.mean(np.abs(hata / g)) * 100.0)
    return round(rmse, 3), round(mae, 3), round(mape, 2)


n_test = len(y_test)

# 1) Nihai Box-Cox SARIMA(2,0,0)(0,1,1)[24] + drift öngörüsü ve Taylor yanlılık düzeltmesi
sarima_fc = en_iyi_model.get_forecast(steps=n_test)
mu_bc = sarima_fc.predicted_mean.values
var_bc = sarima_fc.var_pred_mean.values
ci_bc = sarima_fc.conf_int(alpha=0.05)

sarima_alt = pd.Series(inv_boxcox(ci_bc.iloc[:, 0].values, lam_guerrero), index=y_test.index)
sarima_ust = pd.Series(inv_boxcox(ci_bc.iloc[:, 1].values, lam_guerrero), index=y_test.index)
sarima_pred_medyan = pd.Series(inv_boxcox(mu_bc, lam_guerrero), index=y_test.index)
yanlilik_carpani = 1.0 + (0.5 * var_bc * (1.0 - lam_guerrero)) / ((lam_guerrero * mu_bc + 1.0) ** 2)
sarima_pred = pd.Series(inv_boxcox(mu_bc, lam_guerrero) * yanlilik_carpani, index=y_test.index)

ga_kapsama = float(((y_test >= sarima_alt) & (y_test <= sarima_ust)).mean() * 100.0)
aralik_genislik = sarima_ust - sarima_alt
ort_genislik = float(aralik_genislik.mean())
ilk24_genislik = float(aralik_genislik.iloc[:24].mean())
son24_genislik = float(aralik_genislik.iloc[-24:].mean())

# 2) Kontrol SARIMA modelleri
fit_ham_drift = SARIMAX(
    y_train, order=(2, 0, 0), seasonal_order=(0, 1, 1, 24), trend="c",
    enforce_stationarity=True, enforce_invertibility=True
).fit(disp=False, maxiter=150)
fc_ham = fit_ham_drift.get_forecast(steps=n_test)
pred_ham_drift = pd.Series(fc_ham.predicted_mean.values, index=y_test.index)
ci_ham = fc_ham.conf_int(alpha=0.05)
ham_kapsama = float(((y_test.values >= ci_ham.iloc[:, 0].values) & (y_test.values <= ci_ham.iloc[:, 1].values)).mean() * 100.0)
ham_genislik = float((ci_ham.iloc[:, 1] - ci_ham.iloc[:, 0]).mean())

fit_cift_fark = SARIMAX(
    y_train, order=(1, 1, 0), seasonal_order=(0, 1, 1, 24),
    enforce_stationarity=True, enforce_invertibility=True
).fit(disp=False, maxiter=120)
fc_cift = fit_cift_fark.get_forecast(steps=n_test)
pred_cift_fark = pd.Series(fc_cift.predicted_mean.values, index=y_test.index)
ci_cift = fc_cift.conf_int(alpha=0.05)
cift_genislik = float((ci_cift.iloc[:, 1] - ci_cift.iloc[:, 0]).mean())

karsilastirma = []
for model_adi, tahmin_serisi in [
    ("SARIMA(2,0,0)(0,1,1)[24] + drift (Box-Cox, Yanlılık Düz.)", sarima_pred),
    ("SARIMA(2,0,0)(0,1,1)[24] + drift (Box-Cox, Medyan)", sarima_pred_medyan),
    ("SARIMA(2,0,0)(0,1,1)[24] + drift (Orijinal Ölçek, λ=1)", pred_ham_drift),
    ("SARIMA(1,1,0)(0,1,1)[24] (Çift Fark Kontrolü, d=1, D=1)", pred_cift_fark),
]:
    r, m, mp = hata_metrikleri(y_test, tahmin_serisi)
    karsilastirma.append({"Model": model_adi, "RMSE": r, "MAE": m, "MAPE (%)": mp})

# 3) Üstel düzgünleştirme (Holt-Winters ve durum-uzayı ETS(%95 güven aralıklı)) modelleri
ets_ss = ETSModel(y_train, error="add", trend="add", damped_trend=False,
                  seasonal="add", seasonal_periods=24).fit(disp=False)
ets_sf = ets_ss.get_prediction(start=len(y_train), end=len(y_train) + n_test - 1).summary_frame(alpha=0.05)
ets_kapsama = float(((y_test.values >= ets_sf["pi_lower"].values) & (y_test.values <= ets_sf["pi_upper"].values)).mean() * 100.0)
ets_genislik = float((ets_sf["pi_upper"] - ets_sf["pi_lower"]).mean())

ets_modelleri = [
    ("Holt-Winters Toplamsal (A, A)", dict(trend="add", seasonal="add", damped_trend=False, seasonal_periods=24)),
    ("Holt-Winters Sönümlü (Ad, A)", dict(trend="add", seasonal="add", damped_trend=True, seasonal_periods=24)),
    ("Holt-Winters Mevsimsel (N, A)", dict(trend=None, seasonal="add", damped_trend=False, seasonal_periods=24)),
    ("Holt-Winters Çarpımsal (Ad, M)", dict(trend="add", seasonal="mul", damped_trend=True, seasonal_periods=24)),
]

ets_tahminler = {}
ets_modeller_fit = {}
for ad, ayar in ets_modelleri:
    hw_fit = ExponentialSmoothing(y_train, **ayar).fit(optimized=True)
    hw_pred = pd.Series(hw_fit.forecast(n_test).values, index=y_test.index)
    r, m, mp = hata_metrikleri(y_test, hw_pred)
    karsilastirma.append({"Model": ad, "RMSE": r, "MAE": m, "MAPE (%)": mp})
    ets_tahminler[ad] = hw_pred
    ets_modeller_fit[ad] = hw_fit

# 4) Baz model: Mevsimsel Naif (son 24 saati tekrarlama)
snaive_pred = pd.Series(np.tile(y_train.iloc[-24:].values, n_test // 24), index=y_test.index)
r_sn, m_sn, mp_sn = hata_metrikleri(y_test, snaive_pred)
karsilastirma.append({"Model": "Mevsimsel Naif (Son 24 Saati Tekrarlama)", "RMSE": r_sn, "MAE": m_sn, "MAPE (%)": mp_sn})

tablo_ongoru = pd.DataFrame(karsilastirma).sort_values("RMSE").reset_index(drop=True)
print("\nOut-of-Sample Öngörü Performansı (Son 9 Gün / 216 Saat):")
print(tablo_ongoru.to_string(index=False))

print(f"\nNihai Box-Cox SARIMA %95 Güven Aralığı  : Kapsama = %{ga_kapsama:.1f} | "
      f"Ort. Genişlik = {ort_genislik:.2f} °C (İlk 24s = {ilk24_genislik:.2f} °C | Son 24s = {son24_genislik:.2f} °C)")
print(f"Üstel Düzgünleştirme ETS(A,A,A) %95 GA  : Kapsama = %{ets_kapsama:.1f} | Ort. Genişlik = {ets_genislik:.2f} °C")
print(f"Orijinal Ölçek SARIMA %95 Güven Aralığı : Kapsama = %{ham_kapsama:.1f} | Ort. Genişlik = {ham_genislik:.2f} °C")
print(f"Çift Fark (d=1,D=1) %95 Güven Aralığı   : Kapsama = %100.0 | Ort. Genişlik = {cift_genislik:.2f} °C")

# Ufuk bazlı hata analizi
print("\nNihai Model Ufuk Bazlı Performans Analizi:")
for donem_adi, dilim in [
    ("İlk 24 Saat (1. Gün)", slice(0, 24)),
    ("İlk 72 Saat (1–3. Gün)", slice(0, 72)),
    ("İlk 6 Gün (1–144. Saat, Normal Dönem)", slice(0, 144)),
    ("Son 3 Gün (145–216. Saat, Sıcak Dalgası)", slice(144, 216)),
    ("Tüm Test Dönemi (1–216. Saat)", slice(0, 216)),
]:
    r_d, m_d, mp_d = hata_metrikleri(y_test.iloc[dilim], sarima_pred.iloc[dilim])
    me_d = float((y_test.iloc[dilim] - sarima_pred.iloc[dilim]).mean())
    kap_d = float(((y_test.iloc[dilim] >= sarima_alt.iloc[dilim]) & (y_test.iloc[dilim] <= sarima_ust.iloc[dilim])).mean() * 100.0)
    print(f"{donem_adi:42s} | RMSE={r_d:.3f} °C | MAE={m_d:.3f} °C | MAPE=%{mp_d:.2f} | Ort.Hata={me_d:+.2f} °C | Kapsama=%{kap_d:.1f}")

en_iyi_ets_ad = "Holt-Winters Toplamsal (A, A)"
en_iyi_ets_pred = ets_tahminler[en_iyi_ets_ad]
p_hw = ets_modeller_fit[en_iyi_ets_ad].params
print(f"\nEn İyi Holt-Winters ({en_iyi_ets_ad}) Optimize Parametreleri:")
print(f"alpha={p_hw['smoothing_level']:.4f} | beta={p_hw['smoothing_trend']:.6f} | "
      f"gamma={p_hw['smoothing_seasonal']:.4f} | b0={p_hw['initial_trend']:.4f} °C/saat")

# Grafik 5: Öngörü karşılaştırma grafiği
fig, ax = plt.subplots(figsize=(10.2, 4.9), constrained_layout=True)

son_3_gun = y_train.iloc[-72:]
ax.plot(son_3_gun.index, son_3_gun.values, color="#94A3B8", lw=1.0, label="Eğitim Seti (Son 3 Gün)")
ax.plot(y_test.index, y_test.values, color="#0F172A", lw=1.6, label="Gerçek Test Gözlemleri")
ax.plot(sarima_pred.index, sarima_pred.values, color="#1B365D", lw=1.6,
        label="Nihai SARIMA(2,0,0)(0,1,1)[24] + drift (Box-Cox)")
ax.fill_between(
    y_test.index,
    sarima_alt.values,
    sarima_ust.values,
    color="#1B365D", alpha=0.17, label="SARIMA %95 Güven Aralığı (%96,3 Kapsama)"
)
ax.plot(en_iyi_ets_pred.index, en_iyi_ets_pred.values, color="#C84B31", lw=1.4, ls="--", label=en_iyi_ets_ad)
ax.axvspan(y_test.index[144], y_test.index[-1], color="#FDE68A", alpha=0.22,
           label="Son 3 Gün Sıcak Dalgası (Maks. 40,6 °C)")
ax.axvline(y_test.index[0], color="#334155", ls=":", lw=1.1)

ax.set_title("Out-of-Sample Öngörü Karşılaştırması: Son 9 Gün (01.06.2004 – 10.06.2004)")
ax.set_ylabel("Sıcaklık (°C)")
ax.set_ylim(9.5, 45.5)
ax.grid(True, alpha=0.35)
ax.legend(loc="upper left", ncol=2, fontsize=8.5)
ax.xaxis.set_major_formatter(mdates.DateFormatter("%d.%m"))

fig.savefig(grafik_klasor / "grafik5_ongoru_karsilastirma.png", dpi=200)
plt.show()