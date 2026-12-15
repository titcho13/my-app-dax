"""Radar DAX 15 min + filtre régime journalier -> alertes Telegram (GitHub Actions, exécution unique)."""
import os
import sys
import warnings
import datetime
import requests
import numpy as np
import pandas as pd
import yfinance as yf
from numpy.lib.stride_tricks import sliding_window_view

warnings.filterwarnings("ignore")

# --- CONFIGURATION ---
TICKER = "^GDAXI"
TICKER_VIX = "^VIX"
ENTETE = "📡 RADAR DAX (régime)"
JOURNAL = "journal/radar_regime.csv"
AGE_MAX_MIN = 60            # ignore les signaux plus vieux que 60 min (anti-rafale)
REGIMES_SHORT = {"Range_Stress", "Bear", "Bear_Stress"}
REGIMES_LONG = {"Bull", "Bull_Stress"}   # pas d'achat en Range
TREND_WINDOW, TREND_THRESHOLD, STRESS_THRESHOLD = 63, 0.75, 1.0

TOKEN = os.getenv("TELEGRAM_TOKEN", "")
CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "")


def envoyer_telegram(texte):
    r = requests.post(
        f"https://api.telegram.org/bot{TOKEN}/sendMessage",
        data={"chat_id": CHAT_ID, "text": texte}, timeout=20)
    r.raise_for_status()


# ======================= RÉGIME JOURNALIER =======================
def _zs(s, w=252):
    return (s - s.rolling(w).mean()) / s.rolling(w).std()


def _regression_log(close, n):
    lp = np.log(close.values.astype(float))
    slope = np.full(len(lp), np.nan)
    r2 = np.full(len(lp), np.nan)
    W = sliding_window_view(lp, n)
    x = np.arange(n) - (n - 1) / 2
    sxx = (x ** 2).sum()
    ym = W.mean(axis=1)
    sxy = ((W - ym[:, None]) * x).sum(axis=1)
    syy = ((W - ym[:, None]) ** 2).sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        s = sxy / sxx
        r = np.where(syy > 0, sxy ** 2 / (sxx * syy), 0.0)
    slope[n:] = s[:len(lp) - n]
    r2[n:] = r[:len(lp) - n]
    return slope, r2


def _dl_daily(t):
    x = yf.download(t, start="2005-01-01", auto_adjust=True, progress=False)
    x.columns = [(c[0] if isinstance(c, tuple) else c).lower() for c in x.columns]
    return x


def serie_regime():
    df = _dl_daily(TICKER).join(
        _dl_daily(TICKER_VIX)[["close"]].rename(columns={"close": "vix_close"}), how="left")
    df = df[~df.index.duplicated()].sort_index().ffill()
    c = df.close
    ret1 = c.pct_change()
    ret63 = c.pct_change(63)
    ret252 = c.pct_change(252)
    vol20 = ret1.rolling(20).std() * np.sqrt(252)
    vol63 = ret1.rolling(63).std() * np.sqrt(252)
    tr = pd.concat([df.high - df.low, (df.high - c.shift()).abs(), (df.low - c.shift()).abs()], axis=1).max(axis=1)
    atr14 = tr.rolling(14).mean()
    ma200 = c.rolling(200).mean()
    slope, r2 = _regression_log(c, TREND_WINDOW)
    slope_norm = pd.Series(slope, index=df.index) / vol63
    strength = np.sign(slope_norm) * slope_norm.abs() * pd.Series(r2, index=df.index)
    trend = (0.40 * _zs(strength) + 0.30 * _zs(ret63) + 0.20 * _zs(c / ma200) + 0.10 * _zs(ret252)).clip(-3, 3)
    stress = (0.35 * _zs(vol20) + 0.25 * _zs(atr14) + 0.20 * _zs(df.vix_close)
              + 0.20 * _zs((c / c.cummax() - 1).abs()))
    haut = stress > STRESS_THRESHOLD
    reg = pd.Series(np.select(
        [(trend > TREND_THRESHOLD) & haut, trend > TREND_THRESHOLD,
         (trend < -TREND_THRESHOLD) & haut, trend < -TREND_THRESHOLD, haut],
        ["Bull_Stress", "Bull", "Bear_Stress", "Bear", "Range_Stress"], default="Range"),
        index=df.index).where(trend.notna()).dropna()
    reg.index = pd.to_datetime(reg.index).tz_localize(None).normalize()
    return reg


def regime_avant(serie, ts):
    """Régime de la dernière séance clôturée AVANT la date du signal."""
    d = ts.tz_convert("Europe/Paris").tz_localize(None).normalize()
    prec = serie[serie.index < d]
    return prec.iloc[-1] if len(prec) else None


# ======================= SIGNAUX 15 MIN =======================
def charger_15m():
    raw = yf.download(tickers=TICKER, period="1mo", interval="15m", progress=False)
    if raw.empty:
        return None
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)
    df = raw.reset_index().rename(columns={
        "Datetime": "timestamp", "Date": "timestamp",
        "Open": "open", "High": "high", "Low": "low", "Close": "close", "Volume": "volume"})
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    df = df.sort_values("timestamp").reset_index(drop=True)
    # on retire la bougie en cours (non clôturée)
    maintenant = pd.Timestamp.now(tz="UTC")
    return df[df["timestamp"] + pd.Timedelta(minutes=15) <= maintenant].reset_index(drop=True)


def calculer_signaux(df):
    df["prev_close"] = df["close"].shift(1)
    tr = pd.concat([df["high"] - df["low"],
                    (df["high"] - df["prev_close"]).abs(),
                    (df["low"] - df["prev_close"]).abs()], axis=1).max(axis=1)
    df["atr"] = tr.rolling(14).mean()
    df["ret"] = df["close"].pct_change()
    df["ma_50"] = df["close"].rolling(50).mean()
    df["regime"] = "range"
    df.loc[df["close"] > df["ma_50"] * 1.002, "regime"] = "tendance_haussiere"
    df.loc[df["close"] < df["ma_50"] * 0.998, "regime"] = "tendance_baissiere"
    df["direction"] = None
    df.loc[(df["regime"] == "tendance_haussiere") & (df["ret"] < -0.001), "direction"] = "LONG"
    df.loc[(df["regime"] == "tendance_baissiere") & (df["ret"] > 0.001), "direction"] = "SHORT"
    df["jour_nom"] = df["timestamp"].dt.strftime("%A")
    df["heure"] = df["timestamp"].dt.hour
    df["minute"] = df["timestamp"].dt.minute
    return df.dropna(subset=["direction"])


def filtres_optimum_global(row):
    d, jour, h, m = row["direction"], row["jour_nom"], row["heure"], row["minute"]
    if jour == "Monday":
        return False
    if jour == "Tuesday" and d != "LONG":
        return False
    if jour in ("Thursday", "Friday") and d != "SHORT":
        return False
    if d == "LONG" and h == 8:
        return False
    if d == "SHORT" and h in (11, 13):
        return False
    if d == "SHORT" and 8 * 60 <= h * 60 + m <= 9 * 60 + 15:
        return False
    return True


# ======================= JOURNAL (anti-doublon) =======================
def lire_journal():
    if not os.path.exists(JOURNAL):
        return set()
    j = pd.read_csv(JOURNAL, sep=";")
    return set(zip(j["timestamp"].astype(str), j["direction"]))


def ecrire_journal(ligne):
    os.makedirs(os.path.dirname(JOURNAL), exist_ok=True)
    pd.DataFrame([ligne]).to_csv(JOURNAL, mode="a", sep=";", index=False,
                                 header=not os.path.exists(JOURNAL))


# ======================= MAIN =======================
def main():
    if not TOKEN or not CHAT_ID:
        print("TELEGRAM_TOKEN / TELEGRAM_CHAT_ID manquants")
        sys.exit(1)

    if os.getenv("TEST_TELEGRAM", "").lower() == "true":
        envoyer_telegram(f"{ENTETE}\n✅ Test : le workflow GitHub Actions envoie bien sur Telegram.")
        print("Message de test envoyé.")
        return

    maintenant = pd.Timestamp.now(tz="UTC")
    print(f"[{maintenant:%Y-%m-%d %H:%M} UTC] Analyse {TICKER}...")
    df = charger_15m()
    if df is None or df.empty:
        print("Aucune donnée Yahoo.")
        return

    sig = calculer_signaux(df)
    sig = sig[sig["timestamp"] >= maintenant - pd.Timedelta(minutes=AGE_MAX_MIN)]
    sig = sig[sig.apply(filtres_optimum_global, axis=1)] if not sig.empty else sig
    if sig.empty:
        print("Aucun signal récent après filtres horaires.")
        return

    deja = lire_journal()
    try:
        regimes = serie_regime()
    except Exception as e:
        regimes = None
        print(f"⚠️ Régime journalier indisponible ({e}) : filtre régime ignoré")

    for _, row in sig.iterrows():
        ts, d = row["timestamp"], row["direction"]
        cle = (str(ts), d)
        if cle in deja:
            continue
        regime_jour = regime_avant(regimes, ts) if regimes is not None else None
        if regime_jour is not None:
            if d == "SHORT" and regime_jour not in REGIMES_SHORT:
                print(f"Rejeté {ts} SHORT (régime {regime_jour})")
                continue
            if d == "LONG" and regime_jour not in REGIMES_LONG:
                print(f"Rejeté {ts} LONG (régime {regime_jour})")
                continue

        icone = "🟢" if d == "LONG" else "🔴"
        msg = (f"{ENTETE}\n{icone} {d}\n"
               f"Bougie 15 min : {ts:%Y-%m-%d %H:%M} UTC\n"
               f"Entrée (clôture) : {row['close']:.2f} pts\n"
               f"ATR (14) : {row['atr']:.2f} pts\n"
               f"Régime intraday : {row['regime'].replace('_', ' ')}\n"
               f"Régime journalier : {regime_jour}")
        envoyer_telegram(msg)
        print(f"Alerte envoyée : {d} {ts}")
        ecrire_journal({"timestamp": str(ts), "direction": d, "entry_price": row["close"],
                        "atr": row["atr"], "regime": row["regime"], "regime_jour": regime_jour})


if __name__ == "__main__":
    main()
