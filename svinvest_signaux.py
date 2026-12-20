"""svinvest - Radar DAX 15 min (stop ATR, taille de position, filtres 1H et anti-rebond) -> Telegram.
Exécution unique, prévue pour GitHub Actions (cron toutes les 15 min)."""
import os
import sys
import warnings
import requests
import numpy as np
import pandas as pd
import yfinance as yf

warnings.filterwarnings("ignore")

# --- CONFIGURATION ---
TITRE = "svinvest"
TICKER = "^GDAXI"
JOURNAL = "journal/svinvest.csv"
AGE_MAX_MIN = 60                     # n'alerte que sur les signaux des 60 dernières minutes

# --- PARAMETRES DE GESTION DU RISQUE ---
TAILLE_POSITION_BASE = 1.0
MULTIPLICATEUR_ATR_STOP = 1.5
FENETRE_VOLATILITE = 2
SEUIL_RETOUR_BASE = 0.001
SEUIL_RETRACEMENT_MAX = 0.003        # anti-rebond : 0,3 % max depuis le dernier signal
SEUIL_BOUGIE_CONTRAIRE = 150         # range 1H max (pts) d'une bougie contraire

TOKEN = os.getenv("TELEGRAM_TOKEN", "")
CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "")


def envoyer_telegram(texte):
    r = requests.post(
        f"https://api.telegram.org/bot{TOKEN}/sendMessage",
        data={"chat_id": CHAT_ID, "text": texte}, timeout=20)
    r.raise_for_status()


# ======================= GESTION DU RISQUE =======================
def calculer_taille_position(ratio_vol, taille_base=TAILLE_POSITION_BASE):
    if pd.isna(ratio_vol):
        return taille_base
    if ratio_vol >= 2.0:
        return taille_base * 0.25
    elif ratio_vol >= 1.5:
        return taille_base * 0.50
    elif ratio_vol >= 1.2:
        return taille_base * 0.75
    elif ratio_vol <= 0.7:
        return taille_base * 1.25
    return taille_base


def calculer_stop(prix, atr, ratio_vol, direction, mult_base=MULTIPLICATEUR_ATR_STOP):
    if pd.isna(atr) or pd.isna(ratio_vol):
        return None, None
    distance = atr * mult_base * max(1.0, ratio_vol)
    return (prix - distance if direction == "LONG" else prix + distance), distance


def calculer_seuil_retour(ratio_vol, seuil_base=SEUIL_RETOUR_BASE):
    if pd.isna(ratio_vol):
        return seuil_base
    return seuil_base * min(max(ratio_vol, 1.0), 3.0)


def label_volatilite(r):
    if pd.isna(r):
        return "N/A"
    if r >= 2.0:
        return f"EXTRÊME ({r:.2f})"
    if r >= 1.5:
        return f"TRÈS FORTE ({r:.2f})"
    if r >= 1.2:
        return f"FORTE ({r:.2f})"
    if r <= 0.7:
        return f"FAIBLE ({r:.2f})"
    return f"NORMALE ({r:.2f})"


# ======================= DONNÉES YAHOO =======================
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


def construire_bougies_1h(df_15m):
    agg = df_15m.set_index("timestamp").resample("1h").agg(
        {"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
    agg["range_1h"] = agg["high"] - agg["low"]
    agg["haussiere"] = agg["close"] > agg["open"]
    agg["baissiere"] = agg["close"] < agg["open"]
    return agg


def calculer_indicateurs(df):
    df["prev_close"] = df["close"].shift(1)
    df["tr"] = pd.concat([df["high"] - df["low"],
                          (df["high"] - df["prev_close"]).abs(),
                          (df["low"] - df["prev_close"]).abs()], axis=1).max(axis=1)
    df["atr"] = df["tr"].rolling(14).mean()
    df["tr_recent"] = df["tr"].rolling(FENETRE_VOLATILITE).mean()
    df["ratio_vol"] = df["tr_recent"] / df["atr"]

    df["ret"] = df["close"].pct_change()
    df["ma_50"] = df["close"].rolling(50).mean()
    df["regime"] = "range"
    df.loc[df["close"] > df["ma_50"] * 1.002, "regime"] = "tendance_haussiere"
    df.loc[df["close"] < df["ma_50"] * 0.998, "regime"] = "tendance_baissiere"
    df["seuil_retour"] = df["ratio_vol"].apply(calculer_seuil_retour)

    df["direction"] = None
    df.loc[(df["regime"] == "tendance_haussiere") & (df["ret"] < -df["seuil_retour"]), "direction"] = "LONG"
    df.loc[(df["regime"] == "tendance_baissiere") & (df["ret"] > df["seuil_retour"]), "direction"] = "SHORT"

    df["jour_nom"] = df["timestamp"].dt.strftime("%A")
    df["heure_utc"] = df["timestamp"].dt.hour
    df["minute_utc"] = df["timestamp"].dt.minute
    return df


# ======================= FILTRES =======================
def filtres_base(row):
    d, jour, h, m = row["direction"], row["jour_nom"], row["heure_utc"], row["minute_utc"]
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


def bloque_par_bougie_1h(row, df_1h):
    """Bloque si la bougie 1H précédente ou en cours est contraire avec un range > seuil."""
    d = row["direction"]
    h_cour = row["timestamp"].floor("h")
    for h_b in (h_cour - pd.Timedelta(hours=1), h_cour):
        if h_b in df_1h.index:
            b = df_1h.loc[h_b]
            contraire = (d == "LONG" and b["baissiere"]) or (d == "SHORT" and b["haussiere"])
            if contraire and b["range_1h"] > SEUIL_BOUGIE_CONTRAIRE:
                return True
    return False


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


def fmt(v, d=2):
    return "N/A" if v is None or pd.isna(v) else f"{v:.{d}f}"


# ======================= MAIN =======================
def main():
    if not TOKEN or not CHAT_ID:
        print("TELEGRAM_TOKEN / TELEGRAM_CHAT_ID manquants")
        sys.exit(1)

    if os.getenv("TEST_TELEGRAM", "").lower() == "true":
        envoyer_telegram(f"{TITRE}\n✅ Test : le workflow GitHub Actions envoie bien sur Telegram.")
        print("Message de test envoyé.")
        return

    maintenant = pd.Timestamp.now(tz="UTC")
    print(f"[{maintenant:%Y-%m-%d %H:%M} UTC] {TITRE} : analyse {TICKER}...")
    df = charger_15m()
    if df is None or df.empty:
        print("Aucune donnée Yahoo.")
        return

    df = calculer_indicateurs(df)
    df_1h = construire_bougies_1h(df)
    signaux = df.dropna(subset=["direction"])
    if signaux.empty:
        print("Aucun signal brut.")
        return

    deja = lire_journal()
    limite = maintenant - pd.Timedelta(minutes=AGE_MAX_MIN)
    dernier_prix = None          # état du filtre anti-rebond, reconstitué sur l'historique du mois

    for _, row in signaux.iterrows():          # ordre chronologique
        ts, d = row["timestamp"], row["direction"]
        if not filtres_base(row):
            continue
        if bloque_par_bougie_1h(row, df_1h):
            if ts >= limite:
                print(f"⏸️ {d} {ts:%H:%M} bloqué : bougie 1H contraire > {SEUIL_BOUGIE_CONTRAIRE} pts")
            continue
        if dernier_prix is not None:
            ecart = abs(row["close"] - dernier_prix) / dernier_prix
            if ecart > SEUIL_RETRACEMENT_MAX:
                if ts >= limite:
                    print(f"⏸️ {d} {ts:%H:%M} bloqué : anti-rebond ({ecart * 100:.2f} %)")
                continue

        dernier_prix = row["close"]            # signal valide : met à jour l'état
        if ts < limite or (str(ts), d) in deja:
            continue

        ratio = row["ratio_vol"]
        taille = calculer_taille_position(ratio)
        stop, dist = calculer_stop(row["close"], row["atr"], ratio, d)
        icone = "🟢" if d == "LONG" else "🔴"
        msg = (f"{TITRE}\n{icone} SIGNAL {d}\n"
               f"Bougie 15 min : {ts:%Y-%m-%d %H:%M} UTC\n"
               f"Entrée : {row['close']:.2f} pts\n"
               f"ATR (14) : {fmt(row['atr'])} pts\n"
               f"Régime : {row['regime'].replace('_', ' ')}\n"
               f"Retour bougie : {row['ret'] * 100:.2f} % (seuil ±{row['seuil_retour'] * 100:.2f} %)\n"
               f"Volatilité : {label_volatilite(ratio)}\n"
               f"Taille recommandée : {taille * 100:.0f} %\n"
               f"Stop-loss : {fmt(stop)} pts (distance {fmt(dist)} pts)")
        envoyer_telegram(msg)
        print(f"Alerte envoyée : {d} {ts}")
        ecrire_journal({"timestamp": str(ts), "direction": d, "entry_price": row["close"],
                        "atr": row["atr"], "tr_recent": row["tr_recent"], "ratio_vol": ratio,
                        "seuil_retour": row["seuil_retour"], "taille_position": taille,
                        "stop_price": stop, "stop_distance": dist, "regime": row["regime"]})


if __name__ == "__main__":
    main()
