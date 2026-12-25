"""DAX Dow multi-timeframes (pivots + convergences + R/R 1:2) -> alertes Telegram.
Exécution unique, prévue pour GitHub Actions (cron toutes les 15 min)."""
import os
import sys
import requests
import numpy as np
import pandas as pd
import yfinance as yf
from datetime import datetime

# ========== CONFIGURATION ==========
TITRE = "DAX Dow MTF"            # première ligne des messages Telegram
TICKER = "^GDAXI"
DATA_DIR = "dax_data"            # cache local des bougies (restauré par actions/cache)
JOURNAL = "journal/dax_dow.csv"  # journal des alertes envoyées (anti-doublon)
FUSEAU = "Europe/Berlin"

AGE_MAX_MIN = 60                 # pas d'alerte si la dernière bougie 15 min a plus de 60 min
COOLDOWN_HEURES = 4              # même décision sur le même niveau : pas de nouvelle alerte avant 4 h
TOLERANCE_NIVEAU = 20.0          # deux niveaux à moins de 20 pts = même niveau

TIMEFRAMES = [
    {"label": "15m", "interval": "15m", "period": "30d",  "lookback_days": 5,   "pivot_window": 5, "min_dist": 20},
    {"label": "1h",  "interval": "1h",  "period": "60d",  "lookback_days": 15,  "pivot_window": 4, "min_dist": 30},
    # Yahoo ne propose pas l'intervalle 4h : on le reconstruit à partir du 1h
    {"label": "4h",  "resample_depuis": "1h", "lookback_days": 30,  "pivot_window": 4, "min_dist": 50},
    {"label": "1d",  "interval": "1d",  "period": "1y",   "lookback_days": 90,  "pivot_window": 4, "min_dist": 100},
    {"label": "1w",  "interval": "1wk", "period": "5y",   "lookback_days": 365, "pivot_window": 3, "min_dist": 200},
    {"label": "1m",  "interval": "1mo", "period": "10y",  "lookback_days": 1825, "pivot_window": 3, "min_dist": 300},
]

SL_BUFFER = 40.0
RR_RATIO = 2.0
CONVERGENCE_TOLERANCE = 50.0
MIN_TIMEFRAMES_FOR_CONVERGENCE = 2
MIN_TF_FOR_STRONG_LEVEL = 3
BREAKOUT_CONFIRM_BUFFER = 20.0

DUREE_BOUGIE = {"15m": pd.Timedelta(minutes=15), "1h": pd.Timedelta(hours=1)}

TOKEN = os.getenv("TELEGRAM_TOKEN", "")
CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "")


def maintenant_local():
    return pd.Timestamp.now(tz=FUSEAU).tz_localize(None)


def envoyer_telegram(texte):
    r = requests.post(
        f"https://api.telegram.org/bot{TOKEN}/sendMessage",
        data={"chat_id": CHAT_ID, "text": texte}, timeout=20)
    r.raise_for_status()


# ========== GESTION STOCKAGE LOCAL ==========
def csv_path(label):
    os.makedirs(DATA_DIR, exist_ok=True)
    return os.path.join(DATA_DIR, f"{TICKER.replace('^', '')}_{label}.csv")


def load_local(label):
    path = csv_path(label)
    if not os.path.exists(path):
        return None
    try:
        df = pd.read_csv(path, index_col=0, parse_dates=True)
        return None if df.empty else df
    except Exception as e:
        print(f"  [WARNING] Lecture {path} impossible : {e}")
        return None


def save_local(df, label):
    df.to_csv(csv_path(label))


def fetch_yahoo(interval, period):
    df = yf.download(TICKER, period=period, interval=interval,
                     progress=False, auto_adjust=False, prepost=False)
    if df is None or df.empty:
        return None
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df[["Open", "High", "Low", "Close"]].copy()
    df.dropna(inplace=True)
    df.index = pd.to_datetime(df.index)
    if df.index.tz is not None:                       # heure locale Berlin, sans fuseau
        df.index = df.index.tz_convert(FUSEAU).tz_localize(None)
    df.sort_index(inplace=True)
    if interval in DUREE_BOUGIE:                      # retire la bougie en cours (non clôturée)
        df = df[df.index + DUREE_BOUGIE[interval] <= maintenant_local()]
    return df


def update_local_data(label, interval, period):
    local_df = load_local(label)
    new_df = fetch_yahoo(interval, period)
    if new_df is None:
        if local_df is not None:
            print(f"  [{label}] Yahoo indisponible, cache local ({len(local_df)} bougies)")
            return local_df
        return None
    if local_df is None:
        print(f"  [{label}] Premier téléchargement : {len(new_df)} bougies")
        save_local(new_df, label)
        return new_df
    before = len(local_df)
    combined = pd.concat([local_df, new_df])
    combined = combined[~combined.index.duplicated(keep="last")]
    combined.sort_index(inplace=True)
    save_local(combined, label)
    print(f"  [{label}] Cache : {before} -> {len(combined)} bougies ({len(combined) - before:+d})")
    return combined


# ========== DETECTION PIVOTS ==========
def detect_pivots(df, window=4):
    highs, lows = df["High"].values, df["Low"].values
    n = len(df)
    ph, pl = [], []
    for i in range(window, n - window):
        if highs[i] == max(highs[i - window:i + window + 1]):
            ph.append(i)
        if lows[i] == min(lows[i - window:i + window + 1]):
            pl.append(i)
    return ph, pl


def filter_by_price(df, pivots, col, min_dist):
    if not pivots:
        return []
    out = [pivots[0]]
    for i in pivots[1:]:
        if abs(df[col].values[i] - df[col].values[out[-1]]) >= min_dist:
            out.append(i)
    return out


# ========== TENDANCE DOW ==========
def dow_trend(df, pivot_highs, pivot_lows):
    highs, lows = df["High"].values, df["Low"].values
    if len(pivot_highs) >= 2 and len(pivot_lows) >= 2:
        last_h, prev_h = highs[pivot_highs[-1]], highs[pivot_highs[-2]]
        last_l, prev_l = lows[pivot_lows[-1]], lows[pivot_lows[-2]]
        if last_h > prev_h and last_l > prev_l:
            return "HAUSSIER"
        if last_h < prev_h and last_l < prev_l:
            return "BAISSIER"
        return "RANGE"
    if len(df) >= 2:
        if df["Close"].iloc[-1] > df["Close"].iloc[-2]:
            return "HAUSSIER"
        if df["Close"].iloc[-1] < df["Close"].iloc[-2]:
            return "BAISSIER"
    return "RANGE"


def dow_global_trend(trend_by_tf):
    priority = ["1m", "1w", "1d", "4h", "1h", "15m"]
    ordered = [tf for tf in priority if tf in trend_by_tf]
    if not ordered:
        return "RANGE", "transition"
    long_trends = [trend_by_tf[tf] for tf in ordered[:3]]
    haussier, baissier = long_trends.count("HAUSSIER"), long_trends.count("BAISSIER")
    if haussier >= 2 and baissier == 0:
        return "HAUSSIER", "tendance confirmee"
    if baissier >= 2 and haussier == 0:
        return "BAISSIER", "tendance confirmee"
    if haussier > 0 and baissier > 0:
        return "RANGE", "transition/incertitude"
    return "RANGE", "consolidation"


# ========== CONVERGENCE ==========
def find_convergences(all_pivots, tolerance=50.0, min_tf=2):
    if not all_pivots:
        return []
    sorted_pivots = sorted(all_pivots, key=lambda p: p["price"])
    clusters, current = [], [sorted_pivots[0]]
    for p in sorted_pivots[1:]:
        if abs(p["price"] - current[-1]["price"]) <= tolerance:
            current.append(p)
        else:
            clusters.append(current)
            current = [p]
    clusters.append(current)
    convergences = []
    for cluster in clusters:
        tf_labels = set(p["tf"] for p in cluster)
        if len(tf_labels) >= min_tf:
            convergences.append({
                "price": np.mean([p["price"] for p in cluster]),
                "time": max(cluster, key=lambda p: p["time"])["time"],
                "tf_labels": sorted(tf_labels),
                "count": len(tf_labels),
                "type": cluster[0]["type"],
            })
    return convergences


# ========== POLARITE ==========
def apply_polarity(levels, last_close, buffer=BREAKOUT_CONFIRM_BUFFER):
    updated = []
    for lvl in levels:
        new_lvl = lvl.copy()
        if lvl["type"] == "high" and last_close > lvl["price"] + buffer:
            new_lvl["type"] = "low"
            new_lvl["role"] = "retest_support"
        elif lvl["type"] == "low" and last_close < lvl["price"] - buffer:
            new_lvl["type"] = "high"
            new_lvl["role"] = "retest_resistance"
        else:
            new_lvl["role"] = "actif"
        updated.append(new_lvl)
    return updated


# ========== ALGO DE DECISION ==========
def _trade(decision, reason, entry, sl, tp, last_close, last_time, level, global_trend, regime):
    return {"decision": decision, "reason": reason, "entry": entry, "sl": sl, "tp": tp,
            "last_close": last_close, "last_time": last_time, "level": level,
            "global_trend": global_trend, "regime": regime}


def make_decision(df_15m, levels, global_trend, regime):
    last_close = df_15m["Close"].iloc[-1]
    last_time = df_15m.index[-1]
    supports = [c for c in levels if c["type"] == "low"]
    resistances = [c for c in levels if c["type"] == "high"]
    strong_supports = [s for s in supports if s["count"] >= MIN_TF_FOR_STRONG_LEVEL]
    strong_resistances = [r for r in resistances if r["count"] >= MIN_TF_FOR_STRONG_LEVEL]
    nearest_support = min(supports, key=lambda x: abs(x["price"] - last_close)) if supports else None
    nearest_resistance = min(resistances, key=lambda x: abs(x["price"] - last_close)) if resistances else None
    ctx = (last_close, last_time)

    def achat(label, reason, level):
        sl = level["price"] - SL_BUFFER
        return _trade(label, reason, last_close, sl, last_close + RR_RATIO * (last_close - sl),
                      *ctx, level, global_trend, regime)

    def vente(label, reason, level):
        sl = level["price"] + SL_BUFFER
        return _trade(label, reason, last_close, sl, last_close - RR_RATIO * (sl - last_close),
                      *ctx, level, global_trend, regime)

    if global_trend == "HAUSSIER" and regime == "tendance confirmee":
        if nearest_support and abs(last_close - nearest_support["price"]) <= SL_BUFFER * 2:
            return achat("ACHAT (rebond support)",
                         f"Tendance HAUSSIERE + support {nearest_support['price']:.0f} ({nearest_support['count']} TF)",
                         nearest_support)
        if nearest_resistance and last_close > nearest_resistance["price"] + BREAKOUT_CONFIRM_BUFFER:
            return achat("ACHAT (cassure resistance)",
                         f"Tendance HAUSSIERE + cassure resistance {nearest_resistance['price']:.0f}",
                         nearest_resistance)

    if global_trend == "BAISSIER" and regime == "tendance confirmee":
        if nearest_resistance and abs(last_close - nearest_resistance["price"]) <= SL_BUFFER * 2:
            return vente("VENTE (rebond resistance)",
                         f"Tendance BAISSIERE + resistance {nearest_resistance['price']:.0f} ({nearest_resistance['count']} TF)",
                         nearest_resistance)
        if nearest_support and last_close < nearest_support["price"] - BREAKOUT_CONFIRM_BUFFER:
            return vente("VENTE (cassure support)",
                         f"Tendance BAISSIERE + cassure support {nearest_support['price']:.0f}",
                         nearest_support)

    if strong_supports:
        level = min(strong_supports, key=lambda x: abs(x["price"] - last_close))
        if abs(last_close - level["price"]) <= SL_BUFFER * 2:
            return achat("ACHAT (rebond support FORT)",
                         f"Range/transition + support FORT {level['price']:.0f} ({level['count']} TF)", level)

    if strong_resistances:
        level = min(strong_resistances, key=lambda x: abs(x["price"] - last_close))
        if abs(last_close - level["price"]) <= SL_BUFFER * 2:
            return vente("VENTE (rebond resistance FORTE)",
                         f"Range/transition + resistance FORTE {level['price']:.0f} ({level['count']} TF)", level)

    return _trade("ATTENDRE", f"Tendance {global_trend} ({regime}) - pas de niveau fort proche",
                  None, None, None, last_close, last_time, None, global_trend, regime)


def trade_coherent(d):
    """Écarte les trades dont le stop est du mauvais côté de l'entrée (prix déjà passé sous le stop)."""
    if d["entry"] is None:
        return False
    if d["decision"].startswith("ACHAT"):
        return d["sl"] < d["entry"] < d["tp"]
    return d["tp"] < d["entry"] < d["sl"]


# ========== JOURNAL (anti-doublon) ==========
def deja_envoye(d):
    if not os.path.exists(JOURNAL):
        return False
    j = pd.read_csv(JOURNAL, sep=";", parse_dates=["horodatage"])
    limite = maintenant_local() - pd.Timedelta(hours=COOLDOWN_HEURES)
    recents = j[(j["horodatage"] >= limite) & (j["decision"] == d["decision"])
                & ((j["niveau"] - d["level"]["price"]).abs() <= TOLERANCE_NIVEAU)]
    return not recents.empty


def ecrire_journal(d):
    os.makedirs(os.path.dirname(JOURNAL), exist_ok=True)
    ligne = {"horodatage": maintenant_local(), "bougie": d["last_time"], "decision": d["decision"],
             "niveau": round(d["level"]["price"], 1), "entry": round(d["entry"], 2),
             "sl": round(d["sl"], 2), "tp": round(d["tp"], 2),
             "tendance": d["global_trend"], "regime": d["regime"]}
    pd.DataFrame([ligne]).to_csv(JOURNAL, mode="a", sep=";", index=False,
                                 header=not os.path.exists(JOURNAL))


def message(d, trend_by_tf):
    icone = "🟢" if d["decision"].startswith("ACHAT") else "🔴"
    tendances = " | ".join(f"{tf} {trend_by_tf[tf][:4]}" for tf in ["1m", "1w", "1d", "4h", "1h", "15m"]
                           if tf in trend_by_tf)
    return (f"{TITRE}\n{icone} {d['decision']}\n"
            f"{d['reason']}\n"
            f"Bougie 15 min : {d['last_time']:%Y-%m-%d %H:%M} (heure Berlin)\n"
            f"Entrée : {d['entry']:.2f}\n"
            f"Stop-loss : {d['sl']:.2f} (risque {abs(d['entry'] - d['sl']):.1f} pts)\n"
            f"Objectif : {d['tp']:.2f} (gain {abs(d['tp'] - d['entry']):.1f} pts)\n"
            f"R/R : 1:{RR_RATIO:.1f}\n"
            f"Tendance globale : {d['global_trend']} ({d['regime']})\n"
            f"Dow : {tendances}")


# ========== MAIN ==========
def main():
    if not TOKEN or not CHAT_ID:
        print("TELEGRAM_TOKEN / TELEGRAM_CHAT_ID manquants")
        sys.exit(1)

    if os.getenv("TEST_TELEGRAM", "").lower() == "true":
        envoyer_telegram(f"{TITRE}\n✅ Test : le workflow GitHub Actions envoie bien sur Telegram.")
        print("Message de test envoyé.")
        return

    print(f"=== {TITRE} | {datetime.now():%Y-%m-%d %H:%M:%S} ===")
    data = {}
    for tf in TIMEFRAMES:
        label = tf["label"]
        if "resample_depuis" in tf:
            base = data.get(tf["resample_depuis"])
            if base is None:
                continue
            df = base.resample("4h").agg({"Open": "first", "High": "max", "Low": "min", "Close": "last"}).dropna()
        else:
            print(f"Mise à jour {label}...")
            df = update_local_data(label, tf["interval"], tf["period"])
        if df is None or df.empty:
            print(f"  [WARNING] Pas de données pour {label}")
            continue
        data[label] = df
        print(f"  {label}: {len(df)} bougies | {df.index.min()} -> {df.index.max()}")

    df_15m = data.get("15m")
    if df_15m is None:
        print("[ERROR] Pas de données 15m")
        return

    age_min = (maintenant_local() - df_15m.index[-1]).total_seconds() / 60 - 15
    if age_min > AGE_MAX_MIN:
        print(f"Dernière bougie 15 min trop ancienne ({age_min:.0f} min) : marché fermé, pas d'analyse.")
        return

    ref_df = next((data[k] for k in ["1m", "1w", "1d"] if k in data and not data[k].empty),
                  list(data.values())[0])
    zoom_start = ref_df.index[-1] - pd.Timedelta(days=max(tf["lookback_days"] for tf in TIMEFRAMES))

    all_highs, all_lows, trend_by_tf = [], [], {}
    for tf in TIMEFRAMES:
        label = tf["label"]
        if label not in data:
            continue
        df = data[label]
        ph, pl = detect_pivots(df, tf["pivot_window"])
        ph = filter_by_price(df, ph, "High", tf["min_dist"])
        pl = filter_by_price(df, pl, "Low", tf["min_dist"])
        trend_by_tf[label] = dow_trend(df, ph, pl)
        highs, lows = df["High"].values, df["Low"].values
        for i in ph:
            if df.index[i] >= zoom_start:
                all_highs.append({"tf": label, "price": highs[i], "time": df.index[i], "type": "high"})
        for i in pl:
            if df.index[i] >= zoom_start:
                all_lows.append({"tf": label, "price": lows[i], "time": df.index[i], "type": "low"})

    global_trend, regime = dow_global_trend(trend_by_tf)
    levels = (find_convergences(all_highs, CONVERGENCE_TOLERANCE, MIN_TIMEFRAMES_FOR_CONVERGENCE)
              + find_convergences(all_lows, CONVERGENCE_TOLERANCE, MIN_TIMEFRAMES_FOR_CONVERGENCE))
    levels = apply_polarity(levels, df_15m["Close"].iloc[-1])

    d = make_decision(df_15m, levels, global_trend, regime)
    print(f"Décision : {d['decision']} | {d['reason']}")
    if d["decision"] == "ATTENDRE":
        return
    if not trade_coherent(d):
        print("Trade écarté : stop du mauvais côté de l'entrée.")
        return
    if deja_envoye(d):
        print("Signal déjà envoyé récemment (cooldown), pas de nouvelle alerte.")
        return

    envoyer_telegram(message(d, trend_by_tf))
    print("Alerte envoyée.")
    ecrire_journal(d)


if __name__ == "__main__":
    main()
