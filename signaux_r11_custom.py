"""
signaux_r11_custom.py  –  à déposer à la racine de my-app-dax
Version GitHub Actions + Telegram du script Colab « R11 Custom (Asymétrique & Filtrée) ».

Règle (identique au script Colab) :
  - R11 : z robuste >= 1 en continuation, tendance EMA20/50 alignée, biais de séance aligné
  - LONG  : mercredi seulement, SL 80 pts / TP 120 pts
  - SHORT : mercredi et vendredi seulement, SL 80 pts / TP 60 pts
Chaque exécution : dernière bougie 15 min clôturée -> signal ? -> Telegram + journal/r11_custom.csv,
puis résultats (SL / TP / clôture) des signaux précédents -> bilan dans les logs.
Usage : python signaux_r11_custom.py [--test]
"""
import os, sys
from datetime import datetime, time
from zoneinfo import ZoneInfo
import numpy as np, pandas as pd

SYSTEME = "R11 CUSTOM"
TICKER, INTERVAL, PERIOD, PAS = "^GDAXI", "15m", "5d", 15
TZ = "Europe/Paris"; OUVERTURE, CLOTURE = time(9, 0), time(17, 30)
REF_R11 = dict(zmin=1.0, mode="continuation", tendance=True, biais=True)
LONG_JOURS, LONG_SL, LONG_TP = {2}, 80.0, 120.0            # 0=lundi ... 2=mercredi, 4=vendredi
SHORT_JOURS, SHORT_SL, SHORT_TP = {2, 4}, 80.0, 60.0
COUT_PTS = float(os.environ.get("COUT_PTS", "1.0"))        # spread + slippage aller-retour utilisé pour le bilan
RETARD_MAX_MIN = int(os.environ.get("RETARD_MAX_MIN", "25"))
JOURNAL = "journal/r11_custom.csv"
COLS = ["ts_signal", "systeme", "dir", "ref", "sl", "tp", "sl_pts", "tp_pts", "retard_min", "pnl_pts", "sortie_motif"]

def maintenant(): return datetime.now(ZoneInfo(TZ))

# ------------------------- DONNÉES ------------------------------------
def charger():
    import yfinance as yf
    df = yf.download(TICKER, interval=INTERVAL, period=PERIOD, auto_adjust=False, progress=False)
    if isinstance(df.columns, pd.MultiIndex): df.columns = df.columns.get_level_values(0)
    df = df.rename(columns=str.lower)[["open", "high", "low", "close"]].dropna()
    idx = df.index.tz_localize("UTC") if df.index.tz is None else df.index
    df.index = idx.tz_convert(TZ)
    df = df[(df.index.time >= OUVERTURE) & (df.index.time < CLOTURE)]
    if len(df) and maintenant() < df.index[-1] + pd.Timedelta(minutes=PAS): df = df.iloc[:-1]   # bougie en cours
    return df

def calcul_indicateurs(df):
    d = df.copy(); d["date"] = d.index.date
    d["ret"] = d.close.pct_change()
    med = d.ret.rolling(100, min_periods=30).median()
    mad = (d.ret - med).abs().rolling(100, min_periods=30).median()
    d["zr"] = (d.ret - med) / (1.4826 * mad.replace(0, np.nan))
    e20, e50 = d.close.ewm(span=20, adjust=False).mean(), d.close.ewm(span=50, adjust=False).mean()
    d["tendance"] = np.where((d.close > e20) & (e20 > e50), 1, np.where((d.close < e20) & (e20 < e50), -1, 0))
    d["biais"] = np.where(d.close >= d.groupby("date").open.transform("first"), 1, -1)
    return d

def evaluer_signal(d):
    """Retourne (sens, sl_pts, tp_pts) ou (0, None, None)."""
    r, jour = d.iloc[-1], d.index[-1].weekday()
    raw = 1 if r.zr >= REF_R11["zmin"] else -1 if r.zr <= -REF_R11["zmin"] else 0
    if raw == 0 or raw != r.tendance or raw != r.biais: return 0, None, None
    if raw == 1:  return (1, LONG_SL, LONG_TP) if jour in LONG_JOURS else (0, None, None)
    return (-1, SHORT_SL, SHORT_TP) if jour in SHORT_JOURS else (0, None, None)

# ------------------------- TELEGRAM -----------------------------------
def envoyer(texte):
    token = (os.environ.get("TELEGRAM_BOT_TOKEN") or "").strip()
    chat = (os.environ.get("TELEGRAM_CHAT_ID") or "").strip()
    if not token or not chat:
        print(f"⚠ Secret manquant ou vide : token {'OK' if token else 'ABSENT'} | chat_id {'OK' if chat else 'ABSENT'}.\n"
              "  Vérifiez les noms après 'secrets.' dans la section env: du workflow.\n" + texte)
        return False
    import requests
    try:
        r = requests.post(f"https://api.telegram.org/bot{token}/sendMessage", data={"chat_id": chat, "text": texte}, timeout=20)
    except Exception as e:
        print("⚠ Telegram injoignable :", e); return False
    print("Telegram :", r.status_code, "" if r.ok else r.text[:300]); return r.ok

# ------------------------- JOURNAL + BILAN ----------------------------
def lire_journal():
    j = pd.read_csv(JOURNAL, dtype={"ts_signal": str}) if os.path.exists(JOURNAL) else pd.DataFrame(columns=COLS)
    for c in ("ref", "sl", "tp", "sl_pts", "tp_pts", "retard_min", "pnl_pts"): j[c] = pd.to_numeric(j[c], errors="coerce")
    j["sortie_motif"] = j["sortie_motif"].astype("object")
    return j

def sauver_journal(j):
    os.makedirs(os.path.dirname(JOURNAL), exist_ok=True); j[COLS].to_csv(JOURNAL, index=False)

def completer_resultats(j, d):
    """Entrée à l'ouverture de la bougie suivante ; sortie au SL/TP (SL prioritaire si les deux dans la même bougie) ou à la clôture."""
    now, modif = maintenant(), 0
    for k in j.index[j.pnl_pts.isna()]:
        ts = pd.Timestamp(j.at[k, "ts_signal"])
        if ts not in d.index: continue
        i = d.index.get_loc(ts); sg = 1 if j.at[k, "dir"] == "LONG" else -1
        suite = d.iloc[i + 1:]; suite = suite[suite.date == d.date.iloc[i]]
        if suite.empty: continue
        entry, slp, tpp = suite.open.iloc[0], float(j.at[k, "sl_pts"]), float(j.at[k, "tp_pts"])
        ex, motif, fini = suite.close.iloc[-1], "clôture", False
        for _, b in suite.iterrows():
            fav = (b.high - entry) if sg == 1 else (entry - b.low); adv = (entry - b.low) if sg == 1 else (b.high - entry)
            if adv >= slp: ex, motif, fini = entry - sg * slp, "SL", True; break
            if fav >= tpp: ex, motif, fini = entry + sg * tpp, "TP", True; break
        if not (fini or d.date.iloc[i] < now.date() or now.time() >= CLOTURE): continue      # trade encore ouvert
        j.at[k, "pnl_pts"], j.at[k, "sortie_motif"] = round(sg * (ex - entry) - COUT_PTS, 1), motif; modif += 1
    return j

def bilan(j):
    f = j[j.pnl_pts.notna()]
    if f.empty: print("Bilan : aucun signal terminé pour l'instant."); return
    g, p = f.pnl_pts[f.pnl_pts > 0].sum(), -f.pnl_pts[f.pnl_pts < 0].sum()
    print(f"Bilan {SYSTEME} : {len(f)} signaux terminés | réussite {(f.pnl_pts > 0).mean()*100:.0f} % | "
          f"PnL {f.pnl_pts.sum():.1f} pts | profit factor {(g / p if p > 0 else float('inf')):.2f}")

# ------------------------- PRINCIPAL ----------------------------------
def main(test=False):
    if test:
        if not envoyer(f"✅ Test {SYSTEME} : le workflow envoie bien sur Telegram ({maintenant():%d/%m %H:%M})"): sys.exit(1)
        return
    now = maintenant(); d = calcul_indicateurs(charger())
    if len(d) < 100: print(f"⚠ Yahoo n'a renvoyé que {len(d)} bougies : arrêt."); return
    last_ts = d.index[-1]; retard = (now - (last_ts + pd.Timedelta(minutes=PAS))).total_seconds() / 60
    print(f"{now:%Y-%m-%d %H:%M} Paris ({['lun','mar','mer','jeu','ven','sam','dim'][now.weekday()]}) | dernière bougie clôturée "
          f"{last_ts:%H:%M} (retard {retard:.0f} min) close {d.close.iloc[-1]:.1f}")
    j = completer_resultats(lire_journal(), d)
    sg, slp, tpp = evaluer_signal(d)
    deja = (j.ts_signal == last_ts.isoformat()).any() if len(j) else False
    if sg == 0:
        print("Aucun signal éligible sur la dernière bougie (règle R11 + filtre de jour).")
    elif deja:
        print("Signal déjà envoyé pour cette bougie.")
    elif (last_ts + pd.Timedelta(minutes=PAS)).time() >= CLOTURE:
        print("Dernière bougie de la séance : pas d'entrée possible après la clôture.")
    elif last_ts.date() != now.date() or retard > RETARD_MAX_MIN:
        print(f"Signal ignoré : bougie trop ancienne (retard {retard:.0f} min > {RETARD_MAX_MIN}) ou hors séance du jour.")
    else:
        px = float(d.close.iloc[-1]); sl, tp = px - sg * slp, px + sg * tpp; sens = "LONG" if sg == 1 else "SHORT"
        msg = (f"🚨 {SYSTEME} – SIGNAL {sens} DAX\n"
               f"Bougie 15 min {last_ts:%H:%M} (Paris) | entrer à l'ouverture de la suivante\n"
               f"Prix de signal : {px:.1f}\nStop Loss fixe : {sl:.1f} ({slp:.0f} pts)\nTake Profit fixe : {tp:.1f} ({tpp:.0f} pts)"
               + (f"\n⚠ données Yahoo en retard de {retard:.0f} min" if retard > 5 else ""))
        envoyer(msg)
        j = pd.concat([j, pd.DataFrame([dict(ts_signal=last_ts.isoformat(), systeme=SYSTEME, dir=sens, ref=round(px, 1),
                       sl=round(sl, 1), tp=round(tp, 1), sl_pts=slp, tp_pts=tpp, retard_min=round(retard, 1),
                       pnl_pts=np.nan, sortie_motif="")])], ignore_index=True)
    if len(j) or os.path.exists(JOURNAL): sauver_journal(j)
    bilan(j)

if __name__ == "__main__":
    main(test="--test" in sys.argv)
