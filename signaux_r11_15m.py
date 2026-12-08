"""
signaux_r11_15m.py  –  à déposer à la racine de my-app-dax (comme signaux_my_system.py)
Appelé par le workflow signaux-r11-15m.yml toutes les 15 min en séance.

Chaque exécution :
  1. télécharge le DAX 15 min sur Yahoo Finance, retire la bougie en cours ;
  2. applique la configuration (config_signaux.json, sinon équivalent Yahoo de R11) à la DERNIÈRE bougie clôturée ;
  3. si signal et pas déjà envoyé -> message Telegram + ligne dans journal/r11_15m.csv ;
  4. complète dans le journal le résultat (stop / objectif / durée) des signaux précédents -> bilan de rentabilité.
Usage : python signaux_r11_15m.py [--test]   (--test envoie un message Telegram de test)
"""
import os, sys, json, time as _t
from datetime import datetime, time
from zoneinfo import ZoneInfo
import numpy as np, pandas as pd

SYSTEME = "R11 15 MIN"
TICKER, INTERVAL, PERIOD, PAS = "^GDAXI", "15m", "10d", 15
TZ = "Europe/Paris"; OUVERTURE, CLOTURE = time(9, 0), time(17, 30)
SL_ATR, RR, MAX_HOLD_MIN, COUT_PTS = 1.0, 1.5, 90, 1.0      # mêmes paramètres que l'analyse des signaux
RETARD_MAX_MIN = int(os.environ.get("RETARD_MAX_MIN", "25"))  # cron GitHub parfois en retard : au-delà, pas d'alerte
JOURNAL = "journal/r11_15m.csv"
CONFIG_PAR_DEFAUT = dict(zmin=1.0, mode="continuation", tendance=True, biais=True, fenetre=False, vol=False)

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

def features(df):
    d = df.copy(); d["date"] = d.index.date
    d["ret"] = d.close.pct_change()
    med = d.ret.rolling(100, min_periods=30).median()
    mad = (d.ret - med).abs().rolling(100, min_periods=30).median()
    d["zr"] = (d.ret - med) / (1.4826 * mad.replace(0, np.nan))
    tr = pd.concat([d.high - d.low, (d.high - d.close.shift()).abs(), (d.low - d.close.shift()).abs()], axis=1).max(axis=1)
    d["atr"] = tr.rolling(14, min_periods=5).mean()
    e20, e50 = d.close.ewm(span=20, adjust=False).mean(), d.close.ewm(span=50, adjust=False).mean()
    d["tendance"] = np.where((d.close > e20) & (e20 > e50), 1, np.where((d.close < e20) & (e20 < e50), -1, 0))
    d["biais"] = np.where(d.close >= d.groupby("date").open.transform("first"), 1, -1)
    d["heure"] = d.index.hour + d.index.minute / 60
    d["vol_ratio"] = d.ret.rolling(10).std() / d.ret.rolling(100, min_periods=30).std()
    return d

def nom(c):
    return (f"{c['mode']} |z|≥{c['zmin']}" + (" +tendance" if c["tendance"] else "") + (" +biais" if c["biais"] else "")
            + (" +11h-14h30" if c["fenetre"] else "") + (" +vol↑" if c["vol"] else ""))

def direction_cfg(d, c):
    raw = np.where(d.zr >= c["zmin"], 1, np.where(d.zr <= -c["zmin"], -1, 0))
    dr = raw if c["mode"] == "continuation" else -raw
    ok = pd.Series(dr != 0, index=d.index)
    if c["tendance"]: ok &= (dr == d.tendance)
    if c["biais"]:    ok &= (dr == d.biais)
    if c["fenetre"]:  ok &= (d.heure >= 11) & (d.heure < 14.5)
    if c["vol"]:      ok &= (d.vol_ratio >= 1.3)
    return pd.Series(np.where(ok, dr, 0), index=d.index)

def charger_config():
    if os.path.exists("config_signaux.json"):
        c = {**CONFIG_PAR_DEFAUT, **json.load(open("config_signaux.json"))}
        print(f"Config lue dans config_signaux.json : {nom(c)}"); return c
    print(f"Config par défaut (équivalent Yahoo de R11) : {nom(CONFIG_PAR_DEFAUT)}"); return CONFIG_PAR_DEFAUT

# ------------------------- TELEGRAM -----------------------------------
def envoyer(texte):
    token = (os.environ.get("TELEGRAM_BOT_TOKEN") or "").strip()    # strip : un espace ou retour à la ligne collé dans le secret donne une erreur 401/404
    chat = (os.environ.get("TELEGRAM_CHAT_ID") or "").strip()
    if not token or not chat:
        print(f"⚠ Secret manquant ou vide : token {'OK' if token else 'ABSENT'} | chat_id {'OK' if chat else 'ABSENT'}.\n"
              "  Vérifiez les noms après 'secrets.' dans la section env: de signaux-r11-15m.yml (voir my-system.yml).\n" + texte)
        return False
    import requests
    try:
        r = requests.post(f"https://api.telegram.org/bot{token}/sendMessage", data={"chat_id": chat, "text": texte}, timeout=20)
    except Exception as e:
        print("⚠ Telegram injoignable :", e); return False
    print("Telegram :", r.status_code, "" if r.ok else r.text[:300]); return r.ok

# ------------------------- JOURNAL + BILAN ----------------------------
COLS = ["ts_signal", "systeme", "dir", "ref", "sl", "tp", "risque", "config", "retard_min", "pnl_pts", "R", "sortie_motif"]

def lire_journal():
    j = pd.read_csv(JOURNAL, dtype={"ts_signal": str}) if os.path.exists(JOURNAL) else pd.DataFrame(columns=COLS)
    for c in ("pnl_pts", "R", "ref", "sl", "tp", "risque", "retard_min"): j[c] = pd.to_numeric(j[c], errors="coerce")
    j["sortie_motif"] = j["sortie_motif"].astype("object")
    return j

def sauver_journal(j):
    os.makedirs(os.path.dirname(JOURNAL), exist_ok=True); j[COLS].to_csv(JOURNAL, index=False)

def completer_resultats(j, d):
    """Simule les signaux sans résultat (entrée à l'ouverture suivante, SL/TP/durée max/clôture)."""
    nmax, now, modif = MAX_HOLD_MIN // PAS, maintenant(), 0
    for k in j.index[j.pnl_pts.isna()]:
        ts = pd.Timestamp(j.at[k, "ts_signal"])
        if ts not in d.index: continue
        i = d.index.get_loc(ts); sg = 1 if j.at[k, "dir"] == "LONG" else -1
        suite = d.iloc[i + 1:]; suite = suite[suite.date == d.date.iloc[i]]
        if suite.empty: continue
        entry, risk = suite.open.iloc[0], float(j.at[k, "risque"])
        fen = suite.iloc[:nmax]; ex, motif, fini = fen.close.iloc[-1], "temps", False
        for _, b in fen.iterrows():
            fav = (b.high - entry) if sg == 1 else (entry - b.low); adv = (entry - b.low) if sg == 1 else (b.high - entry)
            if adv >= risk: ex, motif, fini = entry - sg * risk, "SL", True; break
            if fav >= RR * risk: ex, motif, fini = entry + sg * RR * risk, "TP", True; break
        jour_clos = d.date.iloc[i] < now.date() or now.time() >= CLOTURE
        if not (fini or len(fen) >= nmax or jour_clos): continue                 # trade encore ouvert
        pnl = sg * (ex - entry) - COUT_PTS
        j.at[k, "pnl_pts"], j.at[k, "R"], j.at[k, "sortie_motif"] = round(pnl, 1), round(pnl / risk, 2), motif; modif += 1
    return j, modif

def bilan(j):
    f = j[j.pnl_pts.notna()]
    if f.empty: print("Bilan : aucun signal terminé pour l'instant."); return
    g, p = f.pnl_pts[f.pnl_pts > 0].sum(), -f.pnl_pts[f.pnl_pts < 0].sum()
    print(f"Bilan {SYSTEME} : {len(f)} signaux terminés | réussite {(f.pnl_pts > 0).mean()*100:.0f} % | "
          f"PnL {f.pnl_pts.sum():.1f} pts | profit factor {(g / p if p > 0 else float('inf')):.2f}")

# ------------------------- PRINCIPAL ----------------------------------
def main(test=False):
    if test:
        if not envoyer(f"✅ Test {SYSTEME} : le workflow envoie bien sur Telegram ({maintenant():%d/%m %H:%M})"):
            sys.exit(1)          # le run devient ROUGE : l'échec Telegram ne passe plus inaperçu
        return
    now = maintenant(); cfg = charger_config()
    d = features(charger())
    if len(d) < 120: print(f"⚠ Yahoo n'a renvoyé que {len(d)} bougies : arrêt."); return
    last_ts, last = d.index[-1], d.iloc[-1]
    retard = (now - (last_ts + pd.Timedelta(minutes=PAS))).total_seconds() / 60
    print(f"{now:%Y-%m-%d %H:%M} Paris | dernière bougie clôturée {last_ts:%H:%M} (retard {retard:.0f} min) close {last.close:.1f}")
    j = lire_journal()
    j, modif = completer_resultats(j, d)
    sg = int(direction_cfg(d, cfg).iloc[-1])
    deja = (j.ts_signal == last_ts.isoformat()).any() if len(j) else False
    if sg == 0:
        print("Pas de signal sur la dernière bougie.")
    elif deja:
        print("Signal déjà envoyé pour cette bougie.")
    elif (last_ts + pd.Timedelta(minutes=PAS)).time() >= CLOTURE:
        print("Dernière bougie de la séance : pas d'entrée possible après la clôture.")
    elif last_ts.date() != now.date() or retard > RETARD_MAX_MIN:
        print(f"Signal ignoré : bougie trop ancienne (retard {retard:.0f} min > {RETARD_MAX_MIN}) ou hors séance du jour.")
    else:
        risk = SL_ATR * float(last.atr); px = float(last.close)
        sl, tp = px - sg * risk, px + sg * RR * risk
        sens = "LONG" if sg == 1 else "SHORT"
        msg = (f"{'🟢' if sg == 1 else '🔴'} {SYSTEME} – {sens} DAX\n"
               f"Bougie 15 min {last_ts:%H:%M} (Paris) | entrer à l'ouverture de la suivante\n"
               f"Réf. {px:.1f} | SL ≈ {sl:.1f} | TP ≈ {tp:.1f} (risque {risk:.1f} pts)\n"
               f"Config : {nom(cfg)}\nVérifier la ligne 15 min du tableau avant d'entrer (même sens ?)"
               + (f"\n⚠ données Yahoo en retard de {retard:.0f} min" if retard > 5 else ""))
        envoyer(msg)
        j = pd.concat([j, pd.DataFrame([dict(ts_signal=last_ts.isoformat(), systeme=SYSTEME, dir=sens, ref=round(px, 1),
                       sl=round(sl, 1), tp=round(tp, 1), risque=round(risk, 1), config=nom(cfg),
                       retard_min=round(retard, 1), pnl_pts=np.nan, R=np.nan, sortie_motif="")])], ignore_index=True)
    sauver_journal(j) if (len(j) or os.path.exists(JOURNAL)) else None
    bilan(j)

if __name__ == "__main__":
    main(test="--test" in sys.argv)
