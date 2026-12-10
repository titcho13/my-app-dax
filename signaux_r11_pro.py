#!/usr/bin/env python3
"""R11 PRO – DAX 15 min | Yahoo Finance | alertes Telegram | GitHub Actions | AUCUN ordre passé.

- Séance 09:00–17:30 (Paris), mardi→vendredi. Un run = un segment : matin (→13:00) ou après-midi (→17:30).
- État (PnL du jour, trades, position virtuelle, signaux suivis) dans journal/etat_r11.json, commité dans le dépôt
  pour survivre entre les deux segments et à un redémarrage.
- Risque : perte max 100 €/jour, 50 €/trade, 3 trades max, taille calculée sur le SL.
- News : calendrier éco (High EUR/USD) – jour bloqué Fed/BCE/NFP, fenêtre -30/+60 min, sortie 5 min avant.
- Dès 17:00, position ouverte => analyse à la minute (solder / sécuriser / garder), clôture 17:29.
Secrets requis : TELEGRAM_TOKEN, TELEGRAM_CHAT_ID.
"""
import json, time as _t, datetime as dt, os, math, subprocess
from datetime import time
from zoneinfo import ZoneInfo
import numpy as np, pandas as pd, requests
from numpy.lib.stride_tricks import sliding_window_view

# ======================= PARAMÈTRES =======================
SYMBOL = "^GDAXI"
TZ = "Europe/Paris"
OUVERTURE, FIN_MATIN, CLOTURE = time(9, 0), time(13, 0), time(17, 30)
PAS = 15
JOURS_TRADING = {1, 2, 3, 4}                 # lundi (0), samedi, dimanche exclus
DELAI_APRES_MINUTE_S = 5
RETARD_MAX_MIN = 20
LATENCE_FLUX_MAX_MIN = 5                     # flux Yahoo trop vieux => signal enregistré, aucune entrée (999 = ignorer)

REF_ZMIN = 1.0
REGLES_JOUR = {                              # (SL pts, TP pts) ; None = pas de trade
    1: {"LONG": (80.0, 60.0),  "SHORT": (80.0, 60.0)},    # mardi  : NON VALIDÉ (provisoire)
    2: {"LONG": (80.0, 120.0), "SHORT": (80.0, 60.0)},    # mercredi : R11
    3: {"LONG": (80.0, 60.0),  "SHORT": (80.0, 60.0)},    # jeudi  : NON VALIDÉ (provisoire)
    4: {"LONG": None,          "SHORT": (80.0, 60.0)},    # vendredi : R11
}
FENETRE_REGIME, SEUIL_R2, SEUIL_PENTE_PCT = 20, 0.5, 0.015

RISQUE_JOUR_MAX_EUR = 100.0
RISQUE_TRADE_MAX_EUR = 50.0
MAX_TRADES_JOUR = 3
VALEUR_POINT_EUR = 1.0                       # € / point pour 1 lot – à adapter au courtier
TAILLE_PAS, TAILLE_MIN = 0.1, 0.1
COUT_ALLER_RETOUR_PTS, SLIPPAGE_PTS = 1.0, 2.0

CALENDRIER_URL = "https://nfs.faireconomy.media/ff_calendar_thisweek.json"
DEVISES_NEWS = {"EUR", "USD"}
MOTS_JOUR_BLOQUE = ("FOMC", "Federal Funds Rate", "Main Refinancing Rate", "Monetary Policy Statement",
                    "ECB Press Conference", "Non-Farm")
NEWS_AVANT_MIN, NEWS_APRES_MIN, NEWS_FERMETURE_AVANT_MIN = 30, 60, 5
CALENDRIER_OBLIGATOIRE = True                # calendrier indisponible => aucune entrée
CALENDRIER_RAFRAICHIR_MIN = 120
JOURS_BLOQUES_MANUEL = []                    # ex. ["2027-01-27"]

HEURE_SURVEILLANCE_RENFORCEE = time(17, 0)
HEURE_LIMITE_POSITION = time(17, 29)
SEUIL_MOMENTUM_5M_PCT = 0.025

DOSSIER = "journal"
F_ETAT = f"{DOSSIER}/etat_r11.json"
F_TRADES = f"{DOSSIER}/r11_pro_trades.csv"
F_SIGNAUX = f"{DOSSIER}/r11_pro_signaux.csv"
F_SUIVI = f"{DOSSIER}/r11_pro_suivi.csv"
TS_KEYS = {"ts", "ts_entree", "verif_jusqua", "dernier"}

etat = {}
CAL = {"events": [], "ok": False, "maj": None, "erreur": ""}


def maintenant():
    return dt.datetime.now(ZoneInfo(TZ))


# ======================= TELEGRAM / GIT / ÉTAT =======================
def tg(msg):
    print(msg, flush=True)
    tok, chat = os.environ.get("TELEGRAM_TOKEN"), os.environ.get("TELEGRAM_CHAT_ID")
    if not tok or not chat:
        print("⚠ TELEGRAM_TOKEN / TELEGRAM_CHAT_ID absents"); return
    try:
        requests.post(f"https://api.telegram.org/bot{tok}/sendMessage",
                      data={"chat_id": chat, "text": f"🔶 R11 PRO\n{msg}"[:4000]}, timeout=15)
    except Exception as e:
        print("⚠ Telegram :", e)


def git_sync(message):
    if not os.environ.get("GITHUB_ACTIONS"):
        return
    def run(*a): return subprocess.run(a, check=True, capture_output=True, text=True)
    try:
        run("git", "add", DOSSIER)
        if subprocess.run(["git", "diff", "--cached", "--quiet"]).returncode == 0:
            return
        run("git", "commit", "-m", message)
        for _ in range(3):
            try:
                run("git", "pull", "--rebase", "--autostash"); run("git", "push"); return
            except subprocess.CalledProcessError:
                _t.sleep(3)
        print("⚠ git push échoué (état gardé localement)")
    except Exception as e:
        print("⚠ git :", e)


def _enc(o):
    if isinstance(o, (pd.Timestamp, dt.datetime)): return o.isoformat()
    if isinstance(o, np.integer): return int(o)
    if isinstance(o, np.floating): return float(o)
    if isinstance(o, np.bool_): return bool(o)
    raise TypeError(type(o))


def _dec(o):
    if isinstance(o, dict):
        return {k: (pd.Timestamp(v) if k in TS_KEYS and isinstance(v, str) else _dec(v)) for k, v in o.items()}
    if isinstance(o, list):
        return [_dec(x) for x in o]
    return o


def etat_vide(now):
    return {"date": now.strftime("%Y-%m-%d"), "pnl_jour_eur": 0.0, "nb_trades": 0, "stop_jour": False,
            "position": None, "attente": None, "suivi": [], "dernier": None}


def charger_etat(now):
    os.makedirs(DOSSIER, exist_ok=True)
    nouveau = etat_vide(now)
    if os.path.exists(F_ETAT):
        try:
            e = _dec(json.load(open(F_ETAT)))
            if e.get("date") == nouveau["date"]:
                nouveau = {**nouveau, **e}
        except Exception as ex:
            print("⚠ état illisible :", ex)
    if nouveau["nb_trades"] == 0 and os.path.exists(F_TRADES):      # filet : reconstruit depuis le CSV des trades
        t = pd.read_csv(F_TRADES)
        t = t[t["date"] == nouveau["date"]]
        nouveau["pnl_jour_eur"], nouveau["nb_trades"] = float(t.pnl_eur.sum()), len(t)
    if nouveau["pnl_jour_eur"] <= -RISQUE_JOUR_MAX_EUR + 1e-6:
        nouveau["stop_jour"] = True
    etat.clear(); etat.update(nouveau)


def sauver_etat(commit=None):
    os.makedirs(DOSSIER, exist_ok=True)
    json.dump(etat, open(F_ETAT, "w"), default=_enc, indent=1, ensure_ascii=False)
    if commit:
        git_sync(commit)


def _csv(path, ligne):
    os.makedirs(DOSSIER, exist_ok=True)
    pd.DataFrame([ligne]).to_csv(path, mode="a", index=False, header=not os.path.exists(path))


# ======================= FLUX YAHOO =======================
def telecharger(interval, period, essais=3):
    import yfinance as yf
    derniere = ""
    for _ in range(essais):
        try:
            df = yf.Ticker(SYMBOL).history(period=period, interval=interval, auto_adjust=False, prepost=False)
            if df is not None and not df.empty:
                df = df.rename(columns=str.lower)[["open", "high", "low", "close"]].dropna()
                idx = df.index
                df.index = (idx.tz_localize("UTC") if idx.tz is None else idx).tz_convert(TZ)
                return df[~df.index.duplicated(keep="last")].sort_index()
            derniere = "réponse vide"
        except Exception as e:
            derniere = str(e)[:100]
        _t.sleep(2)
    raise RuntimeError(f"Yahoo {interval}/{period} : {derniere}")


# ======================= NEWS =======================
def charger_calendrier():
    try:
        r = requests.get(CALENDRIER_URL, timeout=15, headers={"User-Agent": "Mozilla/5.0"})
        r.raise_for_status()
        ev = []
        for x in r.json():
            if x.get("impact") != "High" or x.get("country") not in DEVISES_NEWS:
                continue
            titre = x.get("title", "")
            ev.append({"ts": pd.to_datetime(x["date"], utc=True).tz_convert(TZ), "titre": titre, "pays": x["country"],
                       "jour": any(m.lower() in titre.lower() for m in MOTS_JOUR_BLOQUE)})
        CAL.update(events=ev, ok=True, maj=maintenant(), erreur="")
    except Exception as e:
        CAL["erreur"], CAL["maj"] = str(e)[:100], maintenant()


def statut_news(debut, fin):
    if debut.strftime("%Y-%m-%d") in JOURS_BLOQUES_MANUEL:
        return True, "jour bloqué (liste manuelle)"
    if not CAL["ok"]:
        return CALENDRIER_OBLIGATOIRE, f"calendrier économique indisponible ({CAL['erreur']})"
    for e in CAL["events"]:
        if e["ts"].date() != debut.date():
            continue
        if e["jour"]:
            return True, f"jour à news majeure : {e['pays']} {e['titre']} {e['ts']:%H:%M}"
        if e["ts"] - dt.timedelta(minutes=NEWS_AVANT_MIN) <= fin and debut <= e["ts"] + dt.timedelta(minutes=NEWS_APRES_MIN):
            return True, f"fenêtre news : {e['pays']} {e['titre']} {e['ts']:%H:%M}"
    return False, ""


def minutes_avant_news(now):
    m = [(e["ts"] - now).total_seconds() / 60 for e in CAL["events"] if e["ts"] >= now and e["ts"].date() == now.date()]
    return round(min(m), 1) if m else None


def evenements_du_jour(now):
    return [f"{e['ts']:%H:%M} {e['pays']} {e['titre']}" for e in CAL["events"] if e["ts"].date() == now.date()]


# ======================= RISQUE =======================
def preparer_trade(sl_pts, now, latence):
    if etat["stop_jour"]:
        return False, 0.0, f"perte journalière max atteinte ({etat['pnl_jour_eur']:+.0f} €)"
    if etat["nb_trades"] >= MAX_TRADES_JOUR:
        return False, 0.0, f"max {MAX_TRADES_JOUR} trades/jour atteint"
    if latence is not None and latence > LATENCE_FLUX_MAX_MIN:
        return False, 0.0, f"flux Yahoo en retard de {latence:.0f} min (> {LATENCE_FLUX_MAX_MIN})"
    bloque, motif = statut_news(now, now + dt.timedelta(minutes=PAS))
    if bloque:
        return False, 0.0, motif
    restant = RISQUE_JOUR_MAX_EUR + etat["pnl_jour_eur"]
    budget = min(RISQUE_TRADE_MAX_EUR, restant)
    perte_pts = sl_pts + SLIPPAGE_PTS + COUT_ALLER_RETOUR_PTS
    taille = round(math.floor(budget / (VALEUR_POINT_EUR * perte_pts) / TAILLE_PAS + 1e-9) * TAILLE_PAS, 2)
    if taille < TAILLE_MIN:
        return False, 0.0, f"budget de risque insuffisant ({restant:.0f} € restants)"
    return True, taille, f"taille {taille:.1f} lot | risque max ≈ {taille * VALEUR_POINT_EUR * perte_pts:.0f} € | reste jour {restant:.0f} €"


# ======================= INDICATEURS + R11 =======================
def filtre_seance(df):
    return df[(df.index.time >= OUVERTURE) & (df.index.time < CLOTURE)]


def regression_glissante(close, n):
    pentes = np.full(len(close), np.nan); r2 = np.full(len(close), np.nan)
    if len(close) < n:
        return pentes, r2
    W = sliding_window_view(close, n)
    x = np.arange(n) - (n - 1) / 2
    sxx = (x ** 2).sum()
    ym = W.mean(axis=1)
    sxy = ((W - ym[:, None]) * x).sum(axis=1)
    syy = ((W - ym[:, None]) ** 2).sum(axis=1)
    pentes[n - 1:] = sxy / sxx
    with np.errstate(divide="ignore", invalid="ignore"):
        r2[n - 1:] = np.where(syy > 0, sxy ** 2 / (sxx * syy), 0.0)
    return pentes, r2


def calcul_indicateurs(df):
    d = df.copy()
    d["date"] = d.index.date
    d["ret"] = d.close.pct_change()
    med = d.ret.rolling(100, min_periods=30).median()
    mad = (d.ret - med).abs().rolling(100, min_periods=30).median()
    d["zr"] = (d.ret - med) / (1.4826 * mad.replace(0, np.nan))
    e20, e50 = d.close.ewm(span=20, adjust=False).mean(), d.close.ewm(span=50, adjust=False).mean()
    d["tendance"] = np.where((d.close > e20) & (e20 > e50), 1, np.where((d.close < e20) & (e20 < e50), -1, 0))
    d["biais"] = np.where(d.close >= d.groupby("date").open.transform("first"), 1, -1)
    d["Slope"], d["R2"] = regression_glissante(d.close.values.astype(float), FENETRE_REGIME)
    d["Slope_Pct"] = d.Slope / d.close * 100
    d["Regime"] = np.select(
        [(d.R2 > SEUIL_R2) & (d.Slope_Pct > SEUIL_PENTE_PCT), (d.R2 > SEUIL_R2) & (d.Slope_Pct < -SEUIL_PENTE_PCT)],
        ["TENDANCE HAUSSIÈRE", "TENDANCE BAISSIÈRE"], default="RANGE / LATÉRAL")
    return d


def calcul_indicateurs_minute(df):
    m = df.copy().sort_index()
    m = m[~m.index.duplicated(keep="last")]
    m["ema5"], m["ema13"] = m.close.ewm(span=5, adjust=False).mean(), m.close.ewm(span=13, adjust=False).mean()
    m["micro_tendance"] = np.where(m.ema5 > m.ema13, 1, np.where(m.ema5 < m.ema13, -1, 0))
    m["momentum_5m_pct"] = (m.close / m.close.shift(5) - 1) * 100
    m["momentum_10m_pct"] = (m.close / m.close.shift(10) - 1) * 100
    return m


def construire_d(hist, fin_complete):
    d_all = filtre_seance(hist)
    d_all = d_all[d_all.index + pd.Timedelta(minutes=PAS) <= fin_complete]
    return calcul_indicateurs(d_all) if len(d_all) >= 100 else None


def evaluer_signal_r11(d):
    last, jour = d.iloc[-1], d.index[-1].weekday()
    if jour not in JOURS_TRADING or pd.isna(last.zr):
        return 0, None, None
    raw = 1 if last.zr >= REF_ZMIN else (-1 if last.zr <= -REF_ZMIN else 0)
    if raw == 0 or raw != last.tendance or raw != last.biais:
        return 0, None, None
    regle = REGLES_JOUR.get(jour, {}).get("LONG" if raw == 1 else "SHORT")
    return (raw, regle[0], regle[1]) if regle else (0, None, None)


# ======================= POSITION VIRTUELLE =======================
def ouvrir_position(d, attente, heure):
    entree, sg = float(d.open.iloc[-1]), int(attente["sig"])
    etat["nb_trades"] += 1
    etat["position"] = {"sig": sg, "entree": entree, "sl": entree - sg * attente["sl_pts"], "tp": entree + sg * attente["tp_pts"],
                        "taille": attente["taille"], "max_favorable": 0.0, "max_defavorable": 0.0,
                        "ts_entree": d.index[-1], "verif_jusqua": d.index[-1], "msg_1m": False, "derniere_action": ""}
    etat["attente"] = None
    print(f"[{heure}] position virtuelle {'LONG' if sg == 1 else 'SHORT'} ouverte @ {entree:.2f}", flush=True)
    sauver_etat(f"R11 PRO : position ouverte {heure}")


def fermer_position(prix, motif, ts, conseil=False):
    p = etat["position"]; sg = p["sig"]
    pts = (prix - p["entree"]) * sg - COUT_ALLER_RETOUR_PTS
    eur = pts * p["taille"] * VALEUR_POINT_EUR
    etat["pnl_jour_eur"] += eur
    if etat["pnl_jour_eur"] <= -RISQUE_JOUR_MAX_EUR + 1e-6:
        etat["stop_jour"] = True
    _csv(F_TRADES, {"date": ts.strftime("%Y-%m-%d"), "ts_entree": p["ts_entree"].strftime("%H:%M"), "ts_sortie": ts.strftime("%H:%M"),
                    "direction": "LONG" if sg == 1 else "SHORT", "entree": round(p["entree"], 2), "sortie": round(prix, 2),
                    "taille": p["taille"], "pnl_pts": round(pts, 2), "pnl_eur": round(eur, 2), "motif": motif})
    etat["position"] = None
    tete = "🔴 SOLDER MAINTENANT" if conseil else ("✅ TAKE PROFIT" if eur > 0 else "❌ FERMETURE")
    tg(f"{tete} – {'LONG' if sg == 1 else 'SHORT'} ({motif}) @ {prix:.0f}\nRésultat {pts:+.1f} pts = {eur:+.1f} €\n"
       f"PnL jour {etat['pnl_jour_eur']:+.1f} € / limite -{RISQUE_JOUR_MAX_EUR:.0f}"
       + ("\n⛔ Limite atteinte : plus d'entrée aujourd'hui" if etat["stop_jour"] else ""))
    sauver_etat(f"R11 PRO : position fermée {ts:%H:%M}")


def verifier_sl_tp(position, bars, duree_min, fin_complete=None):
    sg, e = position["sig"], position["entree"]
    for ts, r in bars[bars.index >= position["verif_jusqua"]].iterrows():
        fav = r.high - e if sg == 1 else e - r.low
        defav = r.low - e if sg == 1 else e - r.high
        position["max_favorable"] = max(position["max_favorable"], fav)
        position["max_defavorable"] = min(position["max_defavorable"], defav)
        if fin_complete is None or ts + pd.Timedelta(minutes=duree_min) <= fin_complete:
            position["verif_jusqua"] = ts + pd.Timedelta(minutes=duree_min)
        if (r.low <= position["sl"]) if sg == 1 else (r.high >= position["sl"]):
            return "STOP LOSS", position["sl"]
        if (r.high >= position["tp"]) if sg == 1 else (r.low <= position["tp"]):
            return "TAKE PROFIT", position["tp"]
    return None


def securiser(ts):
    p = etat["position"]; sg = p["sig"]
    be = p["entree"] + sg * COUT_ALLER_RETOUR_PTS
    if (sg == 1 and be > p["sl"]) or (sg == -1 and be < p["sl"]):
        p["sl"] = be
        tg(f"🔒 SÉCURISER – {'LONG' if sg == 1 else 'SHORT'} : remontez votre stop au point mort ≈ {be:.0f}")
        sauver_etat(f"R11 PRO : SL point mort {ts:%H:%M}")


def contexte_position(d15, position, now, d1=None):
    der = d15.iloc[-1]
    micro = d1.iloc[-1] if d1 is not None and len(d1) else None
    prix = float(micro.close) if micro is not None else float(der.close)
    sg = int(position["sig"])
    pnl = (prix - position["entree"]) * sg
    fin = dt.datetime.combine(now.date(), CLOTURE, tzinfo=ZoneInfo(TZ))
    pnl_eur = (pnl - COUT_ALLER_RETOUR_PTS) * position["taille"] * VALEUR_POINT_EUR
    def _f(x): return float(x) if micro is not None and pd.notna(x) else None
    return {"direction": "LONG" if sg == 1 else "SHORT", "cours_actuel": prix, "pnl_points": pnl, "pnl_eur": pnl_eur,
            "pnl_jour_total_eur": etat["pnl_jour_eur"] + pnl_eur,
            "tendance_15m": int(der.tendance), "biais_intraday": int(der.biais), "regime_15m": str(der.Regime),
            "micro_tendance": int(micro.micro_tendance) if micro is not None else None,
            "momentum_5m_pct": _f(micro.momentum_5m_pct) if micro is not None else None,
            "momentum_10m_pct": _f(micro.momentum_10m_pct) if micro is not None else None,
            "minutes_avant_cloture": max(0, (fin - now).total_seconds() / 60), "minutes_avant_news": minutes_avant_news(now)}


def conseil_regle_position(ctx, now):
    long = ctx["direction"] == "LONG"
    sens = 1 if long else -1
    micro, mom5, mom10 = ctx["micro_tendance"], ctx["momentum_5m_pct"], ctx["momentum_10m_pct"]
    t15_contre, biais_contre = ctx["tendance_15m"] == -sens, ctx["biais_intraday"] == -sens
    reg = ctx["regime_15m"]
    reg_contre = ("BAISSIÈRE" in reg and long) or ("HAUSSIÈRE" in reg and not long)
    micro_contre = micro == -sens if micro is not None else False
    m5_contre = mom5 is not None and mom5 * sens <= -SEUIL_MOMENTUM_5M_PCT
    m10_contre = mom10 is not None and mom10 * sens < 0
    confirmation = micro_contre and m5_contre and m10_contre
    mn = ctx["minutes_avant_news"]
    if now.time() >= HEURE_LIMITE_POSITION:
        return "SORTIR", "fin de séance (clôture de sécurité avant 17h30)"
    if ctx["pnl_jour_total_eur"] <= -RISQUE_JOUR_MAX_EUR:
        return "SORTIR", f"plafond de perte journalière {RISQUE_JOUR_MAX_EUR:.0f} € atteint"
    if mn is not None and mn <= NEWS_FERMETURE_AVANT_MIN:
        return "SORTIR", f"news High dans {mn:.0f} min"
    if confirmation and (t15_contre or reg_contre):
        return "SORTIR", "retournement confirmé (1m + contexte 15m)"
    if confirmation:
        return "SECURISER", "retournement 1m confirmé ; protéger le gain"
    if micro_contre or m5_contre:
        return ("SECURISER", "pression contraire partielle ; protéger le gain") if ctx["pnl_points"] > 0 else \
               ("SURVEILLER", "mouvement contraire, confirmation insuffisante")
    if t15_contre and reg_contre:
        return "SORTIR", "tendance 15m et régime contre la position"
    if now.time() >= HEURE_SURVEILLANCE_RENFORCEE and ctx["pnl_points"] > 0 and biais_contre:
        return "SECURISER", "gain en fin de séance, biais intraday défavorable"
    return "GARDER", "pas de retournement confirmé"


def gerer_position_15m(d, now, heure):
    p = etat["position"]
    res = verifier_sl_tp(p, d, PAS)
    if res:
        return fermer_position(res[1], res[0], now)
    ctx = contexte_position(d, p, now)
    action, raison = conseil_regle_position(ctx, now)
    print(f"[{heure}] GESTION {ctx['direction']} {ctx['pnl_points']:+.1f} pts ({ctx['pnl_eur']:+.0f} €) | {action} — {raison}", flush=True)
    if action == "SORTIR":
        return fermer_position(ctx["cours_actuel"], raison, now, conseil=True)
    if action == "SECURISER" and p["derniere_action"] != "SECURISER":
        p["derniere_action"] = "SECURISER"
        tg(f"🟠 SÉCURISER recommandé – {ctx['direction']} ({ctx['pnl_points']:+.0f} pts) : {raison}")
        sauver_etat()


def gerer_position_1m(m1, fin_complete, d, now):
    p = etat["position"]
    if not p["msg_1m"]:
        p["msg_1m"] = True
        tg(f"⏱ Fin de séance : surveillance 1 min activée – {'LONG' if p['sig'] == 1 else 'SHORT'} @ {p['entree']:.0f} "
           f"(SL {p['sl']:.0f} | TP {p['tp']:.0f}). Décision solder/garder à chaque minute, clôture forcée 17:29.")
    res = verifier_sl_tp(p, m1, 1, fin_complete)
    if res:
        return fermer_position(res[1], res[0], now)
    m_all = m1[m1.index + pd.Timedelta(minutes=1) <= fin_complete]
    if len(m_all) < 15:
        return
    ctx = contexte_position(d, p, now, calcul_indicateurs_minute(m_all))
    action, raison = conseil_regle_position(ctx, now)
    print(f"[{now:%H:%M}] 1m {ctx['direction']} {ctx['pnl_points']:+.1f} pts ({ctx['pnl_eur']:+.0f} €) | {action} — {raison}", flush=True)
    if action == "SORTIR":
        return fermer_position(ctx["cours_actuel"], raison, now, conseil=True)
    if action == "SECURISER" and ctx["pnl_points"] > COUT_ALLER_RETOUR_PTS:
        securiser(now)


# ======================= SUIVI DES SIGNAUX (tous, y compris bloqués) =======================
def _ecrire_suivi(s, prix, motif):
    sg = s["sig"]
    _csv(F_SUIVI, {"ts_signal": s["ts"].strftime("%Y-%m-%d %H:%M"), "direction": "LONG" if sg == 1 else "SHORT",
                   "entree": round(s["entree"], 2), "sortie": round(prix, 2),
                   "resultat_pts": round((prix - s["entree"]) * sg - COUT_ALLER_RETOUR_PTS, 2), "motif": motif,
                   "bloque": s["bloque"]})
    etat["suivi"].remove(s)


def maj_suivi(d, ts_actuel):
    haut, bas, close_px, open_px = (float(d.high.iloc[-1]), float(d.low.iloc[-1]), float(d.close.iloc[-1]), float(d.open.iloc[-1]))
    for s in etat["suivi"][:]:
        if s["entree"] is None:
            if ts_actuel <= s["ts"]:
                continue
            s["entree"], s["sl"], s["tp"] = open_px, open_px - s["sig"] * s["sl_pts"], open_px + s["sig"] * s["tp_pts"]
        sg = s["sig"]
        sl_t = bas <= s["sl"] if sg == 1 else haut >= s["sl"]
        tp_t = haut >= s["tp"] if sg == 1 else bas <= s["tp"]
        if sl_t: _ecrire_suivi(s, s["sl"], "SL")
        elif tp_t: _ecrire_suivi(s, s["tp"], "TP")


def solder_suivi_fin(d):
    for s in etat["suivi"][:]:
        if s["entree"] is None:
            etat["suivi"].remove(s)
        else:
            _ecrire_suivi(s, float(d.close.iloc[-1]), "CLOTURE_JOUR")


def traiter_signal(d, sig, sl_pts, tp_pts, now, ts_actuel, heure, latence):
    direction = "LONG" if sig == 1 else "SHORT"
    prix = float(d.close.iloc[-1])
    sl_t, tp_t = prix - sig * sl_pts, prix + sig * tp_pts
    ok, taille, motif = preparer_trade(sl_pts, now, latence)
    etat["suivi"].append(dict(ts=ts_actuel, sig=sig, sl_pts=sl_pts, tp_pts=tp_pts, entree=None, bloque="" if ok else motif))
    _csv(F_SIGNAUX, {"ts": ts_actuel.strftime("%Y-%m-%d %H:%M"), "direction": direction, "prix": round(prix, 2),
                     "sl": round(sl_t, 2), "tp": round(tp_t, 2), "taille": taille, "statut": "VALIDE" if ok else "BLOQUE", "motif": motif})
    if not ok:
        tg(f"⛔ Signal {direction} {heure} BLOQUÉ : {motif}")
    else:
        etat["attente"] = dict(ts=ts_actuel, sig=sig, sl_pts=sl_pts, tp_pts=tp_pts, taille=taille)
        tg(f"{'🟢' if sig == 1 else '🔴'} SIGNAL {direction} DAX (R11) – bougie {heure}\n"
           f"Entrée : maintenant, ≈ {prix:.0f}\nSL {sl_t:.0f} ({sl_pts:.0f} pts) | TP {tp_t:.0f} ({tp_pts:.0f} pts)\n"
           f"{motif}\nRégime : {d.Regime.iloc[-1]}\n(SL/TP à recalculer sur votre prix d'exécution)")
    sauver_etat(f"R11 PRO : signal {direction} {heure}")


# ======================= BOUCLE PRINCIPALE =======================
def main():
    now = maintenant()
    if now.weekday() not in JOURS_TRADING or now.time() >= CLOTURE:
        print("Jour non tradé ou séance terminée : rien à faire."); return
    if now.time() < time(8, 50):
        print("Déclenchement cron anticipé (heure d'été/hiver) : arrêt."); return
    fin_segment = FIN_MATIN if now.time() < FIN_MATIN else CLOTURE
    segment = "matin" if fin_segment == FIN_MATIN else "après-midi"

    charger_etat(now)
    charger_calendrier()
    hist = telecharger("15m", "30d")
    if len(filtre_seance(hist)) < 110:
        hist = telecharger("15m", "60d")
    bloque, motif = statut_news(now, now.replace(hour=17, minute=30))
    tg(f"▶️ Démarré ({segment}) – {now:%a %d/%m %H:%M}\nPnL jour {etat['pnl_jour_eur']:+.1f} € | trades {etat['nb_trades']}/{MAX_TRADES_JOUR}"
       f"{' | ⛔ STOP JOURNÉE' if etat['stop_jour'] else ''}\n"
       f"News : {'⛔ ' + motif if bloque else 'aucune restriction'} | High du jour : {', '.join(evenements_du_jour(now)) or 'aucune'}"
       f"{chr(10) + '⚠ Position virtuelle déjà ouverte (reprise)' if etat['position'] else ''}")

    dernier = etat.get("dernier")
    d, latence, echecs, premiere = None, None, 0, True
    while True:
        now = maintenant()
        if now.time() >= fin_segment or now.weekday() not in JOURS_TRADING:
            break
        if now.time() < OUVERTURE:
            _t.sleep(30); continue
        if not premiere:
            cible = now.replace(second=0, microsecond=0) + dt.timedelta(minutes=1, seconds=DELAI_APRES_MINUTE_S)
            _t.sleep(max(1.0, (cible - now).total_seconds())); now = maintenant()
            if now.time() >= fin_segment: break
        premiere = False
        if CAL["maj"] is None or now - CAL["maj"] > dt.timedelta(minutes=CALENDRIER_RAFRAICHIR_MIN):
            charger_calendrier()

        try:
            m1 = telecharger("1m", "1d"); echecs = 0
        except Exception as e:
            echecs += 1
            print(f"[{now:%H:%M}] ⚠ Yahoo 1m indisponible ({echecs}) : {str(e)[:80]}", flush=True)
            if echecs == 5 and etat["position"]:
                tg("⚠ Flux Yahoo coupé avec une position virtuelle ouverte : vérifiez manuellement !")
            continue
        if m1.index[-1].date() != now.date():
            print(f"[{now:%H:%M}] En attente des données du jour…", flush=True); continue
        fin_complete = m1.index[-1]
        latence = (now - fin_complete).total_seconds() / 60

        nouvelle = False
        ts_attendu = fin_complete.floor(f"{PAS}min") - pd.Timedelta(minutes=PAS)
        if d is None or dernier is None or ts_attendu > dernier:
            try:
                neuf = telecharger("15m", "5d")
                hist = pd.concat([hist, neuf]); hist = hist[~hist.index.duplicated(keep="last")].sort_index().iloc[-1500:]
                d_new = construire_d(hist, fin_complete)
                if d_new is not None and d_new.index[-1].date() == now.date():
                    if d is None:
                        d = d_new
                    if dernier is None or d_new.index[-1] > dernier:
                        d, nouvelle = d_new, True
            except Exception as e:
                print(f"[{now:%H:%M}] ⚠ Yahoo 15m indisponible : {str(e)[:80]}", flush=True)

        if etat["position"] is not None and now.time() >= HEURE_SURVEILLANCE_RENFORCEE and d is not None:
            gerer_position_1m(m1, fin_complete, d, now)

        if nouvelle:
            ts_actuel = dernier = d.index[-1]
            etat["dernier"] = ts_actuel
            heure = ts_actuel.strftime("%H:%M")
            retard = (now - (ts_actuel + pd.Timedelta(minutes=PAS))).total_seconds() / 60
            maj_suivi(d, ts_actuel)
            if etat["position"] is None and etat["attente"] is not None and ts_actuel > etat["attente"]["ts"]:
                ouvrir_position(d, etat["attente"], heure)
            if etat["position"] is not None and (ts_actuel + pd.Timedelta(minutes=PAS)).time() <= HEURE_SURVEILLANCE_RENFORCEE:
                gerer_position_15m(d, now, heure)
            sig, sl_pts, tp_pts = evaluer_signal_r11(d)
            if sig == 0:
                print(f"[{heure}] Aucun signal éligible.", flush=True)
            elif retard > RETARD_MAX_MIN:
                print(f"[{heure}] Signal trop ancien ({retard:.0f} min), ignoré.", flush=True)
            elif etat["position"] is not None or etat["attente"] is not None:
                print(f"[{heure}] Signal ignoré : position déjà ouverte/en attente.", flush=True)
            elif now.time() >= HEURE_SURVEILLANCE_RENFORCEE:
                print(f"[{heure}] Signal ignoré : plus d'entrée après {HEURE_SURVEILLANCE_RENFORCEE:%H:%M}.", flush=True)
            else:
                traiter_signal(d, sig, sl_pts, tp_pts, now, ts_actuel, heure, latence)
            sauver_etat()

    # --- fin de segment ---
    now = maintenant()
    if fin_segment == CLOTURE:
        if etat["position"] is not None:
            prix = float(m1.close.iloc[-1]) if 'm1' in locals() and len(m1) else float(d.close.iloc[-1])
            fermer_position(prix, "clôture fin de séance", now, conseil=True)
        if d is not None:
            solder_suivi_fin(d)
        tg(f"📊 Bilan {now:%d/%m} : PnL {etat['pnl_jour_eur']:+.1f} € | trades {etat['nb_trades']}/{MAX_TRADES_JOUR}")
        sauver_etat("R11 PRO : bilan de la journée")
    else:
        print(f"Fin du segment matin. Position ouverte : {etat['position'] is not None}", flush=True)
        sauver_etat("R11 PRO : fin du segment matin")


if __name__ == "__main__":
    main()
