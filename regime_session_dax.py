"""DAX - régime de volatilité + session -> message Telegram au début de la session du matin, de l'après-midi et de l'ouverture américaine.
Exécution unique, prévue pour GitHub Actions."""
import os
import sys
import datetime as dt
from zoneinfo import ZoneInfo
import requests
import pandas as pd
import yfinance as yf

# ========== CONFIGURATION ==========
TITRE = "DAX Régime & Session"
TICKER = "^GDAXI"
JOURNAL = "journal/regime_session.csv"
PARIS = ZoneInfo("Europe/Paris")

SESSIONS_DEBUT = {"Matin": dt.time(9, 0), "Après-midi": dt.time(12, 15),
                  "Américaine": dt.time(15, 30)}                       # heure de Paris
FENETRE_ENVOI_MIN = 60              # envoie jusqu'à 60 min après le début de la session (retards du cron)
EXCLURE_JOUR_EN_COURS = True        # volatilité sur les 20 dernières séances CLÔTURÉES (comme vol20_daily)
# Règles propres à l'ouverture US : dict {régime: (recommandation, paramètres)} ou None pour reprendre
# celles de l'après-midi (aucun paramètre dédié n'a été validé pour l'instant).
REGLES_AMERICAINE = None
SEUIL_CALME, SEUIL_AGITE = 112.0, 168.0
VOL_PAR_DEFAUT = 140.0

TOKEN = os.getenv("TELEGRAM_TOKEN", "")
CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "")


def envoyer_telegram(texte):
    r = requests.post(
        f"https://api.telegram.org/bot{TOKEN}/sendMessage",
        data={"chat_id": CHAT_ID, "text": texte}, timeout=20)
    r.raise_for_status()


# ========== SESSION ==========
def session_courante(maintenant):
    if maintenant.weekday() >= 5:
        return None, "Weekend : marché fermé."
    h = maintenant.time()
    if dt.time(9, 0) <= h < dt.time(12, 0):
        return "Matin", None
    if dt.time(15, 30) <= h < dt.time(16, 30):
        return "Américaine", None
    if dt.time(12, 15) <= h < dt.time(15, 30):
        return "Après-midi", None
    if dt.time(12, 0) <= h < dt.time(12, 15):
        return "Transition (Midi)", None
    if dt.time(16, 30) <= h < dt.time(17, 30):
        return "Fin de séance (Après 16h30)", None
    return None, f"Marché fermé (heure : {h.strftime('%H:%M')})."


# ========== VOLATILITÉ ==========
def calculer_volatilite(maintenant):
    """Retourne (volatilité en points de base, dernier cours, source_ok)."""
    try:
        hist = yf.Ticker(TICKER).history(period="60d")      # 60 j pour avoir 20 rendements complets
        close = hist["Close"].dropna()
        if EXCLURE_JOUR_EN_COURS and close.index[-1].date() == maintenant.date():
            close = close.iloc[:-1]
        retours = close.pct_change()
        vol = retours.rolling(20).std().iloc[-1] * 100 * 100
        if pd.isna(vol):
            raise ValueError("pas assez de données pour 20 rendements")
        return float(vol), float(close.iloc[-1]), True
    except Exception as e:
        print(f"[ERREUR] Volatilité indisponible : {e}")
        return VOL_PAR_DEFAUT, None, False


def classer_regime(vol):
    if vol < SEUIL_CALME:
        return "Calme"
    if vol < SEUIL_AGITE:
        return "Normal"
    return "Agité"


# ========== RECOMMANDATION ==========
def recommandation(session, regime):
    if session == "Matin":
        if regime in ("Calme", "Normal"):
            return "TRADING AUTORISÉ (Mean Reversion)", {
                "SL": "40 points", "TP": "200 points",
                "Détention": "32 bougies (8 heures / Clôture 17h15)",
                "Espérance attendue": "+0.75 à +3.38 pts"}
        return "À L'ÉCART (Éviter l'impulsion impulsive du matin)", {
            "Pourquoi": "Régime Agité en matinée = Danger de cassure sans retour à la moyenne."}
    if session == "Américaine" and REGLES_AMERICAINE:
        return REGLES_AMERICAINE[regime]
    if session in ("Après-midi", "Américaine"):
        if regime == "Agité":
            return "TRADING AUTORISÉ (US Open Mean Reversion)", {
                "SL": "120 points", "TP": "80 points",
                "Détention": "12 bougies (3 heures)",
                "Espérance attendue": "+0.26 pt"}
        return "À L'ÉCART (Filtre d'impulsion inactif)", {
            "Pourquoi": "Régime Calme/Normal l'après-midi = Usure lente par le spread sans amplitude."}
    return "À L'ÉCART (Hors session optimisée)", {
        "Pourquoi": "Pas de configuration statistique validée pour ces horaires."}


def construire_message(maintenant, session, vol, cours, source_ok):
    regime = classer_regime(vol)
    reco, params = recommandation(session, regime)
    icone = "✅" if reco.startswith("TRADING") else "⛔"
    lignes = [TITRE,
              f"📅 {maintenant:%d/%m/%Y %H:%M} (Paris) - Session : {session}",
              f"Volatilité 20 j : {vol:.1f} (Régime : {regime})"]
    if cours:
        sigma_pts = vol / 10000 * cours
        lignes.append(f"Amplitude quotidienne typique (1σ) : ≈ {sigma_pts:.0f} pts")
    if not source_ok:
        lignes.append("⚠️ Donnée Yahoo indisponible : valeur par défaut utilisée")
    lignes.append(f"{icone} {reco}")
    for k, v in params.items():
        lignes.append(f"  • {k} : {v}")
    if session == "Américaine" and not REGLES_AMERICAINE:
        lignes.append("ℹ️ Ouverture US 15h30 : règles de l'après-midi appliquées")
    return "\n".join(lignes), reco


# ========== JOURNAL (anti-doublon) ==========
def deja_envoye(date, session):
    if not os.path.exists(JOURNAL):
        return False
    j = pd.read_csv(JOURNAL, sep=";")
    return not j[(j["date"] == str(date)) & (j["session"] == session)].empty


def ecrire_journal(maintenant, session, vol, regime, reco):
    os.makedirs(os.path.dirname(JOURNAL), exist_ok=True)
    pd.DataFrame([{"date": str(maintenant.date()), "session": session,
                   "heure": f"{maintenant:%H:%M}", "vol": round(vol, 1),
                   "regime": regime, "recommandation": reco}]).to_csv(
        JOURNAL, mode="a", sep=";", index=False, header=not os.path.exists(JOURNAL))


# ========== MAIN ==========
def main():
    if not TOKEN or not CHAT_ID:
        print("TELEGRAM_TOKEN / TELEGRAM_CHAT_ID manquants")
        sys.exit(1)

    if os.getenv("TEST_TELEGRAM", "").lower() == "true":
        envoyer_telegram(f"{TITRE}\n✅ Test : le workflow GitHub Actions envoie bien sur Telegram.")
        print("Message de test envoyé.")
        return

    forcer = os.getenv("FORCER", "").lower() == "true"
    maintenant = dt.datetime.now(PARIS)
    session, message_ferme = session_courante(maintenant)
    print(f"[{maintenant:%Y-%m-%d %H:%M} Paris] session = {session or message_ferme}")

    if forcer:                                   # envoi immédiat, sans fenêtre ni anti-doublon
        if session is None:
            envoyer_telegram(f"{TITRE}\n{message_ferme}")
            return
        vol, cours, ok = calculer_volatilite(maintenant)
        msg, _ = construire_message(maintenant, session, vol, cours, ok)
        envoyer_telegram(msg)
        return

    if session not in SESSIONS_DEBUT:
        print("Hors session Matin / Après-midi : rien à envoyer.")
        return

    debut = dt.datetime.combine(maintenant.date(), SESSIONS_DEBUT[session], tzinfo=PARIS)
    minutes = (maintenant - debut).total_seconds() / 60
    if minutes > FENETRE_ENVOI_MIN:
        print(f"Session commencée depuis {minutes:.0f} min : hors fenêtre d'envoi.")
        return
    if deja_envoye(maintenant.date(), session):
        print("Message de cette session déjà envoyé.")
        return

    vol, cours, ok = calculer_volatilite(maintenant)
    msg, reco = construire_message(maintenant, session, vol, cours, ok)
    envoyer_telegram(msg)
    print("Message envoyé.")
    ecrire_journal(maintenant, session, vol, classer_regime(vol), reco)


if __name__ == "__main__":
    main()
