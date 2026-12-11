import os, datetime as dt, requests
from collections import deque
from zoneinfo import ZoneInfo
import r11_mercredi as r11

def telegram(msg):
    tok, chat = os.getenv("TELEGRAM_TOKEN", ""), os.getenv("TELEGRAM_CHAT_ID", "")
    if not (tok and chat):
        print("⚠ TELEGRAM_TOKEN / TELEGRAM_CHAT_ID absents"); return
    try:
        rep = requests.post(f"https://api.telegram.org/bot{tok}/sendMessage",
                            data={"chat_id": chat, "text": msg}, timeout=20)
        if not rep.ok: print("Erreur Telegram :", rep.text)
    except Exception as e:
        print("Erreur Telegram :", e)

class Journal(deque):
    """Affiche chaque ligne et envoie les événements importants sur Telegram."""
    def append(self, ligne):
        super().append(ligne); print(ligne, flush=True)
        if any(k in ligne for k in ("POSITION VIRTUELLE", "Sécurisation", "REFUSÉ")):
            telegram("R11 mercredi\n" + ligne)

# --- adaptation headless ---
r11.deque = Journal                       # journal -> Telegram
r11.declencher_alarme = telegram          # alarme Colab -> Telegram
r11.afficher = lambda *a, **k: None       # pas de graphique
r11.IA_ACTIF = os.getenv("IA_ACTIF", "0") == "1"

now = dt.datetime.now(ZoneInfo(r11.TZ))
if os.getenv("FORCE_TEST") == "true":     # test manuel un autre jour
    r11.JOUR_TRADING = now.weekday()

if now.weekday() != r11.JOUR_TRADING:
    print("Pas un mercredi, arrêt."); raise SystemExit

if os.getenv("SESSION", "matin") == "matin":
    telegram("👋 Bienvenue mercredi ! Le robot R11 est connecté "
             f"({now:%d/%m %H:%M}). Positions virtuelles, aucun ordre réel.")

r11.main()
