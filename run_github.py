import os, re, glob, types, datetime as dt, requests
from collections import deque
from zoneinfo import ZoneInfo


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


def charger_script():
    """Trouve le script R11 par son contenu (nom libre), sans exécuter son main() final."""
    nom = os.getenv("R11_SCRIPT", "")
    fichiers = [f for f in glob.glob("**/*.py", recursive=True)
                if os.path.basename(f) != "run_github.py"]
    candidats = ([nom] if nom else []) + fichiers
    for c in candidats:
        if not (c and os.path.exists(c)):
            continue
        src = open(c, encoding="utf-8", errors="ignore").read()
        if "def evaluer_signal_r11" not in src:
            continue
        src = "\n".join(l for l in src.splitlines() if not l.lstrip().startswith("!"))
        src = re.sub(r"(?m)^main\(\)\s*$", "pass", src)
        mod = types.ModuleType("r11")
        mod.__file__ = c
        exec(compile(src, c, "exec"), mod.__dict__)
        print(f"Script chargé : {c}")
        return mod
    msg = ("⚠️ R11 mercredi : aucun fichier .py ne contient 'def evaluer_signal_r11'. "
           f"Fichiers : {sorted(glob.glob('**/*.py', recursive=True))}")
    print(msg); telegram(msg); raise SystemExit(1)


r11 = charger_script()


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

try:
    r11.main()
except Exception as e:
    telegram(f"⚠️ R11 mercredi : le script a planté : {str(e)[:300]}")
    raise
