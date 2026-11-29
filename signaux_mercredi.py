import os, json, requests
import pandas as pd, yfinance as yf
from log_signal import log_signal

SYSTEME = "STRATEGIE MERCREDI"
FUSEAU = "Europe/Paris"
INTERVALLE_MIN = 15
FENETRE_MIN = int(os.environ.get("FENETRE_MIN", "30"))
SENT_FILE = "sent_mercredi_ma50.json"
TOKEN = os.environ["TELEGRAM_TOKEN"]
CHAT_ID = os.environ["TELEGRAM_CHAT_ID"]

def charger():
    df = yf.download("^GDAXI", period="30d", interval="15m", progress=False, auto_adjust=False)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df.rename(columns=str.lower).dropna(subset=["close"])
    df.index = (df.index.tz_localize("UTC") if df.index.tz is None else df.index).tz_convert(FUSEAU)
    now = pd.Timestamp.now(tz=FUSEAU)
    if len(df) and df.index[-1] + pd.Timedelta(minutes=INTERVALLE_MIN) > now:
        df = df.iloc[:-1]                       # bougie en cours retirée
    return df

def telegram(txt):
    r = requests.post(f"https://api.telegram.org/bot{TOKEN}/sendMessage",
                      data={"chat_id": CHAT_ID, "text": txt}, timeout=20)
    r.raise_for_status()

def main():
    df = charger()
    df["ret"] = df["close"].pct_change()
    df["ma_50"] = df["close"].rolling(50).mean()
    df["regime"] = "range"
    df.loc[df["close"] > df["ma_50"] * 1.002, "regime"] = "tendance_haussiere"
    df.loc[df["close"] < df["ma_50"] * 0.998, "regime"] = "tendance_baissiere"
    df["signal_brut"] = ""
    df.loc[(df["regime"] == "tendance_haussiere") & (df["ret"] < -0.001), "signal_brut"] = "LONG"
    df.loc[(df["regime"] == "tendance_baissiere") & (df["ret"] > 0.001), "signal_brut"] = "SHORT"

    debut = pd.Timestamp.now(tz=FUSEAU) - pd.Timedelta(minutes=FENETRE_MIN)
    recent = df[df.index >= debut]

    sent = json.load(open(SENT_FILE)) if os.path.exists(SENT_FILE) else []
    for ts, r in recent.iterrows():
        direction = r["signal_brut"]
        if not direction:
            continue
        ts_utc = ts.tz_convert("UTC")
        if ts_utc.weekday() != 2:                       # mercredi uniquement
            continue
        h = ts.hour + ts.minute / 60.0
        if not (9.0 <= h <= 17.0):                      # session 9h-17h Paris
            continue
        if direction == "SHORT" and ts_utc.hour in (11, 13):
            continue
        cle = f"{ts.isoformat()}_{direction}"
        if cle in sent:
            continue
        emoji = "🟢" if direction == "LONG" else "🔴"
        telegram(
            f"📅 STRATÉGIE MERCREDI\n"
            f"{emoji} Signal MA50 DAX {direction}\n"
            f"Heure (Paris) : {ts.strftime('%d/%m %H:%M')}\n"
            f"Entrée : {r['close']:.1f}\n"
            f"MA50 : {r['ma_50']:.1f}")
        log_signal(SYSTEME, ts, direction, r["close"])
        sent.append(cle)
    json.dump(sent[-200:], open(SENT_FILE, "w"))

if __name__ == "__main__":
    main()
