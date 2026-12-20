import os, json, math, time, requests
import pandas as pd
import numpy as np

ACTIVOS = ["BTCUSDT", "NEARUSDT", "XRPUSDT", "BNBUSDT", "ETHUSDT", "SOLUSDT", "OPUSDT", "ADAUSDT", "AVAXUSDT"]
REGLAS = {
    "BTCUSDT":  {"step": 0.001, "min_q": 0.001, "min_n": 100.0},
    "NEARUSDT": {"step": 0.1,   "min_q": 0.1,   "min_n": 5.0},
    "XRPUSDT":  {"step": 0.1,   "min_q": 0.1,   "min_n": 5.0},
    "BNBUSDT":  {"step": 0.01,  "min_q": 0.01,  "min_n": 5.0},
    "ETHUSDT":  {"step": 0.001, "min_q": 0.001, "min_n": 20.0},
    "SOLUSDT":  {"step": 0.01,  "min_q": 0.01,  "min_n": 5.0},
    "OPUSDT":   {"step": 0.1,   "min_q": 0.1,   "min_n": 5.0},
    "ADAUSDT":  {"step": 1.0,   "min_q": 1.0,   "min_n": 5.0},
    "AVAXUSDT": {"step": 0.1,   "min_q": 0.1,   "min_n": 5.0}
}
PROTO = "https" + ":" + "//"

def enviar_telegram(msg):
    tk = os.getenv("TELEGRAM_TOKEN", "").strip()
    cid = os.getenv("TELEGRAM_CHAT_ID", "").strip()
    if tk and cid:
        url = PROTO + "/".join(["api.telegram.org", "bot" + tk, "sendMessage"])
        for intento in range(3):
            try:
                requests.post(url, json={"chat_id": cid, "text": msg, "parse_mode": "Markdown"}, timeout=15)
                break
            except Exception as e:
                print(f"Error Telegram (intento {intento + 1}):", e)
                time.sleep(2)

def cargar_estado():
    if os.path.exists("estado_bot.json"):
        try:
            with open("estado_bot.json", "r") as f:
                return json.load(f)
        except Exception:
            pass
    return {"balance": 60.00, "ultimas_velas": {}, "posiciones": {}, "historial": []}

def guardar_estado(st):
    with open("estado_bot.json", "w") as f:
        json.dump(st, f, indent=2)
    if st["historial"]:
        pd.DataFrame(st["historial"]).to_csv("historial_trades.csv", index=False)

def ajustar_lote(sym, qty_t, precio):
    r = REGLAS[sym]
    qty = round(math.floor(qty_t / r["step"]) * r["step"], 6)
    return qty if (qty >= r["min_q"] and (qty * precio) >= r["min_n"]) else 0.0

def descargar_futuros_4h(sym, limite=1000):
    try:
        contrato = sym.replace("USDT", "_USDT")
        url_g = PROTO + "/".join(["api.gateio.ws", "api", "v4", "futures", "usdt", "candlesticks"])
        r = requests.get(url_g, params={"contract": contrato, "interval": "4h", "limit": min(limite, 1000)}, timeout=15)
        if r.status_code == 200:
            lista = r.json()
            if lista and len(lista) > 50:
                df = pd.DataFrame(lista)[["t", "o", "h", "l", "c", "v"]].iloc[:-1].reset_index(drop=True)
                df.columns = ["ot", "o", "h", "l", "c", "v"]
                for col in ["o", "h", "l", "c", "v"]:
                    df[col] = df[col].astype(float)
                df["ot"] = (df["ot"].astype(np.int64)) * 1000
                return preparar_4h(df)
        else:
            print(f"[WARN] {contrato} HTTP {r.status_code}")
    except Exception as e:
        print(f"[ERR] {sym}: {e}")
    return pd.DataFrame()

def preparar_4h(df):
    df["dt_vet"] = pd.to_datetime(df["ot"], unit="ms", utc=True).dt.tz_convert("Etc/GMT+4")
    up = df["h"] - df["h"].shift(1)
    dn = df["l"].shift(1) - df["l"]
    pdm = np.where((up > dn) & (up > 0), up, 0.0)
    mdm = np.where((dn > up) & (dn > 0), dn, 0.0)
    tr = np.maximum(df["h"] - df["l"], np.maximum(abs(df["h"] - df["c"].shift(1)), abs(df["l"] - df["c"].shift(1))))
    df["atr"] = tr.ewm(alpha=1/14, adjust=False).mean()
    pdi = 100.0 * pd.Series(pdm, index=df.index).ewm(alpha=1/14, adjust=False).mean() / df["atr"].replace(0, np.nan)
    mdi = 100.0 * pd.Series(mdm, index=df.index).ewm(alpha=1/14, adjust=False).mean() / df["atr"].replace(0, np.nan)
    dx = 100.0 * abs(pdi - mdi) / (pdi + mdi).replace(0, np.nan)
    df["adx"] = dx.ewm(alpha=1/14, adjust=False).mean()
    df["ema200"] = df["c"].ewm(span=200, adjust=False).mean()
    df["don_h"] = df["h"].rolling(48).max().shift(1)
    df["don_l"] = df["l"].rolling(48).min().shift(1)
    return df.dropna().reset_index(drop=True)

def ejecutar_ciclo():
    st = cargar_estado()
    for sym in ACTIVOS:
        df = descargar_futuros_4h(sym, 1000)
        if df.empty or len(df) < 10: continue
        ult_registrada = st.get("ultimas_velas", {}).get(sym, 0)
        if ult_registrada == 0:
            indices_nuevos = [len(df) - 1]
        else:
            indices_nuevos = [idx for idx in range(len(df)) if int(df["ot"].iloc[idx]) > ult_registrada]
        if not indices_nuevos: continue

        for idx in indices_nuevos:
            vela = df.iloc[idx]
            ult_ms = int(vela["ot"])
            h_vet = vela["dt_vet"].strftime("%Y-%m-%d %H:%M")
            h_tv = h_vet

            if sym in st["posiciones"]:
                p = st["posiciones"][sym]
                atr_v = float(vela["atr"])
                if p["dir"] == "LONG":
                    if float(vela["l"]) <= p["sl"]:
                        xp = p["sl"]
                        neto = ((xp - p["ep"]) * p["qty"]) - ((p["qty"] * p["ep"] + p["qty"] * xp) * 0.0005)
                        st["balance"] = round(st["balance"] + neto, 2)
                        st["historial"].append({"Activo": sym, "Dir": "LONG", "Entrada": p["tin"], "Salida": h_vet, "Motivo": "TRAIL_SL", "PyG": round(neto, 2), "Balance": st["balance"]})
                        del st["posiciones"][sym]
                        enviar_telegram(f"[CIERRE] *B09-DONCHIAN-4HV2 LONG ({sym})*\nMotivo: `TRAIL_SL` | PyG: `${neto:+.2f}`\nBalance: `${st['balance']:.2f}` | VET: `{h_vet}`")
                    else:
                        p["ext_p"] = max(p["ext_p"], float(vela["h"]))
                        p["sl"] = round(max(p["sl"], p["ext_p"] - atr_v * 4.0), 4)
                else:
                    if float(vela["h"]) >= p["sl"]:
                        xp = p["sl"]
                        neto = ((p["ep"] - xp) * p["qty"]) - ((p["qty"] * p["ep"] + p["qty"] * xp) * 0.0005)
                        st["balance"] = round(st["balance"] + neto, 2)
                        st["historial"].append({"Activo": sym, "Dir": "SHORT", "Entrada": p["tin"], "Salida": h_vet, "Motivo": "TRAIL_SL", "PyG": round(neto, 2), "Balance": st["balance"]})
                        del st["posiciones"][sym]
                        enviar_telegram(f"[CIERRE] *B09-DONCHIAN-4HV2 SHORT ({sym})*\nMotivo: `TRAIL_SL` | PyG: `${neto:+.2f}`\nBalance: `${st['balance']:.2f}` | VET: `{h_vet}`")
                    else:
                        p["ext_p"] = min(p["ext_p"], float(vela["l"]))
                        p["sl"] = round(min(p["sl"], p["ext_p"] + atr_v * 4.0), 4)

            if sym not in st["posiciones"] and st["balance"] > 10.0 and float(vela["adx"]) >= 22.0:
                c, atr, ema = float(vela["c"]), float(vela["atr"]), float(vela["ema200"])
                dh, dl = float(vela["don_h"]), float(vela["don_l"])
                dist = atr * 2.5
                if dist > 0 and (dist / c) <= 0.12:
                    if c > dh and c > ema:
                        sl = round(c - dist, 4)
                        qty = ajustar_lote(sym, min((st["balance"] * 0.0050) / dist, (st["balance"] * 10.0) / c), c)
                        if qty > 0:
                            st["posiciones"][sym] = {"dir": "LONG", "ep": c, "sl": sl, "ext_p": float(vela["h"]), "qty": qty, "tin": h_vet}
                            enviar_telegram(f"[ENTRADA] *B09-DONCHIAN-4HV2 - {sym}*\nLado: *LONG* (`Don48 + EMA200 + ADX>=22`)\nPrecio: `{c:.4f}` | SL Ini: `{sl:.4f}`\nVET: `{h_vet}` | *TV 4H: `{h_tv}`*")
                    elif c < dl and c < ema:
                        sl = round(c + dist, 4)
                        qty = ajustar_lote(sym, min((st["balance"] * 0.0050) / dist, (st["balance"] * 10.0) / c), c)
                        if qty > 0:
                            st["posiciones"][sym] = {"dir": "SHORT", "ep": c, "sl": sl, "ext_p": float(vela["l"]), "qty": qty, "tin": h_vet}
                            enviar_telegram(f"[ENTRADA] *B09-DONCHIAN-4HV2 - {sym}*\nLado: *SHORT* (`Don48 + EMA200 + ADX>=22`)\nPrecio: `{c:.4f}` | SL Ini: `{sl:.4f}`\nVET: `{h_vet}` | *TV 4H: `{h_tv}`*")

            st.setdefault("ultimas_velas", {})[sym] = ult_ms
    guardar_estado(st)
    if os.getenv("GITHUB_EVENT_NAME") == "workflow_dispatch":
        enviar_telegram(f"[B09-DONCHIAN-4HV2] Test Shadow Futuros OK. Balance: `${st['balance']:.2f}`.")

if __name__ == "__main__":
    ejecutar_ciclo()
