import os
import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf
import plotly.graph_objects as go
from plotly.subplots import make_subplots

st.title("Forex Tracker")

JOURNAL = "journal.csv"

PAIRES = [
    "EURUSD", "GBPUSD", "USDJPY", "USDCHF", "AUDUSD", "USDCAD", "NZDUSD",
    "EURGBP", "EURJPY", "EURCHF", "EURAUD", "EURCAD", "EURNZD",
    "GBPJPY", "GBPCHF", "GBPAUD", "GBPCAD", "GBPNZD",
    "AUDJPY", "CADJPY", "CHFJPY", "NZDJPY",
    "AUDCAD", "AUDCHF", "AUDNZD", "CADCHF", "NZDCAD", "NZDCHF",
]

# Yahoo limite la période selon l'intervalle
PERIODES = {
    "1m": ["1d", "5d"],
    "5m": ["5d", "1mo"],
    "15m": ["5d", "1mo"],
    "1d": ["3mo", "6mo", "1y", "2y"],
}
PERIODE_MAX = {"1m": "5d", "5m": "1mo", "15m": "1mo", "1d": "2y"}

# ---- Paramètres (barre latérale) ----
st.sidebar.header("Paramètres du signal")
rsi_bas = st.sidebar.number_input("RSI bas (survendu)", 5, 50, 30)
rsi_haut = st.sidebar.number_input("RSI haut (suracheté)", 50, 95, 70)
seuil = st.sidebar.selectbox("Seuil du score", [1, 2, 3], index=1)
spread_pips = st.sidebar.number_input("Spread (pips)", 0.0, 10.0, 1.0, step=0.1)
pct_train = st.sidebar.slider("Part des données pour l'apprentissage (%)", 50, 90, 70)


# ---- Fonctions ----
@st.cache_data(ttl=300)
def charger(symbole, periode, intervalle):
    d = yf.download(symbole, period=periode, interval=intervalle, progress=False)
    if d.empty:
        return d
    d.columns = d.columns.get_level_values(0)
    return d


def pip_de(symbole):
    return 0.01 if "JPY" in symbole.upper() else 0.0001


def to_utc(ts):
    ts = pd.Timestamp(ts)
    if ts.tzinfo is None:
        return ts.tz_localize("UTC")
    return ts.tz_convert("UTC")


def indicateurs(d, pip):
    d = d.copy()
    d["MA20"] = d["Close"].rolling(20).mean()
    d["MA50"] = d["Close"].rolling(50).mean()
    delta = d["Close"].diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1/14, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1/14, adjust=False).mean()
    rs = avg_gain / avg_loss
    d["RSI"] = 100 - (100 / (1 + rs))
    d["Range"] = (d["High"] - d["Low"]) / pip
    return d


def part_plate(d):
    # Part (en %) des bougies sans aucun mouvement (High = Low)
    return float(((d["High"] - d["Low"]) == 0).mean() * 100)


def calcul_scores(d, rsi_b, rsi_h):
    s = (
        np.where(d["Close"] > d["MA20"], 1, -1)
        + np.where(d["MA20"] > d["MA50"], 1, -1)
        + np.where(d["RSI"] < rsi_b, 1, np.where(d["RSI"] > rsi_h, -1, 0))
    )
    return pd.Series(s, index=d.index)


def mouvements(d, scores, horizon, seuil_score):
    futur = d["Close"].shift(-horizon) - d["Close"]
    valide = d[["MA20", "MA50", "RSI"]].notna().all(axis=1) & futur.notna()
    direction = pd.Series(
        np.where(scores >= seuil_score, 1, np.where(scores <= -seuil_score, -1, 0)),
        index=d.index,
    )
    actif = valide & (direction != 0)
    return (direction * futur)[actif]


def resume(m, pip, spread):
    n = len(m)
    if n == 0:
        return None
    g = int((m > 0).sum())
    p = int((m < 0).sum())
    z = int((m == 0).sum())
    taux = g / (g + p) * 100 if (g + p) > 0 else 0.0
    net = float(m.mean()) / pip - spread
    return n, taux, z, net


def afficher(col, titre, m, pip):
    col.markdown("**" + titre + "**")
    r = resume(m, pip, spread_pips)
    if r is None:
        col.write("Aucun signal")
        return
    col.metric("Signaux", r[0])
    col.metric("Taux de réussite (hors nuls)", str(round(r[1], 1)) + " %")
    col.metric("Bougies sans mouvement", r[2])
    col.metric("Gain moyen net (pips)", str(round(r[3], 2)))


def alertes(d, rsi_b, rsi_h):
    res = []
    if len(d) < 60:
        return res
    last = d.iloc[-1]
    prev = d.iloc[-2]
    if last["RSI"] > rsi_h:
        res.append("RSI en zone de surachat (" + str(round(float(last["RSI"]), 1)) + ")")
    if last["RSI"] < rsi_b:
        res.append("RSI en zone de survente (" + str(round(float(last["RSI"]), 1)) + ")")
    if prev["MA20"] <= prev["MA50"] and last["MA20"] > last["MA50"]:
        res.append("Croisement haussier : MA20 vient de passer au-dessus de MA50")
    if prev["MA20"] >= prev["MA50"] and last["MA20"] < last["MA50"]:
        res.append("Croisement baissier : MA20 vient de passer sous MA50")
    rm = float(d["Range"].mean())
    rr = float(d["Range"].tail(5).mean())
    if rm > 0 and rr > 2 * rm:
        res.append("Volatilité forte : amplitude récente plus de 2 fois la moyenne")
    return res


def ajouter_journal(ligne):
    nouvelle = pd.DataFrame([ligne])
    if os.path.exists(JOURNAL):
        ancien = pd.read_csv(JOURNAL)
        doublon = (
            (ancien["ts_utc"] == ligne["ts_utc"])
            & (ancien["symbole"] == ligne["symbole"])
            & (ancien["intervalle"] == ligne["intervalle"])
            & (ancien["horizon"] == ligne["horizon"])
        ).any()
        if doublon:
            return False
        nouvelle = pd.concat([ancien, nouvelle], ignore_index=True)
    nouvelle.to_csv(JOURNAL, index=False)
    return True


def evaluer_journal(j):
    cache = {}
    statuts = []
    pips_nets = []
    for _, r in j.iterrows():
        cle = (r["symbole"], r["intervalle"])
        if cle not in cache:
            cache[cle] = charger(r["symbole"], PERIODE_MAX[r["intervalle"]],
                                 r["intervalle"])
        d = cache[cle]
        statut = "Données indisponibles"
        pips = np.nan
        if not d.empty:
            if d.index.tz is not None:
                idx = d.index.tz_convert("UTC")
            else:
                idx = d.index.tz_localize("UTC")
            ts = to_utc(r["ts_utc"])
            pos = idx.searchsorted(ts)
            if pos < len(idx) and idx[pos] == ts:
                sortie = pos + int(r["horizon"])
                if sortie < len(d):
                    px = float(d["Close"].iloc[sortie])
                    brut = float(r["direction"]) * (px - float(r["prix_entree"]))
                    pips = brut / pip_de(r["symbole"]) - float(r["spread"])
                    if brut > 0:
                        statut = "Gagné"
                    elif brut < 0:
                        statut = "Perdu"
                    else:
                        statut = "Nul"
                else:
                    statut = "En attente"
            else:
                statut = "Bougie introuvable"
        statuts.append(statut)
        pips_nets.append(pips)
    out = j.copy()
    out["statut"] = statuts
    out["pips_nets"] = pips_nets
    return out


# ---- Onglets ----
tab_analyse, tab_journal, tab_scan = st.tabs(
    ["Analyse", "Journal (paper trading)", "Scan des paires"])

# ======== ONGLET SCAN ========
with tab_scan:
    st.write("Teste le signal sur les 28 paires (résultats sur la partie Test). "
             "La colonne 'Bougies plates' indique la part de bougies sans mouvement : "
             "au-dessus de 50 %, les données sont peu fiables.")
    combo = st.selectbox("Intervalle / Période",
                         ["15m / 1mo", "5m / 1mo", "1d / 2y"], key="scan_combo")
    h_scan = st.selectbox("Horizon (bougies)", [1, 3, 5, 10], index=1, key="scan_h")

    if st.button("Lancer le scan"):
        interv, per = [x.strip() for x in combo.split("/")]
        lignes = []
        barre = st.progress(0)
        for i, p in enumerate(PAIRES):
            sym = p + "=X"
            d = charger(sym, per, interv)
            if not d.empty and len(d) > 100:
                pp = pip_de(sym)
                plate = part_plate(d)
                d = indicateurs(d, pp)
                sc = calcul_scores(d, rsi_bas, rsi_haut)
                m = mouvements(d, sc, h_scan, seuil)
                cut = d.index[int(len(d) * pct_train / 100)]
                r_tr = resume(m[m.index < cut], pp, spread_pips)
                r_te = resume(m[m.index >= cut], pp, spread_pips)
                if r_tr is not None and r_te is not None:
                    lignes.append({
                        "Paire": p,
                        "Bougies plates (%)": round(plate, 1),
                        "Signaux (Test)": r_te[0],
                        "Réussite Test (%)": round(r_te[1], 1),
                        "Gain net Test (pips)": round(r_te[3], 2),
                        "Réussite Appr. (%)": round(r_tr[1], 1),
                        "Gain net Appr. (pips)": round(r_tr[3], 2),
                    })
            barre.progress((i + 1) / len(PAIRES))

        if len(lignes) == 0:
            st.error("Aucun résultat (marché fermé ou données indisponibles).")
        else:
            df = pd.DataFrame(lignes).sort_values(
                "Gain net Test (pips)", ascending=False)
            st.dataframe(df, use_container_width=True)
            bons = df[(df["Gain net Test (pips)"] > 0)
                      & (df["Gain net Appr. (pips)"] > 0)]
            st.write("Paires avec gain net positif en Apprentissage ET en Test : "
                     + str(len(bons)) + " / " + str(len(df)))
            st.caption(
                "Avec 28 paires testées, certaines paraîtront bonnes par pur hasard. "
                "Seule la validation sur de nouvelles données (journal) fait foi."
            )

# ======== ONGLET JOURNAL ========
with tab_journal:
    st.write(
        "Le journal enregistre les signaux au moment où ils apparaissent (bouton "
        "dans l'onglet Analyse), puis vérifie plus tard ce que le prix a fait "
        "réellement. C'est la seule façon honnête de savoir si le signal marche."
    )
    if not os.path.exists(JOURNAL):
        st.info("Journal vide. Dans l'onglet Analyse, utilise le bouton "
                "'Enregistrer ce signal dans le journal' quand un signal apparaît.")
    else:
        j = pd.read_csv(JOURNAL)
        st.write("Signaux enregistrés : " + str(len(j)))
        st.download_button("Télécharger le journal (CSV)", j.to_csv(index=False),
                           "journal.csv")
        if st.button("Vérifier les résultats"):
            res = evaluer_journal(j)
            st.dataframe(res, use_container_width=True)
            fini = res[res["statut"].isin(["Gagné", "Perdu", "Nul"])]
            g = int((fini["statut"] == "Gagné").sum())
            p = int((fini["statut"] == "Perdu").sum())
            c1, c2, c3 = st.columns(3)
            c1.metric("Signaux vérifiés", len(fini))
            if g + p > 0:
                c2.metric("Taux de réussite (hors nuls)",
                          str(round(g / (g + p) * 100, 1)) + " %")
            else:
                c2.metric("Taux de réussite (hors nuls)", "n/a")
            if len(fini) > 0:
                c3.metric("Gain net moyen (pips)",
                          str(round(float(fini["pips_nets"].mean()), 2)))
            else:
                c3.metric("Gain net moyen (pips)", "n/a")
            st.caption(
                "Il faut au moins 100 à 200 signaux vérifiés pour tirer une "
                "conclusion. Avec moins, le résultat reste du hasard. Les bougies "
                "1m ne restent disponibles que quelques jours : vérifie vite."
            )

# ======== ONGLET ANALYSE ========
with tab_analyse:
    paire = st.selectbox("Paire", PAIRES)
    perso = st.text_input("Ou ticker personnalisé (ex: USDMGA=X)")
    intervalle = st.selectbox("Intervalle", list(PERIODES.keys()))
    periode = st.selectbox("Période", PERIODES[intervalle])

    symbole = perso.strip() if perso.strip() else paire + "=X"
    pip = pip_de(symbole)

    data = charger(symbole, periode, intervalle)

    if data.empty:
        st.error("Aucune donnée pour : " + symbole + " (marché fermé ?)")
        st.stop()

    plate = part_plate(data)
    if plate > 50:
        st.warning(
            str(round(plate)) + " % des bougies n'ont aucun mouvement (High = Low) : "
            "les données de cette paire/intervalle sont peu fiables. Essaie EURUSD, "
            "GBPUSD ou USDJPY, ou un intervalle plus long (15m, 1d)."
        )

    data = indicateurs(data, pip)
    scores = calcul_scores(data, rsi_bas, rsi_haut)

    # ---- Alertes ----
    st.subheader("Alertes")
    liste_alertes = alertes(data, rsi_bas, rsi_haut)
    if len(liste_alertes) == 0:
        st.info("Aucune alerte pour le moment.")
    else:
        for a in liste_alertes:
            st.warning(a)

    # ---- Boîte Signal ----
    st.subheader("Signal")
    last = data.iloc[-1]

    if last[["MA20", "MA50", "RSI"]].isna().any():
        st.warning("Pas assez de données pour calculer le signal.")
    else:
        score = int(scores.iloc[-1])
        details = []

        if last["Close"] > last["MA20"]:
            details.append("Prix au-dessus de MA20 (+1)")
        else:
            details.append("Prix sous MA20 (-1)")

        if last["MA20"] > last["MA50"]:
            details.append("MA20 au-dessus de MA50 (+1)")
        else:
            details.append("MA20 sous MA50 (-1)")

        if last["RSI"] < rsi_bas:
            details.append("RSI < " + str(rsi_bas) + ", survendu (+1)")
        elif last["RSI"] > rsi_haut:
            details.append("RSI > " + str(rsi_haut) + ", suracheté (-1)")
        else:
            details.append("RSI neutre (0)")

        if score >= seuil:
            tendance = "Plutôt HAUSSIER"
        elif score <= -seuil:
            tendance = "Plutôt BAISSIER"
        else:
            tendance = "NEUTRE"

        col1, col2 = st.columns(2)
        col1.metric("Score", str(score) + " / 3")
        col2.metric("Tendance", tendance)
        for d_ in details:
            st.write("• " + d_)
        st.caption("Estimation indicative uniquement, pas une garantie.")

        # ---- Enregistrement dans le journal ----
        horizon_j = st.selectbox("Horizon du journal (bougies)", [1, 3, 5, 10],
                                 index=1, key="j_h")
        if st.button("Enregistrer ce signal dans le journal"):
            if abs(score) >= seuil:
                ligne = {
                    "ts_utc": to_utc(data.index[-1]).isoformat(),
                    "symbole": symbole,
                    "intervalle": intervalle,
                    "direction": 1 if score >= seuil else -1,
                    "prix_entree": float(data["Close"].iloc[-1]),
                    "horizon": int(horizon_j),
                    "spread": float(spread_pips),
                    "score": score,
                }
                if ajouter_journal(ligne):
                    st.success("Signal enregistré dans le journal.")
                else:
                    st.info("Ce signal est déjà dans le journal.")
            else:
                st.info("Pas de signal (score neutre) : rien à enregistrer.")

    # ---- Comportement du marché ----
    st.subheader("Comportement du marché")
    range_moy = float(data["Range"].mean())
    range_recent = float(data["Range"].tail(20).mean())
    variation = (float(data["Close"].iloc[-1]) / float(data["Close"].iloc[0]) - 1) * 100

    m1, m2, m3 = st.columns(3)
    m1.metric("Amplitude moyenne / bougie", str(round(range_moy, 1)) + " pips")
    if range_moy > 0:
        ecart = (range_recent / range_moy - 1) * 100
        m2.metric("Amplitude récente (20 bougies)",
                  str(round(range_recent, 1)) + " pips", delta=str(round(ecart)) + " %")
    else:
        m2.metric("Amplitude récente (20 bougies)",
                  str(round(range_recent, 1)) + " pips")
    m3.metric("Variation sur la période", str(round(variation, 2)) + " %")

    if intervalle != "1d":
        par_heure = data.groupby(data.index.hour)["Range"].mean()
        st.write("Amplitude moyenne par heure (plus haut = marché plus actif)")
        st.bar_chart(par_heure)

    # ---- Backtesting ----
    st.subheader("Backtesting du signal")
    horizon = st.selectbox("Vérifier combien de bougies plus tard ?", [1, 3, 5, 10])

    mouv = mouvements(data, scores, horizon, seuil)
    cut_time = data.index[int(len(data) * pct_train / 100)]

    b1, b2 = st.columns(2)
    afficher(b1, "Apprentissage", mouv[mouv.index < cut_time], pip)
    afficher(b2, "Test (données jamais vues)", mouv[mouv.index >= cut_time], pip)

    st.caption(
        "Le gain moyen net inclut le spread. Un signal utile doit avoir un gain net "
        "positif et un résultat proche sur les deux colonnes. Un taux proche de 50 % "
        "ou un gain net négatif signifie qu'il n'y a pas d'avantage."
    )

    # ---- Graphique ----
    n_max = len(data)
    if n_max > 30:
        nb = st.slider("Nombre de bougies affichées", 30, n_max, min(120, n_max))
        data = data.tail(nb)

    fig = make_subplots(rows=2, cols=1, shared_xaxes=True,
                        row_heights=[0.7, 0.3], vertical_spacing=0.05)

    fig.add_trace(go.Candlestick(
        x=data.index, open=data["Open"], high=data["High"],
        low=data["Low"], close=data["Close"], name="Prix"), row=1, col=1)
    fig.add_trace(go.Scatter(x=data.index, y=data["MA20"], name="MA20"), row=1, col=1)
    fig.add_trace(go.Scatter(x=data.index, y=data["MA50"], name="MA50"), row=1, col=1)
    fig.add_trace(go.Scatter(x=data.index, y=data["RSI"], name="RSI"), row=2, col=1)
    fig.add_hline(y=70, line_dash="dash", row=2, col=1)
    fig.add_hline(y=30, line_dash="dash", row=2, col=1)

    fig.update_layout(xaxis_rangeslider_visible=False, height=750)
    st.plotly_chart(fig)