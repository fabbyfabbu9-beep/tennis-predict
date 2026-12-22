import numpy as np
import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, brier_score_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

st.set_page_config(page_title="ATP Advanced ML Predictor", page_icon="🎾", layout="wide")

SURFACE_AVG_SERVE_PT = {"Hard": 0.635, "Clay": 0.605, "Grass": 0.665}


# ==============================================================================
# 1. MARKOV & BARNETT-CLARKE HELPERS
# ==============================================================================
def barnett_clarke_serve_prob(p_serve: float, opp_return: float, surface: str) -> float:
    avg = SURFACE_AVG_SERVE_PT[surface]
    adj = avg + (p_serve - avg) - (opp_return - (1.0 - avg))
    return float(np.clip(adj, 0.45, 0.85))


def prob_hold_game(p: float) -> float:
    q = 1.0 - p
    p_deuce = (p**2) / (p**2 + q**2)
    return p**4 + 4 * (p**4) * q + 10 * (p**4) * (q**2) + 20 * (p**3) * (q**3) * p_deuce


def simulate_match(p1_serve_pt: float, p2_serve_pt: float, best_of: int, n_sims: int = 8000):
    rng = np.random.default_rng(42)
    h1, h2 = prob_hold_game(p1_serve_pt), prob_hold_game(p2_serve_pt)
    sets_to_win = 2 if best_of == 3 else 3
    tb_p1 = p1_serve_pt / (p1_serve_pt + p2_serve_pt)

    p1_wins = 0
    total_games = np.zeros(n_sims)
    margins = np.zeros(n_sims)
    scores = {}

    for i in range(n_sims):
        s1, s2, tg, gm = 0, 0, 0, 0
        p1_serves = rng.random() < 0.5
        while s1 < sets_to_win and s2 < sets_to_win:
            g1, g2 = 0, 0
            while True:
                if g1 == 6 and g2 == 6:
                    if rng.random() < tb_p1:
                        g1 += 1
                    else:
                        g2 += 1
                    p1_serves = not p1_serves
                    break
                if rng.random() < (h1 if p1_serves else 1.0 - h2):
                    g1 += 1
                else:
                    g2 += 1
                p1_serves = not p1_serves
                if (g1 >= 6 or g2 >= 6) and abs(g1 - g2) >= 2:
                    break
            tg += g1 + g2
            gm += g1 - g2
            if g1 > g2:
                s1 += 1
            else:
                s2 += 1
        total_games[i] = tg
        margins[i] = gm
        sc = f"{s1}-{s2}"
        scores[sc] = scores.get(sc, 0) + 1
        if s1 == sets_to_win:
            p1_wins += 1

    return {
        "p1_win_prob": p1_wins / n_sims,
        "set_scores": {k: v / n_sims for k, v in sorted(scores.items())},
        "expected_total_games": float(np.mean(total_games)),
        "total_games": total_games,
        "expected_game_margin": float(np.mean(margins)),
    }


# ==============================================================================
# 2. CHRONOLOGICAL FEATURE BUILDER & MULTI-MODEL ENSEMBLE TRAINER
# ==============================================================================
@st.cache_data(ttl=86400)
def build_and_train_models(years=(2023, 2024, 2025, 2026)):
    frames = []
    for y in years:
        for url in [
            f"https://raw.githubusercontent.com/Tennismylife/TML-Database/master/{y}.csv",
            f"https://raw.githubusercontent.com/Aneeshers/tennis-sackmann-archive/main/atp/atp_matches_{y}.csv",
        ]:
            try:
                df = pd.read_csv(url, low_memory=False)
                if not df.empty and "winner_name" in df.columns:
                    frames.append(df)
                    break
            except Exception:
                continue
    if not frames:
        return None

    data = pd.concat(frames, ignore_index=True)
    data = data[data["surface"].isin(["Hard", "Clay", "Grass"])].copy()
    data["tourney_date"] = pd.to_datetime(
        data["tourney_date"].astype(str), format="%Y%m%d", errors="coerce"
    )
    data = data.dropna(subset=["tourney_date", "winner_name", "loser_name"])
    sort_cols = ["tourney_date", "match_num"] if "match_num" in data.columns else ["tourney_date"]
    data = data.sort_values(sort_cols).reset_index(drop=True)

    # State dictionaries updated strictly AFTER each match (zero leakage)
    elo_ov = {}
    elo_sf = {"Hard": {}, "Clay": {}, "Grass": {}}
    serve_ema = {}   # (player, surf) -> EMA of total serve pt win %
    ret_ema = {}     # (player, surf) -> EMA of total return pt win %
    s1_ema = {}      # (player, surf) -> EMA of 1st serve win %
    s2_ema = {}      # (player, surf) -> EMA of 2nd serve win %
    bp_save_ema = {} # (player, surf) -> EMA of break point save %
    recent_w = {}    # player -> list of last 7 match results (1/0)
    last_date = {}   # player -> last match date
    h2h = {}         # (p1, p2) -> p1 wins over p2
    matches_played = {}

    def get_blended_elo(p, surf):
        return 0.6 * elo_sf[surf].get(p, 1500.0) + 0.4 * elo_ov.get(p, 1500.0)

    def get_ema(d, key, default):
        return d.get(key, default)

    def update_ema(d, key, val, alpha=0.12):
        if val is None or np.isnan(val):
            return
        d[key] = alpha * val + (1.0 - alpha) * d.get(key, val)

    rows = []
    rng = np.random.default_rng(2026)

    for r in data.itertuples(index=False):
        surf = r.surface
        w, l = r.winner_name, r.loser_name
        dt = r.tourney_date
        avg_s = SURFACE_AVG_SERVE_PT[surf]

        # Randomly assign Player 1 / Player 2 to eliminate winner/loser bias
        flip = rng.random() < 0.5
        p1, p2 = (l, w) if flip else (w, l)
        y = 0 if flip else 1

        # Pre-match feature differentials (Player 1 - Player 2)
        p1_elo, p2_elo = get_blended_elo(p1, surf), get_blended_elo(p2, surf)
        p1_s, p2_s = get_ema(serve_ema, (p1, surf), avg_s), get_ema(serve_ema, (p2, surf), avg_s)
        p1_r, p2_r = get_ema(ret_ema, (p1, surf), 1 - avg_s), get_ema(ret_ema, (p2, surf), 1 - avg_s)
        p1_s1, p2_s1 = get_ema(s1_ema, (p1, surf), 0.72), get_ema(s1_ema, (p2, surf), 0.72)
        p1_s2, p2_s2 = get_ema(s2_ema, (p1, surf), 0.52), get_ema(s2_ema, (p2, surf), 0.52)
        p1_bps, p2_bps = get_ema(bp_save_ema, (p1, surf), 0.62), get_ema(bp_save_ema, (p2, surf), 0.62)

        f1 = np.mean(recent_w.get(p1, [0.5]))
        f2 = np.mean(recent_w.get(p2, [0.5]))
        rest1 = min((dt - last_date[p1]).days, 21) if p1 in last_date else 7
        rest2 = min((dt - last_date[p2]).days, 21) if p2 in last_date else 7
        h2h_diff = h2h.get((p1, p2), 0) - h2h.get((p2, p1), 0)

        rows.append({
            "elo_diff": p1_elo - p2_elo,
            "serve_diff": p1_s - p2_s,
            "return_diff": p1_r - p2_r,
            "s1_win_diff": p1_s1 - p2_s1,
            "s2_win_diff": p1_s2 - p2_s2,
            "bp_save_diff": p1_bps - p2_bps,
            "form_7_diff": f1 - f2,
            "rest_diff": rest1 - rest2,
            "h2h_diff": h2h_diff,
            "best_of": getattr(r, "best_of", 3) if pd.notna(getattr(r, "best_of", 3)) else 3,
            "y": y,
        })

        # --- POST-MATCH UPDATES ---
        w_ov, l_ov = elo_ov.get(w, 1500.0), elo_ov.get(l, 1500.0)
        e_ov = 1.0 / (1.0 + 10.0 ** ((l_ov - w_ov) / 400.0))
        elo_ov[w], elo_ov[l] = w_ov + 32 * (1 - e_ov), l_ov - 32 * (1 - e_ov)

        w_sf, l_sf = elo_sf[surf].get(w, 1500.0), elo_sf[surf].get(l, 1500.0)
        e_sf = 1.0 / (1.0 + 10.0 ** ((l_sf - w_sf) / 400.0))
        elo_sf[surf][w], elo_sf[surf][l] = w_sf + 32 * (1 - e_sf), l_sf - 32 * (1 - e_sf)

        w_svpt = getattr(r, "w_svpt", np.nan)
        l_svpt = getattr(r, "l_svpt", np.nan)
        w_1w, w_2w = getattr(r, "w_1stWon", np.nan), getattr(r, "w_2ndWon", np.nan)
        l_1w, l_2w = getattr(r, "l_1stWon", np.nan), getattr(r, "l_2ndWon", np.nan)
        w_1in, l_1in = getattr(r, "w_1stIn", np.nan), getattr(r, "l_1stIn", np.nan)

        if pd.notna(w_svpt) and w_svpt > 0 and pd.notna(w_1w) and pd.notna(w_2w):
            w_sp = (w_1w + w_2w) / w_svpt
            update_ema(serve_ema, (w, surf), w_sp)
            update_ema(ret_ema, (l, surf), 1.0 - w_sp)
        if pd.notna(l_svpt) and l_svpt > 0 and pd.notna(l_1w) and pd.notna(l_2w):
            l_sp = (l_1w + l_2w) / l_svpt
            update_ema(serve_ema, (l, surf), l_sp)
            update_ema(ret_ema, (w, surf), 1.0 - l_sp)

        if pd.notna(w_1in) and w_1in > 0 and pd.notna(w_1w):
            update_ema(s1_ema, (w, surf), w_1w / w_1in)
        if pd.notna(l_1in) and l_1in > 0 and pd.notna(l_1w):
            update_ema(s1_ema, (l, surf), l_1w / l_1in)

        if pd.notna(w_svpt) and pd.notna(w_1in) and (w_svpt - w_1in) > 0 and pd.notna(w_2w):
            update_ema(s2_ema, (w, surf), w_2w / (w_svpt - w_1in))
        if pd.notna(l_svpt) and pd.notna(l_1in) and (l_svpt - l_1in) > 0 and pd.notna(l_2w):
            update_ema(s2_ema, (l, surf), l_2w / (l_svpt - l_1in))

        w_bpf, w_bps = getattr(r, "w_bpFaced", np.nan), getattr(r, "w_bpSaved", np.nan)
        l_bpf, l_bps = getattr(r, "l_bpFaced", np.nan), getattr(r, "l_bpSaved", np.nan)
        if pd.notna(w_bpf) and w_bpf > 0 and pd.notna(w_bps):
            update_ema(bp_save_ema, (w, surf), w_bps / w_bpf)
        if pd.notna(l_bpf) and l_bpf > 0 and pd.notna(l_bps):
            update_ema(bp_save_ema, (l, surf), l_bps / l_bpf)

        recent_w[w] = (recent_w.get(w, []) + [1])[-7:]
        recent_w[l] = (recent_w.get(l, []) + [0])[-7:]
        last_date[w], last_date[l] = dt, dt
        h2h[(w, l)] = h2h.get((w, l), 0) + 1
        matches_played[w] = matches_played.get(w, 0) + 1
        matches_played[l] = matches_played.get(l, 0) + 1

    feat_df = pd.DataFrame(rows)
    feature_cols = [
        "elo_diff", "serve_diff", "return_diff", "s1_win_diff",
        "s2_win_diff", "bp_save_diff", "form_7_diff", "rest_diff",
        "h2h_diff", "best_of",
    ]
    X, y_all = feat_df[feature_cols], feat_df["y"]

    # Strict chronological 80/20 split (skipping first 300 cold-start matches)
    start_idx = min(300, len(X) // 10)
    split = start_idx + int((len(X) - start_idx) * 0.8)
    X_train, y_train = X.iloc[start_idx:split], y_all.iloc[start_idx:split]
    X_test, y_test = X.iloc[split:], y_all.iloc[split:]

    # Train 3 distinct model families
    svm = make_pipeline(StandardScaler(), SVC(C=0.8, kernel="rbf", probability=True, random_state=42))
    rf = RandomForestClassifier(n_estimators=200, max_depth=6, random_state=42)
    xgb = XGBClassifier(n_estimators=120, max_depth=3, learning_rate=0.04, random_state=42, eval_metric="logloss")

    svm.fit(X_train, y_train)
    rf.fit(X_train, y_train)
    xgb.fit(X_train, y_train)

    p_svm = svm.predict_proba(X_test)[:, 1]
    p_rf = rf.predict_proba(X_test)[:, 1]
    p_xgb = xgb.predict_proba(X_test)[:, 1]
    p_ens = 0.45 * p_svm + 0.30 * p_xgb + 0.25 * p_rf

    metrics = {
        "SVM Accuracy": accuracy_score(y_test, p_svm >= 0.5),
        "XGBoost Accuracy": accuracy_score(y_test, p_xgb >= 0.5),
        "Random Forest Accuracy": accuracy_score(y_test, p_rf >= 0.5),
        "Ensemble Accuracy": accuracy_score(y_test, p_ens >= 0.5),
        "Ensemble Brier": brier_score_loss(y_test, p_ens),
    }

    state = {
        "elo_ov": elo_ov, "elo_sf": elo_sf, "serve_ema": serve_ema, "ret_ema": ret_ema,
        "s1_ema": s1_ema, "s2_ema": s2_ema, "bp_save_ema": bp_save_ema,
        "recent_w": recent_w, "last_date": last_date, "h2h": h2h,
        "matches_played": matches_played, "last_date_max": data["tourney_date"].max(),
        "total_matches": len(data), "feature_cols": feature_cols,
    }
    return {"svm": svm, "rf": rf, "xgb": xgb, "metrics": metrics, "state": state}


# ==============================================================================
# 3. STREAMLIT UI
# ==============================================================================
st.title("🎾 ATP Advanced ML Match Predictor")
st.caption("Chronological SVM + XGBoost + Random Forest Ensemble + Barnett–Clarke Markov Simulator")

with st.spinner("Loading ATP 2023–2026 data & training SVM + XGBoost + Random Forest chronologically..."):
    bundle = build_and_train_models()

if bundle is None:
    st.error("Could not load ATP match CSVs from GitHub. Please check your connection.")
    st.stop()

st_data = bundle["state"]
metrics = bundle["metrics"]
all_players = sorted(st_data["elo_ov"].keys(), key=lambda p: st_data["elo_ov"][p], reverse=True)

tab_pred, tab_val = st.tabs(["🔮 Match Predictor", "📊 Live Model Backtest"])

with tab_pred:
    with st.sidebar:
        st.header("Match Setup")
        st.caption(f"Data through **{st_data['last_date_max'].strftime('%b %d, %Y')}** ({len(all_players):,} players)")
        surface = st.selectbox("Court Surface", ["Hard", "Clay", "Grass"])
        best_of = st.radio("Match Format", [3, 5], format_func=lambda x: f"Best of {x}")
        n_sims = st.select_slider("Markov Simulations", options=[2000, 5000, 8000, 15000], value=8000)
        p1 = st.selectbox("Player 1 (Searchable)", all_players, index=0)
        p2 = st.selectbox("Player 2 (Searchable)", all_players, index=min(1, len(all_players) - 1))

    if st.button("Run Advanced Ensemble Prediction", type="primary"):
        avg_s = SURFACE_AVG_SERVE_PT[surface]
        r1 = 0.6 * st_data["elo_sf"][surface].get(p1, 1500.0) + 0.4 * st_data["elo_ov"].get(p1, 1500.0)
        r2 = 0.6 * st_data["elo_sf"][surface].get(p2, 1500.0) + 0.4 * st_data["elo_ov"].get(p2, 1500.0)
        s1 = st_data["serve_ema"].get((p1, surface), avg_s)
        s2 = st_data["serve_ema"].get((p2, surface), avg_s)
        ret1 = st_data["ret_ema"].get((p1, surface), 1 - avg_s)
        ret2 = st_data["ret_ema"].get((p2, surface), 1 - avg_s)
        s1_1 = st_data["s1_ema"].get((p1, surface), 0.72)
        s1_2 = st_data["s1_ema"].get((p2, surface), 0.72)
        s2_1 = st_data["s2_ema"].get((p1, surface), 0.52)
        s2_2 = st_data["s2_ema"].get((p2, surface), 0.52)
        bps1 = st_data["bp_save_ema"].get((p1, surface), 0.62)
        bps2 = st_data["bp_save_ema"].get((p2, surface), 0.62)
        f1 = np.mean(st_data["recent_w"].get(p1, [0.5]))
        f2 = np.mean(st_data["recent_w"].get(p2, [0.5]))
        h2h_diff = st_data["h2h"].get((p1, p2), 0) - st_data["h2h"].get((p2, p1), 0)

        X_match = pd.DataFrame([{
            "elo_diff": r1 - r2,
            "serve_diff": s1 - s2,
            "return_diff": ret1 - ret2,
            "s1_win_diff": s1_1 - s1_2,
            "s2_win_diff": s2_1 - s2_2,
            "bp_save_diff": bps1 - bps2,
            "form_7_diff": f1 - f2,
            "rest_diff": 0,
            "h2h_diff": h2h_diff,
            "best_of": best_of,
        }])

        prob_svm = bundle["svm"].predict_proba(X_match)[0, 1]
        prob_xgb = bundle["xgb"].predict_proba(X_match)[0, 1]
        prob_rf = bundle["rf"].predict_proba(X_match)[0, 1]
        ml_prob = 0.45 * prob_svm + 0.30 * prob_xgb + 0.25 * prob_rf

        adj_s1 = barnett_clarke_serve_prob(s1, ret2, surface)
        adj_s2 = barnett_clarke_serve_prob(s2, ret1, surface)
        sim = simulate_match(adj_s1, adj_s2, best_of=best_of, n_sims=n_sims)

        # Final Grand Ensemble: 65% ML Stack + 35% Barnett-Clarke Markov
        final_p1 = 0.65 * ml_prob + 0.35 * sim["p1_win_prob"]
        winner = p1 if final_p1 >= 0.5 else p2
        conf = max(final_p1, 1.0 - final_p1)
        best_score = max(sim["set_scores"], key=sim["set_scores"].get)

        st.subheader(f"Predicted Winner: {winner} ({conf:.1%} confidence)")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric(f"{p1} Win Prob", f"{final_p1:.1%}")
        c2.metric(f"{p2} Win Prob", f"{1 - final_p1:.1%}")
        c3.metric("Most Likely Score", best_score, f"{sim['set_scores'][best_score]:.1%}")
        c4.metric("Projected Total Games", f"{sim['expected_total_games']:.1f}")

        st.divider()
        st.subheader("Model-by-Model Agreement (for Player 1)")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("SVM (RBF)", f"{prob_svm:.1%}")
        m2.metric("XGBoost", f"{prob_xgb:.1%}")
        m3.metric("Random Forest", f"{prob_rf:.1%}")
        m4.metric("Markov Sim", f"{sim['p1_win_prob']:.1%}")

        st.divider()
        col_chart, col_scores = st.columns([2, 1])
        with col_chart:
            st.bar_chart(
                pd.Series(sim["total_games"]).value_counts().sort_index(),
                x_label="Total Games",
                y_label="Simulations",
            )
        with col_scores:
            score_df = pd.DataFrame(
                [{"Set Score (P1-P2)": k, "Prob": f"{v:.1%}"} for k, v in sim["set_scores"].items()]
            )
            st.dataframe(score_df, hide_index=True, use_container_width=True)

with tab_val:
    st.subheader("Strict Chronological Out-of-Sample Accuracy")
    st.caption("Tested exclusively on the newest 20% of ATP matches that none of the models ever saw during training.")
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("SVM", f"{metrics['SVM Accuracy']:.2%}")
    k2.metric("XGBoost", f"{metrics['XGBoost Accuracy']:.2%}")
    k3.metric("Random Forest", f"{metrics['Random Forest Accuracy']:.2%}")
    k4.metric("Stacked Ensemble", f"{metrics['Ensemble Accuracy']:.2%}")
    k5.metric("Brier Score", f"{metrics['Ensemble Brier']:.4f}")
