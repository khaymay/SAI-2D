import json
import os
from datetime import datetime, timezone, timedelta
import numpy as np
import pandas as pd
import holidays
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import lightgbm as lgb
from catboost import CatBoostClassifier

DRAWS_PATH = "data/draws.csv"
PRED_PATH = "data/predictions.json"
MODEL_NAMES = ["TabPFN_3.5", "LightGBM", "CatBoost", "L2_Logistic", "Bayesian_Markov"]
YANGON_TZ = timezone(timedelta(hours=6, minutes=30))
ROLLING_WINDOW = 600
DATE_FMT = "%m/%d/%Y"
BLEND_TEMPERATURE = 1.65  # Smooths extreme single-model spikes before consensus blending

# Precomputed (10, 10) lookup matrix of Brake = (t + u) % 10
BRAKE_IDX = (np.arange(10)[:, None] + np.arange(10)[None, :]) % 10
UNIFORM_BRIER_REF = 0.9802


def parse_dates_series(series: pd.Series) -> pd.Series:
    return pd.to_datetime(series.astype(str).str.strip(), format=DATE_FMT)


def get_thai_holiday_map(years: list[int]) -> dict[str, str]:
    """Returns {'M/D/YYYY': 'Holiday Name'} for Thailand / SET market holidays."""
    th_holidays = holidays.Thailand(years=years)
    out = {}
    for dt_obj, name in th_holidays.items():
        key = f"{dt_obj.month}/{dt_obj.day}/{dt_obj.year}"
        out[key] = str(name)
        # One-off special official holiday
    out["12/16/2026"] = "Royal Cremation Ceremony of Queen Sirikit"
    return out


def format_short_date(date_str: str) -> str:
    dt = datetime.strptime(str(date_str).strip(), DATE_FMT)
    return f"{dt.day} {dt.strftime('%b')}"


def format_day_name(date_str: str) -> str:
    return datetime.strptime(str(date_str).strip(), DATE_FMT).strftime("%A")


def format_day_short(date_str: str) -> str:
    return datetime.strptime(str(date_str).strip(), DATE_FMT).strftime("%a")


def default_model_stat() -> dict:
    return {
        "evaluated": 0,
        "total_points": 0.0,
        "anchor_hits": 0,
        "both_anchor_hits": 0,
        "exact_hits": 0,
        "reverse_hits": 0,
        "pos_pair_hits": 0,
        "any_pair_hits": 0,
        "prob_evaluated": 0,
        "log_loss_sum": 0.0,
        "brier_score_sum": 0.0,
        "avg_log_loss": None,
        "avg_brier_score": None,
        "brier_skill_vs_uniform": None,
    }


def load_existing_predictions() -> dict:
    if os.path.exists(PRED_PATH):
        with open(PRED_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    return {
        "app_name": "SAI 2D",
        "updated_at": None,
        "updated_at_iso": None,
        "active_models": list(MODEL_NAMES),
        "model_status": {m: "unknown" for m in MODEL_NAMES},
        "thai_holidays": {},
        "model_weights": {m: 0.20 for m in MODEL_NAMES},
        "model_stats": {m: default_model_stat() for m in MODEL_NAMES},
        "drought_radar": {},
        "upcoming": [],
        "history": [],
    }


def ensure_future_slots(df: pd.DataFrame, th_map: dict[str, str], min_open_slots: int = 10) -> pd.DataFrame:
    """
    Removes any unplayed open rows that fall on Thai SET public holidays,
    then keeps at least `min_open_slots` valid trading slots in draws.csv for the logger UI.
    """
    is_open = df["Winning_Number"].isna()
    is_hol = df["Date"].astype(str).str.strip().isin(th_map.keys())
    cleaned = df[~(is_open & is_hol)].copy().reset_index(drop=True)

    open_count = int(cleaned["Winning_Number"].isna().sum())
    if open_count >= min_open_slots and len(cleaned) == len(df):
        return cleaned

    rows = cleaned.to_dict("records")
    last = rows[-1]
    cur_sid = int(last["Session_ID"])
    cur_date = datetime.strptime(str(last["Date"]).strip(), DATE_FMT)
    cur_pm = int(last["Is_PM"])

    while sum(1 for r in rows if pd.isna(r["Winning_Number"])) < min_open_slots:
        cur_sid += 1
        if cur_pm == 0:
            cur_pm = 1
        else:
            cur_pm = 0
            cur_date += timedelta(days=1)
            while True:
                date_key = f"{cur_date.month}/{cur_date.day}/{cur_date.year}"
                if cur_date.weekday() < 5 and date_key not in th_map:
                    break
                cur_date += timedelta(days=1)

        date_str = f"{cur_date.month}/{cur_date.day}/{cur_date.year}"
        rows.append({
            "Session_ID": cur_sid,
            "Year": int(cur_date.year),
            "Day_of_Year": int(cur_date.timetuple().tm_yday),
            "Date": date_str,
            "Is_PM": cur_pm,
            "Winning_Number": np.nan,
        })

    out = pd.DataFrame(rows)
    out["Session_ID"] = np.arange(1, len(out) + 1)
    out.to_csv(DRAWS_PATH, index=False)
    return out


def build_features(data: pd.DataFrame):
    """
    Computes strictly causal historical features up to the next immediate draw.
    TabPFN-3.5 uses a 28-feature hybrid matrix (18 temporal/lag features + 10 DoW x Session
    any-position base rates).
    """
    d = data.copy()
    date_dt = parse_dates_series(d["Date"])
    d["DayOfWeek"] = date_dt.dt.dayofweek
    nums = d["Winning_Number"].values
    dows = d["DayOfWeek"].values
    pms = d["Is_PM"].values
    n = len(d)

    d["sin_doy"] = np.sin(2 * np.pi * d["Day_of_Year"] / 365.25)
    d["cos_doy"] = np.cos(2 * np.pi * d["Day_of_Year"] / 365.25)

    for lag in [1, 2, 3, 4, 5, 10]:
        s = pd.Series(nums).shift(lag)
        d[f"lag_{lag}_num"] = s
        d[f"lag_{lag}_tens"] = np.floor(s / 10.0)
        d[f"lag_{lag}_units"] = s % 10
        d[f"lag_{lag}_brake"] = (d[f"lag_{lag}_tens"] + d[f"lag_{lag}_units"]) % 10

    d["lag1_t_x_pm"] = d["lag_1_tens"] * d["Is_PM"]
    d["lag1_u_x_pm"] = d["lag_1_units"] * d["Is_PM"]
    d["lag1_is_double"] = (d["lag_1_tens"] == d["lag_1_units"]).astype(float)

    tens_roll15, units_roll15 = np.zeros((n, 10)), np.zeros((n, 10))
    tens_roll50, units_roll50 = np.zeros((n, 10)), np.zeros((n, 10))
    recent_carry = np.zeros((n, 10))
    hist_t, hist_u = [], []

    dow_t_rate = np.zeros((n, 10))
    dow_u_rate = np.zeros((n, 10))
    dow_any_rate = np.zeros((n, 10))
    cnt_t = np.zeros((7, 2, 10))
    cnt_u = np.zeros((7, 2, 10))
    cnt_any = np.zeros((7, 2, 10))
    cnt_slot = np.zeros((7, 2))
    ALPHA_POS = 2.0
    ALPHA_ANY = 3.8
    PRIOR_N = 20.0

    for i in range(n):
        if hist_t:
            rt15, ru15 = hist_t[-15:], hist_u[-15:]
            rt50, ru50 = hist_t[-50:], hist_u[-50:]
            last_digits = set(hist_t[-2:] + hist_u[-2:])
            for k in range(10):
                tens_roll15[i, k] = rt15.count(k) / len(rt15)
                units_roll15[i, k] = ru15.count(k) / len(ru15)
                tens_roll50[i, k] = rt50.count(k) / len(rt50)
                units_roll50[i, k] = ru50.count(k) / len(ru50)
                recent_carry[i, k] = 1.0 if k in last_digits else 0.0

        w = int(dows[i])
        pm = int(pms[i])
        denom = cnt_slot[w, pm] + PRIOR_N
        dow_t_rate[i] = (cnt_t[w, pm] + ALPHA_POS) / denom
        dow_u_rate[i] = (cnt_u[w, pm] + ALPHA_POS) / denom
        dow_any_rate[i] = (cnt_any[w, pm] + ALPHA_ANY) / denom

        if not np.isnan(nums[i]):
            val = int(nums[i])
            t_val, u_val = val // 10, val % 10
            hist_t.append(t_val)
            hist_u.append(u_val)

            cnt_t[w, pm, t_val] += 1.0
            cnt_u[w, pm, u_val] += 1.0
            cnt_any[w, pm, t_val] += 1.0
            if u_val != t_val:
                cnt_any[w, pm, u_val] += 1.0
            cnt_slot[w, pm] += 1.0

    for k in range(10):
        d[f"tens_roll15_{k}"] = tens_roll15[:, k]
        d[f"units_roll15_{k}"] = units_roll15[:, k]
        d[f"tens_roll50_{k}"] = tens_roll50[:, k]
        d[f"units_roll50_{k}"] = units_roll50[:, k]
        d[f"recent_carry_{k}"] = recent_carry[:, k]
        d[f"dow_pm_tens_rate_{k}"] = dow_t_rate[:, k]
        d[f"dow_pm_units_rate_{k}"] = dow_u_rate[:, k]
        d[f"dow_pm_any_rate_{k}"] = dow_any_rate[:, k]

    ignore_cols = {"Session_ID", "Date", "Winning_Number"}
    tree_cols = [c for c in d.columns if c not in ignore_cols]

    tabpfn_hybrid_cols = [
        "Is_PM", "DayOfWeek", "sin_doy", "cos_doy",
        "lag_1_tens", "lag_1_units", "lag_1_brake",
        "lag_2_tens", "lag_2_units", "lag_2_brake",
        "lag_3_tens", "lag_3_units", "lag_3_brake",
        "lag_4_num", "lag_5_num",
        "lag1_t_x_pm", "lag1_u_x_pm", "lag1_is_double",
    ] + [f"dow_pm_any_rate_{k}" for k in range(10)]

    return d, tree_cols, tabpfn_hybrid_cols


def compute_drought_radar(hist: pd.DataFrame) -> dict:
    last_sid = int(hist["Session_ID"].max())
    tens_s = hist["Winning_Number"].astype(int) // 10
    units_s = hist["Winning_Number"].astype(int) % 10
    brake_s = (tens_s + units_s) % 10

    return {
        "tens_gaps": {
            str(d): int(last_sid - hist.loc[tens_s == d, "Session_ID"].max())
            for d in range(10)
        },
        "units_gaps": {
            str(d): int(last_sid - hist.loc[units_s == d, "Session_ID"].max())
            for d in range(10)
        },
        "brake_gaps": {
            str(d): int(last_sid - hist.loc[brake_s == d, "Session_ID"].max())
            for d in range(10)
        },
        "any_pos_gaps": {
            str(d): int(last_sid - hist.loc[(tens_s == d) | (units_s == d), "Session_ID"].max())
            for d in range(10)
        },
    }


def combine_t_u_brake(pt: np.ndarray, pu: np.ndarray, pb: np.ndarray) -> np.ndarray:
    grid = (np.outer(pt, pu) * (pb[BRAKE_IDX] * 10.0)).flatten()
    grid = np.maximum(grid, 1e-8)
    return grid / grid.sum()


def temperature_smooth_grid(grid: np.ndarray, temperature: float = BLEND_TEMPERATURE) -> np.ndarray:
    """Applies temperature scaling (p ** (1/T)) so sharp tree spikes blend evenly with calibrated models."""
    p = np.maximum(np.asarray(grid, dtype=float), 1e-8)
    scaled = np.power(p, 1.0 / temperature)
    return scaled / scaled.sum()


def predict_bayesian_pure_transition(hist: pd.DataFrame, target_row: pd.Series) -> np.ndarray:
    """Model 5: Pure Day-of-Week x Session + Intraday/Overnight Markov Transition on observed history."""
    nums = hist["Winning_Number"].astype(int).values
    tens = nums // 10
    units = nums % 10

    dow_hist = parse_dates_series(hist["Date"]).dt.dayofweek.values
    is_pm_hist = hist["Is_PM"].values
    t_dow = datetime.strptime(str(target_row["Date"]).strip(), DATE_FMT).weekday()
    t_pm = int(target_row["Is_PM"])

    mask = (dow_hist == t_dow) & (is_pm_hist == t_pm)
    sub_nums = nums[mask]
    p_exact_dow = (np.bincount(sub_nums, minlength=100) + 0.60) / (len(sub_nums) + 60.0)

    last_num = int(nums[-1])
    last_t, last_u = last_num // 10, last_num % 10
    t_mat = np.ones((10, 10)) * 2.0
    u_mat = np.ones((10, 10)) * 2.0
    trans_mask = is_pm_hist[1:] == t_pm
    np.add.at(t_mat, (tens[:-1][trans_mask], tens[1:][trans_mask]), 1.0)
    np.add.at(u_mat, (units[:-1][trans_mask], units[1:][trans_mask]), 1.0)
    t_mat /= t_mat.sum(axis=1, keepdims=True)
    u_mat /= u_mat.sum(axis=1, keepdims=True)
    p_markov = np.outer(t_mat[last_t], u_mat[last_u]).flatten()

    p_intraday = np.ones(100)
    if t_pm == 1:
        am_digits = {last_t, last_u}
        for num in range(100):
            if (num // 10) in am_digits or (num % 10) in am_digits:
                p_intraday[num] = 1.25
    p_intraday /= p_intraday.sum()

    grid = 0.45 * p_exact_dow + 0.40 * p_markov + 0.15 * p_intraday
    grid = np.maximum(grid, 1e-6)
    return grid / grid.sum()


def fit_ml_models(
    X_train_full: pd.DataFrame,
    X_train_hybrid: pd.DataFrame,
    y_num: np.ndarray,
):
    """
    Fits 3 heads (Tens, Units, Modulo-10 Brake).
    LightGBM and CatBoost handle NaNs natively; L2_Logistic uses causal training-window imputation.
    """
    y_t = y_num // 10
    y_u = y_num % 10
    y_b = (y_t + y_u) % 10
    models = {}
    status = {m: "inactive" for m in MODEL_NAMES}
    status["Bayesian_Markov"] = "active"

    lgb_heads = []
    for target in (y_t, y_u, y_b):
        clf = lgb.LGBMClassifier(
            objective="multiclass", num_class=10, n_estimators=100,
            learning_rate=0.04, num_leaves=15, subsample_for_bin=500,
            min_child_samples=20, n_jobs=-1, random_state=42, verbose=-1
        )
        clf.fit(X_train_full, target)
        lgb_heads.append(clf)
    models["LightGBM"] = tuple(lgb_heads)
    status["LightGBM"] = "active"

    cb_heads = []
    for target in (y_t, y_u, y_b):
        clf = CatBoostClassifier(
            iterations=150, learning_rate=0.05, depth=4,
            loss_function="MultiClass", thread_count=-1, random_seed=42, verbose=0
        )
        clf.fit(X_train_full, target)
        cb_heads.append(clf)
    models["CatBoost"] = tuple(cb_heads)
    status["CatBoost"] = "active"

    lr_heads = []
    for target in (y_t, y_u, y_b):
        clf = make_pipeline(
            SimpleImputer(strategy="mean"),
            StandardScaler(),
            LogisticRegression(C=0.05, max_iter=600),
        )
        clf.fit(X_train_full, target)
        lr_heads.append(clf)
    models["L2_Logistic"] = tuple(lr_heads)
    status["L2_Logistic"] = "active"

    token = os.environ.get("TABPFN_TOKEN", "").strip()
    if not token:
        status["TabPFN_3.5"] = "no_token"
    else:
        try:
            from tabpfn_client import TabPFNClassifier, set_access_token
            from tabpfn_client.api_models import ModelVersion
            set_access_token(token)
            tp_heads = []
            for target in (y_t, y_u, y_b):
                clf = TabPFNClassifier.create_default_for_version(ModelVersion.V3_5)
                clf.fit(X_train_hybrid, target)
                tp_heads.append(clf)
            models["TabPFN_3.5"] = tuple(tp_heads)
            status["TabPFN_3.5"] = "active"
        except Exception as exc:
            print(f"[WARN] TabPFN-3.5 skipped during fit: {exc}")
            status["TabPFN_3.5"] = "quota_skipped"

    return models, status


def grid_to_anchor_probs(p_100: np.ndarray) -> np.ndarray:
    mat = p_100.reshape(10, 10)
    p_t = mat.sum(axis=1)
    p_u = mat.sum(axis=0)
    return p_t + p_u - (p_t * p_u)


def score_probability_grid(grid_100: list[float], actual: int) -> tuple[float, float]:
    probs = np.clip(np.asarray(grid_100, dtype=float), 1e-6, 1.0)
    probs = probs / probs.sum()
    ll = float(-np.log(probs[actual]))
    y_one_hot = np.zeros(100, dtype=float)
    y_one_hot[actual] = 1.0
    brier = float(np.sum((probs - y_one_hot) ** 2))
    return ll, brier


def evaluate_model_draw(m_info: dict, actual: int) -> dict:
    act_t, act_u = actual // 10, actual % 10
    act_str = f"{actual:02d}"
    rev_str = f"{act_u}{act_t}"
    act_digits = {act_t, act_u}

    a1 = int(m_info["anchor_digit"])
    a2 = int(m_info.get("backup_digit", -1))
    hit_a1 = a1 in act_digits
    hit_a2 = a2 in act_digits

    if hit_a1 and hit_a2 and a1 != a2:
        anchor_pts = 1.5
    elif hit_a1 or hit_a2:
        anchor_pts = 1.0
    else:
        anchor_pts = 0.0

    pair_pts = 0.0
    exact_cnt = 0
    rev_cnt = 0
    pos_cnt = 0
    any_cnt = 0

    for pair_str in m_info.get("top_pairs", [])[:3]:
        p_val = int(pair_str)
        pt, pu = p_val // 10, p_val % 10
        if pair_str == act_str:
            pair_pts += 3.0
            exact_cnt += 1
        elif pair_str == rev_str and act_str != rev_str:
            pair_pts += 2.0
            rev_cnt += 1
        elif pt == act_t or pu == act_u:
            pair_pts += 0.2
            pos_cnt += 1
        elif pt in act_digits or pu in act_digits:
            pair_pts += 0.1
            any_cnt += 1

    earned = round(anchor_pts + pair_pts, 2)
    return {
        "earned": earned,
        "anchor_pts": round(anchor_pts, 2),
        "pair_pts": round(pair_pts, 2),
        "hit_any_anchor": bool(hit_a1 or hit_a2),
        "hit_both_anchors": bool(hit_a1 and hit_a2 and a1 != a2),
        "exact_cnt": exact_cnt,
        "rev_cnt": rev_cnt,
        "pos_cnt": pos_cnt,
        "any_cnt": any_cnt,
    }


def apply_weight_guardrails(raw_weights: dict[str, float], floor: float = 0.14, cap: float = 0.28) -> dict[str, float]:
    w = {m: float(v) for m, v in raw_weights.items()}
    s = sum(w.values())
    w = {m: v / s for m, v in w.items()}

    for _ in range(10):
        excess = 0.0
        deficit = 0.0
        free_keys = []
        for m, val in w.items():
            if val > cap:
                excess += val - cap
                w[m] = cap
            elif val < floor:
                deficit += floor - val
                w[m] = floor
            else:
                free_keys.append(m)

        net = excess - deficit
        if abs(net) < 1e-9 or not free_keys:
            break
        free_sum = sum(w[m] for m in free_keys)
        if free_sum <= 0:
            break
        for m in free_keys:
            w[m] += net * (w[m] / free_sum)

    final_s = sum(w.values())
    return {m: round(w[m] / final_s, 4) for m in raw_weights}


def grade_consensus_item(item: dict, row: pd.Series) -> dict:
    actual = int(row["Winning_Number"])
    act_str = f"{actual:02d}"
    rev_str = f"{actual % 10}{actual // 10}"
    act_digits = {actual // 10, actual % 10}

    top_pairs = [p["pair"] for p in item.get("top_pairs", [])]
    anchor1 = int(item["primary_anchor"]["digit"])
    anchor2 = int(item["secondary_anchor"]["digit"])

    if act_str in top_pairs[:6]:
        outcome = "EXACT"
    elif rev_str in top_pairs[:6] and act_str != rev_str:
        outcome = "REVERSE"
    elif anchor1 in act_digits or anchor2 in act_digits:
        outcome = "ANCHOR_HIT"
    else:
        outcome = "MISS"

    item["short_date"] = format_short_date(str(row["Date"]))
    item["day_full"] = format_day_name(str(row["Date"]))
    item["day"] = format_day_short(str(row["Date"]))
    item["actual"] = act_str
    item["outcome"] = outcome
    item["hit_primary_anchor"] = bool(anchor1 in act_digits)
    item["hit_secondary_anchor"] = bool(anchor2 in act_digits)

    actual_lookup = {}
    c_grid = item.get("consensus_grid_100")
    if isinstance(c_grid, list) and len(c_grid) == 100:
        c_prob = float(c_grid[actual])
        c_rank = int(sum(1 for p in c_grid if p > c_prob) + 1)
        actual_lookup["Consensus"] = {"prob": round(c_prob, 4), "rank": c_rank}

    for m_name, m_info in item.get("models", {}).items():
        m_grid = m_info.get("grid_100")
        if isinstance(m_grid, list) and len(m_grid) == 100:
            m_prob = float(m_grid[actual])
            m_rank = int(sum(1 for p in m_grid if p > m_prob) + 1)
            actual_lookup[m_name] = {"prob": round(m_prob, 4), "rank": m_rank}

    if actual_lookup:
        item["actual_prob_lookup"] = actual_lookup

    return item


def score_completed_sessions(df: pd.DataFrame, state: dict) -> dict:
    completed_rows = df[df["Winning_Number"].notna()].copy()
    completed_map = {
        int(r["Session_ID"]): r
        for _, r in completed_rows.iterrows()
    }

    existing_hist = {
        int(item["session_id"]): item
        for item in state.get("history", [])
        if int(item["session_id"]) in completed_map
    }
    upcoming_list = state.get("upcoming", [])
    still_upcoming = []

    for pred in upcoming_list:
        sid = int(pred["session_id"])
        if sid in completed_map and sid not in existing_hist:
            existing_hist[sid] = grade_consensus_item(pred, completed_map[sid])
        elif sid not in completed_map:
            still_upcoming.append(pred)

    rebuilt_stats = {m: default_model_stat() for m in MODEL_NAMES}
    sorted_hist = sorted(existing_hist.values(), key=lambda x: x["session_id"], reverse=True)[:250]

    for item in sorted_hist:
        row = completed_map[int(item["session_id"])]
        grade_consensus_item(item, row)
        actual = int(row["Winning_Number"])

        for m_name, m_info in item.get("models", {}).items():
            st = rebuilt_stats.setdefault(m_name, default_model_stat())
            ev = evaluate_model_draw(m_info, actual)

            st["evaluated"] += 1
            st["total_points"] = round(st["total_points"] + ev["earned"], 2)
            if ev["hit_any_anchor"]:
                st["anchor_hits"] += 1
            if ev["hit_both_anchors"]:
                st["both_anchor_hits"] += 1
            st["exact_hits"] += ev["exact_cnt"]
            st["reverse_hits"] += ev["rev_cnt"]
            st["pos_pair_hits"] += ev["pos_cnt"]
            st["any_pair_hits"] += ev["any_cnt"]

            m_info["earned_pts"] = ev["earned"]
            m_info["score_detail"] = ev

            m_grid = m_info.get("grid_100")
            if isinstance(m_grid, list) and len(m_grid) == 100:
                ll, brier = score_probability_grid(m_grid, actual)
                st["prob_evaluated"] += 1
                st["log_loss_sum"] += ll
                st["brier_score_sum"] += brier

    for m_name, st in rebuilt_stats.items():
        p_eval = st["prob_evaluated"]
        if p_eval > 0:
            avg_ll = st["log_loss_sum"] / p_eval
            avg_br = st["brier_score_sum"] / p_eval
            bss = 1.0 - (avg_br / UNIFORM_BRIER_REF)
            st["avg_log_loss"] = round(avg_ll, 4)
            st["avg_brier_score"] = round(avg_br, 5)
            st["brier_skill_vs_uniform"] = round(bss, 4)
        st.pop("log_loss_sum", None)
        st.pop("brier_score_sum", None)

    state["model_stats"] = rebuilt_stats

    raw_weights = {}
    for m in MODEL_NAMES:
        st = state["model_stats"].get(m, default_model_stat())
        avg_pts = (st["total_points"] + 8.0 * 0.55) / (st["evaluated"] + 8.0)
        raw_weights[m] = avg_pts ** 1.5

    state["model_weights"] = apply_weight_guardrails(raw_weights, floor=0.14, cap=0.28)
    state["history"] = sorted_hist
    state["upcoming"] = still_upcoming
    return state


def select_majority_protected_anchors(
    p_anchor_consensus: np.ndarray,
    model_top2_map: dict[str, list[int]],
    min_votes: int = 2,
) -> tuple[int, int, dict[int, int]]:
    vote_counts = {d: 0 for d in range(10)}
    for digits in model_top2_map.values():
        for d in set(digits[:2]):
            vote_counts[int(d)] += 1

    ranked_all = [int(x) for x in np.argsort(p_anchor_consensus)[::-1]]
    majority_digits = [d for d in ranked_all if vote_counts[d] >= min_votes]
    solo_digits = [d for d in ranked_all if vote_counts[d] < min_votes]

    ordered = majority_digits + solo_digits
    return ordered[0], ordered[1], vote_counts


def select_consensus_pairs_with_overlap_and_wildcard(
    p_consensus: np.ndarray,
    model_breakdown: dict[str, dict],
    d1: int,
    d2: int,
) -> list[dict]:
    """
    1. Applies a +12% overlap bonus for each extra model placing a pair in its own Top-3
       (rewarding multi-model convergence like 48 on 2 Dec PM).
    2. Selects Top 5 Anchor-Filtered pairs (containing d1 or d2).
    3. Reserves Slot #6 for the highest-scoring Wildcard pair across all 100 numbers
       if a non-anchor pair outranks the #6 anchor pair.
    """
    scored_grid = np.copy(p_consensus)
    pair_supporters_map = {idx: [] for idx in range(100)}

    for idx in range(100):
        pair_str = f"{idx:02d}"
        t, u = idx // 10, idx % 10
        top3_supporters = []
        anchor_supporters = []
        for m, info in model_breakdown.items():
            if pair_str in info["top_pairs"]:
                top3_supporters.append(m)
            elif info["anchor_digit"] in (t, u):
                anchor_supporters.append(m)

        if len(top3_supporters) >= 2:
            scored_grid[idx] *= 1.0 + 0.12 * (len(top3_supporters) - 1)
        pair_supporters_map[idx] = top3_supporters + anchor_supporters

    scored_grid /= scored_grid.sum()
    ranked_indices = [int(x) for x in np.argsort(scored_grid)[::-1]]

    anchor_candidates = []
    wildcard_candidates = []
    for idx in ranked_indices:
        t, u = idx // 10, idx % 10
        if t in (d1, d2) or u in (d1, d2):
            anchor_candidates.append(idx)
        else:
            wildcard_candidates.append(idx)

    selected = []
    for idx in anchor_candidates[:5]:
        t, u = idx // 10, idx % 10
        selected.append({
            "pair": f"{idx:02d}",
            "reverse": f"{u}{t}",
            "prob": round(float(scored_grid[idx]), 4),
            "tier": "CORE" if len(selected) < 3 else "EXTENDED",
            "is_wildcard": False,
            "contains_primary": bool(t == d1 or u == d1),
            "supporters": pair_supporters_map[idx],
        })

    # Slot #6: Top Wildcard pair if stronger than the 6th anchor candidate, else 6th anchor pair
    sixth_anchor = anchor_candidates[5] if len(anchor_candidates) > 5 else None
    top_wildcard = wildcard_candidates[0] if wildcard_candidates else None

    if top_wildcard is not None and (sixth_anchor is None or scored_grid[top_wildcard] > scored_grid[sixth_anchor]):
        idx = top_wildcard
        is_wc = True
    else:
        idx = sixth_anchor
        is_wc = False

    if idx is not None:
        t, u = idx // 10, idx % 10
        selected.append({
            "pair": f"{idx:02d}",
            "reverse": f"{u}{t}",
            "prob": round(float(scored_grid[idx]), 4),
            "tier": "EXTENDED",
            "is_wildcard": is_wc,
            "contains_primary": bool(t == d1 or u == d1),
            "supporters": pair_supporters_map[idx],
        })

    return selected


def compute_confidence_score(
    d1_votes: int,
    d2_votes: int,
    d1: int,
    d2: int,
    model_top2_map: dict[str, list[int]],
    model_stats: dict[str, dict],
    core_top3_prob_sum: float,
) -> dict:
    """
    Single-Draw LIVE_LAG 0-100 Confidence Score (3 signals):
      1. Committee Anchor Agreement (40 pts)
      2. Top-2 Leaderboard Leaders Alignment (30 pts)
      3. Core Top-3 Probability Lift vs. 3.0% Random Baseline (30 pts)
    """
    best_votes = max(d1_votes, d2_votes)
    if best_votes >= 5:
        agree_pts = 40
    elif best_votes == 4:
        agree_pts = 32
    elif best_votes == 3:
        agree_pts = 24
    elif best_votes == 2 and min(d1_votes, d2_votes) >= 2:
        agree_pts = 16
    else:
        agree_pts = 8

    ranked_leaders = sorted(
        MODEL_NAMES,
        key=lambda m: model_stats.get(m, {}).get("total_points", 0.0),
        reverse=True,
    )[:2]
    consensus_set = {d1, d2}
    leader_hits = sum(
        1 for m in ranked_leaders
        if any(dig in consensus_set for dig in model_top2_map.get(m, []))
    )
    leader_pts = 30 if leader_hits == 2 else (15 if leader_hits == 1 else 0)

    # Temperature-smoothed Top-3 random baseline is 3.0%; 3.2x lift (9.6%+) earns full 30 pts
    lift_ratio = core_top3_prob_sum / 0.03
    lift_pts = int(round(min(30.0, max(0.0, (lift_ratio - 1.2) * 15.0))))

    total_score = int(min(100, max(0, agree_pts + leader_pts + lift_pts)))

    if total_score >= 75:
        tier = "HIGH"
        label = "HIGH CONVICTION"
    elif total_score >= 50:
        tier = "MODERATE"
        label = "MODERATE"
    else:
        tier = "LOW"
        label = "LOW / SPLIT"

    return {
        "score": total_score,
        "tier": tier,
        "label": label,
        "breakdown": {
            "agreement_pts": agree_pts,
            "leaders_pts": leader_pts,
            "lift_pts": lift_pts,
            "top3_prob_sum": round(core_top3_prob_sum, 4),
            "leaders_aligned": ranked_leaders,
        },
    }


def main():
    df = pd.read_csv(DRAWS_PATH)
    now_mmt = datetime.now(YANGON_TZ)
    years_to_check = sorted(set(df["Year"].dropna().astype(int).tolist() + [now_mmt.year, now_mmt.year + 1]))
    th_map = get_thai_holiday_map(years_to_check)

    df = ensure_future_slots(df, th_map, min_open_slots=10)
    state = load_existing_predictions()
    state["thai_holidays"] = th_map
    state = score_completed_sessions(df, state)

    hist = df[df["Winning_Number"].notna()].copy()
    hist["Winning_Number"] = hist["Winning_Number"].astype(int)
    state["drought_radar"] = compute_drought_radar(hist)

    feat_df, tree_cols, hybrid_cols = build_features(df)
    completed_feats = feat_df[(feat_df["Session_ID"] >= 15) & (feat_df["Winning_Number"].notna())]
    train_df = completed_feats.tail(ROLLING_WINDOW)

    X_train_full = train_df[tree_cols]
    X_train_hybrid = train_df[hybrid_cols]
    y_train_num = train_df["Winning_Number"].astype(int).values

    ml_models, model_status = fit_ml_models(X_train_full, X_train_hybrid, y_train_num)

    # Next Immediate Draw ONLY (100% real confirmed lags, zero chained guesses)
    next_row = df[df["Winning_Number"].isna()].iloc[0]
    sid = int(next_row["Session_ID"])
    row_mask = feat_df["Session_ID"] == sid

    X_next_full = feat_df.loc[row_mask, tree_cols]
    X_next_hybrid = feat_df.loc[row_mask, hybrid_cols]
    obs_hist_600 = hist.tail(ROLLING_WINDOW).copy()

    raw_model_grids = {
        "Bayesian_Markov": predict_bayesian_pure_transition(obs_hist_600, next_row)
    }

    for m_name, (clf_t, clf_u, clf_b) in ml_models.items():
        X_in = X_next_hybrid if m_name == "TabPFN_3.5" else X_next_full
        try:
            pt = clf_t.predict_proba(X_in)[0]
            pu = clf_u.predict_proba(X_in)[0]
            pb = clf_b.predict_proba(X_in)[0]
            raw_model_grids[m_name] = combine_t_u_brake(pt, pu, pb)
        except Exception as exc:
            print(f"[WARN] {m_name} skipped on next draw: {exc}")
            if m_name == "TabPFN_3.5":
                model_status["TabPFN_3.5"] = "quota_skipped"

    step_weights = {m: state["model_weights"].get(m, 0.20) for m in raw_model_grids}
    w_sum = sum(step_weights.values())
    step_weights = {m: w / w_sum for m, w in step_weights.items()}

    # Temperature-smooth each model's grid before blending so sharp spikes don't drown consensus
    p_consensus = np.zeros(100)
    for m_name, raw_grid in raw_model_grids.items():
        smooth_grid = temperature_smooth_grid(raw_grid, temperature=BLEND_TEMPERATURE)
        p_consensus += step_weights[m_name] * smooth_grid
    p_consensus /= p_consensus.sum()

    model_breakdown = {}
    model_top2_map = {}
    for m_name, raw_grid in raw_model_grids.items():
        m_anc = grid_to_anchor_probs(raw_grid)
        m_top_digits = [int(x) for x in np.argsort(m_anc)[::-1][:2]]
        model_top2_map[m_name] = m_top_digits
        top_indices = np.argsort(raw_grid)[::-1][:3]
        m_top_pairs = [f"{int(idx):02d}" for idx in top_indices]
        m_top_pairs_prob = [
            {"pair": f"{int(idx):02d}", "prob": round(float(raw_grid[idx]), 4)}
            for idx in top_indices
        ]
        model_breakdown[m_name] = {
            "active_in_forecast": True,
            "anchor_digit": m_top_digits[0],
            "backup_digit": m_top_digits[1],
            "anchor_prob": round(float(m_anc[m_top_digits[0]]), 4),
            "top_pairs": m_top_pairs,
            "top_pairs_prob": m_top_pairs_prob,
            "grid_100": [round(float(x), 4) for x in raw_grid],
        }

    p_anchor_consensus = grid_to_anchor_probs(p_consensus)
    d1, d2, vote_counts = select_majority_protected_anchors(
        p_anchor_consensus, model_top2_map, min_votes=2
    )
    d1_votes = vote_counts[d1]
    d2_votes = vote_counts[d2]

    consensus_pairs = select_consensus_pairs_with_overlap_and_wildcard(
        p_consensus=p_consensus,
        model_breakdown=model_breakdown,
        d1=d1,
        d2=d2,
    )

    core_top3_prob_sum = sum(p["prob"] for p in consensus_pairs[:3])
    confidence = compute_confidence_score(
        d1_votes=d1_votes,
        d2_votes=d2_votes,
        d1=d1,
        d2=d2,
        model_top2_map=model_top2_map,
        model_stats=state.get("model_stats", {}),
        core_top3_prob_sum=core_top3_prob_sum,
    )

    raw_date = str(next_row["Date"]).strip()
    active_slot_models = list(raw_model_grids.keys())
    next_prediction = {
        "session_id": sid,
        "date": raw_date,
        "short_date": format_short_date(raw_date),
        "day": format_day_short(raw_date),
        "day_full": format_day_name(raw_date),
        "session": "PM" if int(next_row["Is_PM"]) == 1 else "AM",
        "forecast_mode": "LIVE_LAG",
        "active_models": active_slot_models,
        "confidence": confidence,
        "primary_anchor": {
            "digit": d1,
            "prob": round(float(p_anchor_consensus[d1]), 4),
            "votes": f"{d1_votes}/{len(raw_model_grids)}",
        },
        "secondary_anchor": {
            "digit": d2,
            "prob": round(float(p_anchor_consensus[d2]), 4),
            "votes": f"{d2_votes}/{len(raw_model_grids)}",
        },
        "intersection_pairs": [f"{d1}{d2}", f"{d2}{d1}"],
        "top_pairs": consensus_pairs,
        "consensus_grid_100": [round(float(x), 4) for x in p_consensus],
        "models": model_breakdown,
    }

    state["active_models"] = active_slot_models
    state["model_status"] = model_status
    state["upcoming"] = [next_prediction]
    state["updated_at_iso"] = now_mmt.isoformat()
    state["updated_at"] = f"{now_mmt.day} {now_mmt.strftime('%b')} • {now_mmt.strftime('%I:%M %p').lstrip('0')} MMT"
    state.pop("latest_session_id", None)

    with open(PRED_PATH, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2)
    print(f"[OK] SAI 2D single-slot LIVE_LAG prediction generated for {raw_date} ({next_prediction['session']}).")


if __name__ == "__main__":
    main()
