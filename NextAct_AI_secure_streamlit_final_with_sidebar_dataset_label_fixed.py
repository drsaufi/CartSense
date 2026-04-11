from pathlib import Path
import hashlib
import hmac
import json
import time
from datetime import datetime, timezone
from typing import Any

import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

APP_TITLE = "NextAct AI"
APP_SUBTITLE = "Predict • Explain • Intervene"

BASE_DIR = Path(__file__).resolve().parent
EXCEL_PATH = BASE_DIR / "online_shoppers_preprocessed.xlsx"
AUDIT_LOG_PATH = BASE_DIR / "nextact_ai_audit_log.jsonl"

TARGET_COL = "Revenue"
TEST_SIZE = 0.20
RANDOM_STATE = 42

HIGH_RISK_THRESHOLD = 0.70
MEDIUM_RISK_THRESHOLD = 0.40

DEFAULT_SESSION_TIMEOUT_MINUTES = 20
DEFAULT_MAX_FAILED_ATTEMPTS = 5
DEFAULT_LOCKOUT_MINUTES = 15

st.set_page_config(page_title="NextAct AI Dashboard", page_icon="🛒", layout="wide")

st.markdown("""
<style>
.main { padding-top: 1rem; background: #F8FAFC; }
.hero-wrap { padding: 1.5rem 1.6rem; border-radius: 22px; background: linear-gradient(135deg, #0F62FE 0%, #3B82F6 100%); color: white; margin-bottom: 1rem; box-shadow: 0 8px 24px rgba(15, 98, 254, 0.18); }
.hero-title { font-size: 2.2rem; font-weight: 800; margin-bottom: 0.35rem; }
.hero-subtitle { font-size: 1rem; opacity: 0.95; margin-bottom: 0.65rem; }
.hero-note { font-size: 0.98rem; opacity: 0.92; max-width: 820px; }
.hero-subline { margin-top: 0.7rem; display: inline-block; background: rgba(255,255,255,0.16); border: 1px solid rgba(255,255,255,0.22); padding: 0.35rem 0.65rem; border-radius: 999px; font-size: 0.84rem; font-weight: 600; }
.card { background: white; border: 1px solid #E5E7EB; border-radius: 18px; padding: 1rem 1.05rem; box-shadow: 0 2px 10px rgba(17, 24, 39, 0.05); margin-bottom: 1rem; }
.metric-card { background: white; border: 1px solid #E5E7EB; border-radius: 16px; padding: 0.9rem 1rem; text-align: center; box-shadow: 0 2px 8px rgba(17, 24, 39, 0.04); }
.metric-label { font-size: 0.82rem; color: #6B7280; margin-bottom: 0.2rem; }
.metric-value { font-size: 1.45rem; font-weight: 800; color: #111827; }
.section-title { font-size: 1.15rem; font-weight: 700; color: #111827; margin-bottom: 0.2rem; }
.section-subtitle { color: #6B7280; font-size: 0.92rem; margin-bottom: 0.8rem; }
.scenario-card { background: white; border: 1px solid #E5E7EB; border-radius: 18px; padding: 1rem; box-shadow: 0 2px 10px rgba(17, 24, 39, 0.05); min-height: 180px; }
.scenario-title { font-size: 1rem; font-weight: 700; color: #111827; margin-bottom: 0.35rem; }
.scenario-desc { color: #6B7280; font-size: 0.9rem; margin-bottom: 0.55rem; }
.tag { display: inline-block; padding: 0.24rem 0.55rem; border-radius: 999px; font-size: 0.78rem; font-weight: 600; margin-right: 0.3rem; margin-top: 0.2rem; border: 1px solid #E5E7EB; background: #F9FAFB; }
.tag-high { color: #B91C1C; background: #FEE2E2; border-color: #FECACA; }
.tag-medium { color: #B45309; background: #FEF3C7; border-color: #FDE68A; }
.tag-low { color: #166534; background: #DCFCE7; border-color: #BBF7D0; }
.selected-card { border: 2px solid #0F62FE !important; box-shadow: 0 4px 16px rgba(15,98,254,0.12) !important; }
.risk-box { border-radius: 18px; padding: 1rem 1.05rem; border: 1px solid #E5E7EB; background: white; box-shadow: 0 2px 10px rgba(17, 24, 39, 0.05); }
.risk-high { color: #DC2626; font-size: 1.7rem; font-weight: 800; }
.risk-medium { color: #F59E0B; font-size: 1.7rem; font-weight: 800; }
.risk-low { color: #16A34A; font-size: 1.7rem; font-weight: 800; }
.snapshot-card { background: white; border: 1px solid #E5E7EB; border-radius: 16px; padding: 0.85rem 0.95rem; text-align: center; box-shadow: 0 2px 8px rgba(17, 24, 39, 0.04); }
.snapshot-label { color: #6B7280; font-size: 0.8rem; margin-bottom: 0.2rem; }
.snapshot-value { color: #111827; font-size: 1.15rem; font-weight: 800; }
.action-box { background: linear-gradient(180deg, #FFFFFF 0%, #F9FAFB 100%); border: 1px solid #E5E7EB; border-radius: 18px; padding: 1rem 1.05rem; box-shadow: 0 2px 10px rgba(17, 24, 39, 0.05); }
.impact-box { background: #EFF6FF; border-left: 5px solid #0F62FE; border-radius: 12px; padding: 0.9rem 1rem; margin-top: 0.75rem; margin-bottom: 1rem; }
.logic-card { background: white; border: 1px solid #E5E7EB; border-radius: 16px; padding: 0.95rem 1rem; box-shadow: 0 2px 8px rgba(17, 24, 39, 0.04); min-height: 150px; }
.topbar { background: white; border: 1px solid #E5E7EB; border-radius: 16px; padding: 0.8rem 1rem; margin-bottom: 1rem; box-shadow: 0 2px 8px rgba(17, 24, 39, 0.04); }
.small-note { color: #6B7280; font-size: 0.84rem; }
.security-good { color: #166534; font-weight: 700; }
.security-warn { color: #B45309; font-weight: 700; }
.quick-card { background: white; border: 1px solid #E5E7EB; border-radius: 16px; padding: 0.9rem 0.95rem; box-shadow: 0 2px 8px rgba(17,24,39,0.04); }
.quick-label { color: #6B7280; font-size: 0.74rem; text-transform: uppercase; letter-spacing: .04em; margin-bottom: 0.2rem; }
.quick-value { color: #111827; font-size: 1rem; font-weight: 800; line-height: 1.25; }
.quick-sub { color: #6B7280; font-size: 0.82rem; margin-top: 0.22rem; }
.focus-card { background: white; border: 1px solid #E5E7EB; border-radius: 20px; padding: 1.1rem 1.15rem; box-shadow: 0 4px 14px rgba(17,24,39,0.06); margin-bottom: 0.9rem; }
.focus-title { font-size: 0.8rem; color: #6B7280; text-transform: uppercase; letter-spacing: .04em; margin-bottom: 0.18rem; }
.focus-value { font-size: 2rem; font-weight: 900; line-height: 1.05; margin-bottom: 0.4rem; }
.focus-note { color: #4B5563; font-size: 0.9rem; line-height: 1.4; }
.active-banner { background: #EFF6FF; border: 1px solid #BFDBFE; border-radius: 16px; padding: 0.85rem 1rem; margin: 0.4rem 0 0.95rem 0; }
.clean-list { margin: 0.15rem 0 0 0; padding-left: 1rem; color: #4B5563; }
.conclusion-strip { background: linear-gradient(180deg, #FFFFFF 0%, #F8FBFF 100%); border: 1px solid #D7E8FF; border-radius: 18px; padding: 1rem; margin-bottom: 1rem; box-shadow: 0 4px 14px rgba(17,24,39,0.04); }
.sidebar-note { color: #6B7280; font-size: 0.84rem; }
</style>
""", unsafe_allow_html=True)

def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()

def get_security_config() -> dict[str, Any]:
    try:
        cfg = dict(st.secrets.get("security", {}))
    except Exception:
        cfg = {}
    return cfg

SECURITY_CFG = get_security_config()
USERS_CFG = SECURITY_CFG.get("users", {})
SESSION_TIMEOUT_MINUTES = int(SECURITY_CFG.get("session_timeout_minutes", DEFAULT_SESSION_TIMEOUT_MINUTES))
MAX_FAILED_ATTEMPTS = int(SECURITY_CFG.get("max_failed_attempts", DEFAULT_MAX_FAILED_ATTEMPTS))
LOCKOUT_MINUTES = int(SECURITY_CFG.get("lockout_minutes", DEFAULT_LOCKOUT_MINUTES))

def sha256_hex(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()

def audit_log(event_type: str, status: str = "ok", details: dict[str, Any] | None = None) -> None:
    record = {
        "timestamp_utc": utc_now_iso(),
        "event_type": event_type,
        "status": status,
        "username": st.session_state.get("auth_username"),
        "role": st.session_state.get("auth_role"),
        "details": details or {},
    }
    try:
        with AUDIT_LOG_PATH.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    except Exception:
        pass

def secure_stop(user_message: str, event_type: str, debug_detail: str | None = None) -> None:
    audit_log(event_type, status="error", details={"debug_detail": debug_detail})
    st.error(user_message)
    st.stop()

def init_auth_state() -> None:
    defaults = {
        "is_authenticated": False,
        "auth_username": None,
        "auth_role": None,
        "auth_display_name": None,
        "last_activity_ts": None,
        "failed_login_attempts": 0,
        "lockout_until_ts": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value

def verify_password(username: str, password_plaintext: str) -> bool:
    user_cfg = USERS_CFG.get(username)
    if not user_cfg:
        return False
    expected_hash = str(user_cfg.get("password_sha256", "")).strip()
    if not expected_hash:
        return False
    candidate_hash = sha256_hex(password_plaintext)
    return hmac.compare_digest(candidate_hash, expected_hash)

def login_user(username: str) -> None:
    user_cfg = USERS_CFG.get(username, {})
    st.session_state.is_authenticated = True
    st.session_state.auth_username = username
    st.session_state.auth_role = str(user_cfg.get("role", "viewer"))
    st.session_state.auth_display_name = str(user_cfg.get("display_name", username))
    st.session_state.last_activity_ts = time.time()
    st.session_state.failed_login_attempts = 0
    st.session_state.lockout_until_ts = None
    audit_log("login", details={"role": st.session_state.auth_role})

def logout_user(reason: str = "manual_logout") -> None:
    audit_log("logout", details={"reason": reason})
    for key in ["is_authenticated", "auth_username", "auth_role", "auth_display_name", "last_activity_ts"]:
        if key in st.session_state:
            del st.session_state[key]
    init_auth_state()

def enforce_session_timeout() -> None:
    if not st.session_state.get("is_authenticated"):
        return
    last_ts = st.session_state.get("last_activity_ts")
    if last_ts is None:
        st.session_state.last_activity_ts = time.time()
        return
    now_ts = time.time()
    timeout_seconds = SESSION_TIMEOUT_MINUTES * 60
    if now_ts - float(last_ts) > timeout_seconds:
        logout_user(reason="session_timeout")
        st.warning("Your session expired due to inactivity. Please sign in again.")
        st.rerun()
    st.session_state.last_activity_ts = now_ts

def auth_gate() -> None:
    init_auth_state()
    if not USERS_CFG:
        secure_stop(
            "Security configuration is missing. Add user credentials to Streamlit secrets before running this app.",
            event_type="missing_security_config",
            debug_detail="No [security.users] entries found in st.secrets.",
        )

    lockout_until = st.session_state.get("lockout_until_ts")
    now_ts = time.time()
    if lockout_until and now_ts < float(lockout_until):
        remaining_seconds = int(float(lockout_until) - now_ts)
        remaining_minutes = max(1, (remaining_seconds + 59) // 60)
        st.error(f"Too many failed sign-in attempts. Try again in about {remaining_minutes} minute(s).")
        st.stop()

    if st.session_state.get("is_authenticated"):
        enforce_session_timeout()
        return

    st.markdown(f"""
        <div class="hero-wrap">
            <div class="hero-title">{APP_TITLE}</div>
            <div class="hero-subtitle">Secure Internal Access</div>
            <div class="hero-note">
                This prototype is restricted to approved internal users. Sign in to access the intervention engine.
            </div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("""
        <div class="card">
            <b>Prototype security posture</b><br><br>
            • Access is gated by credentials stored outside the codebase<br>
            • User roles control which tabs are visible<br>
            • Sessions expire after inactivity<br>
            • Login and access events are recorded in a local audit log
        </div>
        """, unsafe_allow_html=True)

    with st.form("login_form", clear_on_submit=False):
        username = st.text_input("Username")
        password = st.text_input("Password", type="password")
        submitted = st.form_submit_button("Sign in")

    if submitted:
        if verify_password(username.strip(), password):
            login_user(username.strip())
            st.success("Sign-in successful.")
            st.rerun()
        else:
            st.session_state.failed_login_attempts = int(st.session_state.get("failed_login_attempts", 0)) + 1
            audit_log("login_failed", status="denied", details={"attempts": st.session_state.failed_login_attempts})
            if st.session_state.failed_login_attempts >= MAX_FAILED_ATTEMPTS:
                st.session_state.lockout_until_ts = time.time() + (LOCKOUT_MINUTES * 60)
                st.error("Too many failed attempts. Temporary lockout activated.")
            else:
                st.error("Invalid username or password.")
        st.stop()

    st.stop()

def current_role() -> str:
    return str(st.session_state.get("auth_role", "viewer"))

def can_view_decision_drivers() -> bool:
    return current_role() in {"admin", "analyst"}

def can_view_intervention_logic() -> bool:
    return current_role() == "admin"

def can_view_security_tab() -> bool:
    return current_role() == "admin"

def can_view_security_details() -> bool:
    return current_role() == "admin"

def init_threshold_state() -> None:
    if "risk_threshold_high" not in st.session_state:
        st.session_state.risk_threshold_high = HIGH_RISK_THRESHOLD
    if "risk_threshold_medium" not in st.session_state:
        st.session_state.risk_threshold_medium = MEDIUM_RISK_THRESHOLD

def get_thresholds() -> tuple[float, float]:
    high = float(st.session_state.get("risk_threshold_high", HIGH_RISK_THRESHOLD))
    medium = float(st.session_state.get("risk_threshold_medium", MEDIUM_RISK_THRESHOLD))
    return high, medium

def render_admin_controls() -> None:
    if current_role() != "admin":
        return

    init_threshold_state()
    current_high, current_medium = get_thresholds()

    st.sidebar.markdown("## Admin Controls")
    with st.sidebar.form("admin_threshold_form"):
        st.markdown("**Risk Threshold Settings**")
        new_high = st.number_input("High Risk Threshold", min_value=0.50, max_value=0.95, value=float(current_high), step=0.01, format="%.2f")
        new_medium = st.number_input("Medium Risk Threshold", min_value=0.10, max_value=0.80, value=float(current_medium), step=0.01, format="%.2f")
        apply_changes = st.form_submit_button("Apply Thresholds")
        reset_defaults = st.form_submit_button("Reset Defaults")

    if apply_changes:
        if new_medium >= new_high:
            st.sidebar.error("Medium threshold must be lower than the high threshold.")
        else:
            old_high, old_medium = get_thresholds()
            st.session_state.risk_threshold_high = float(new_high)
            st.session_state.risk_threshold_medium = float(new_medium)
            audit_log("thresholds_updated", details={"old_high": old_high, "old_medium": old_medium, "new_high": float(new_high), "new_medium": float(new_medium)})
            st.sidebar.success("Thresholds updated for this session.")

    if reset_defaults:
        old_high, old_medium = get_thresholds()
        st.session_state.risk_threshold_high = HIGH_RISK_THRESHOLD
        st.session_state.risk_threshold_medium = MEDIUM_RISK_THRESHOLD
        audit_log("thresholds_reset", details={"old_high": old_high, "old_medium": old_medium, "new_high": HIGH_RISK_THRESHOLD, "new_medium": MEDIUM_RISK_THRESHOLD})
        st.sidebar.success("Thresholds reset to defaults.")

    current_high, current_medium = get_thresholds()
    st.sidebar.caption(f"Current thresholds → High: {current_high:.2f} | Medium: {current_medium:.2f}")

@st.cache_data
def load_data():
    if not EXCEL_PATH.exists():
        secure_stop("Required dataset file is missing. Please place the Excel workbook in the application folder.", "data_file_missing", str(EXCEL_PATH))
    try:
        model_df = pd.read_excel(EXCEL_PATH, sheet_name="Model Ready Full")
    except Exception as e:
        secure_stop("Unable to load the model-ready data. Please verify the workbook and sheet names.", "load_model_ready_failed", repr(e))
    cleaned_df = None
    try:
        cleaned_df = pd.read_excel(EXCEL_PATH, sheet_name="Cleaned Full")
    except Exception:
        cleaned_df = None
    return model_df, cleaned_df

@st.cache_resource
def train_model(df: pd.DataFrame):
    try:
        X = df.drop(columns=[TARGET_COL])
        y = df[TARGET_COL]
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y)
        model = RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE, class_weight="balanced", n_jobs=-1)
        model.fit(X_train, y_train)
        accuracy = model.score(X_test, y_test)
        feature_importance = pd.DataFrame({"Feature": X.columns, "Importance": model.feature_importances_}).sort_values("Importance", ascending=False).reset_index(drop=True)
        return model, X, y, X_test.reset_index(drop=True), y_test.reset_index(drop=True), accuracy, feature_importance
    except Exception as e:
        secure_stop("Unable to train the model in the current session.", "model_training_failed", repr(e))

def risk_level(abandonment_probability: float) -> str:
    high_threshold, medium_threshold = get_thresholds()
    if abandonment_probability >= high_threshold:
        return "High"
    if abandonment_probability >= medium_threshold:
        return "Medium"
    return "Low"

def risk_css_class(risk: str) -> str:
    return {"High": "risk-high", "Medium": "risk-medium", "Low": "risk-low"}.get(risk, "risk-low")

def infer_dropoff_reason(row: pd.Series) -> str:
    exit_rate = float(row.get("ExitRates", 0))
    bounce_rate = float(row.get("BounceRates", 0))
    page_value = float(row.get("PageValues", 0))
    duration = float(row.get("ProductRelated_Duration", 0))
    product_related = float(row.get("ProductRelated", 0))
    if exit_rate > 0.15 and page_value < 5:
        return "Price Hesitation"
    if product_related > 20 and duration > 300:
        return "Choice Overload"
    if bounce_rate > 0.10 or product_related < 10:
        return "Low Confidence"
    return "Ready to Buy"

def next_best_action(row: pd.Series) -> str:
    reason = infer_dropoff_reason(row)
    risk = row["abandonment_risk_level"]
    if reason == "Price Hesitation":
        return "Show a cheaper alternative or better-value option to reduce price resistance."
    if reason == "Choice Overload":
        return "Simplify the decision with a best-match recommendation or clearer product shortlist."
    if reason == "Low Confidence":
        return "Reinforce trust with ratings, reviews, and reassurance messaging."
    if reason == "Ready to Buy" and risk == "Low":
        return "Offer a bundle, add-on, or premium upsell to increase basket value."
    if risk == "High":
        return "Trigger a recovery intervention with a similar product recommendation."
    if risk == "Medium":
        return "Show a personalized nudge with a similar or complementary product."
    return "Keep the purchase flow smooth and offer a relevant add-on."

def explanation_text(row: pd.Series) -> str:
    reason = infer_dropoff_reason(row)
    if reason == "Price Hesitation":
        return "The shopper shows signs of price hesitation, with weak purchase value and a high likelihood of leaving the session."
    if reason == "Choice Overload":
        return "The shopper is highly engaged but may be comparing too many options, increasing decision friction."
    if reason == "Low Confidence":
        return "The shopper shows weaker engagement and lower confidence, which increases the likelihood of drop-off."
    return "The shopper shows stronger purchase intent with healthier engagement and lower drop-off signals."

def shopper_persona(row: pd.Series) -> str:
    reason = infer_dropoff_reason(row)
    if reason == "Price Hesitation":
        return "Price-Hesitant Explorer"
    if reason == "Choice Overload":
        return "Highly Engaged Comparer"
    if reason == "Ready to Buy":
        return "Ready-to-Buy Shopper"
    return "Low-Confidence Browser"

def recommended_message(risk: str) -> str:
    if risk == "High":
        return "Immediate recovery intervention recommended."
    if risk == "Medium":
        return "Personalized nudge recommended."
    return "Conversion likely — optimize basket value."

def business_impact_copy(risk: str) -> str:
    if risk == "High":
        return "This intervention aims to reduce drop-off and recover a potentially lost conversion."
    if risk == "Medium":
        return "This intervention aims to move a hesitant shopper closer to checkout."
    return "This intervention aims to increase average order value while preserving momentum."

def build_manual_input_template(columns: list[str]) -> dict:
    defaults = {}
    for col in columns:
        if col == TARGET_COL:
            continue
        if col.startswith("Month_") or col.startswith("VisitorType_"):
            defaults[col] = 0
        elif col == "Weekend":
            defaults[col] = 0
        else:
            defaults[col] = 0.0
    return defaults


def sync_simulated_scenario_state(selected_name: str) -> None:
    previous_name = st.session_state.get("last_simulated_scenario")
    if previous_name != selected_name:
        keys_to_clear = [
            key for key in list(st.session_state.keys())
            if key.startswith("tune_")
        ]
        for key in keys_to_clear:
            del st.session_state[key]
        st.session_state["last_simulated_scenario"] = selected_name

def create_input_df_from_scenario(columns: list[str], scenario: str) -> pd.DataFrame:
    data = build_manual_input_template(columns)
    preset_values = {
        "High-Risk shopper": {"Administrative": 1, "Administrative_Duration": 8.0, "Informational": 0, "Informational_Duration": 3.0, "ProductRelated": 8, "ProductRelated_Duration": 35.0, "BounceRates": 0.12, "ExitRates": 0.22, "PageValues": 2.0, "SpecialDay": 0.0, "OperatingSystems": 2, "Browser": 2, "Region": 1, "TrafficType": 2, "Weekend": 0},
        "Medium-Risk shopper": {"Administrative": 2, "Administrative_Duration": 15.0, "Informational": 1, "Informational_Duration": 8.0, "ProductRelated": 22, "ProductRelated_Duration": 300.0, "BounceRates": 0.02, "ExitRates": 0.08, "PageValues": 12.0, "SpecialDay": 0.0, "OperatingSystems": 2, "Browser": 2, "Region": 1, "TrafficType": 2, "Weekend": 0},
        "Low-Risk shopper": {"Administrative": 3, "Administrative_Duration": 25.0, "Informational": 2, "Informational_Duration": 20.0, "ProductRelated": 32, "ProductRelated_Duration": 620.0, "BounceRates": 0.01, "ExitRates": 0.04, "PageValues": 24.0, "SpecialDay": 0.0, "OperatingSystems": 2, "Browser": 2, "Region": 1, "TrafficType": 2, "Weekend": 0},
    }
    numeric_defaults = preset_values.get(scenario, {"Administrative": 2, "Administrative_Duration": 20.0, "Informational": 1, "Informational_Duration": 10.0, "ProductRelated": 20, "ProductRelated_Duration": 300.0, "BounceRates": 0.02, "ExitRates": 0.05, "PageValues": 8.0, "SpecialDay": 0.0, "OperatingSystems": 2, "Browser": 2, "Region": 1, "TrafficType": 2, "Weekend": 0})
    for col, default in numeric_defaults.items():
        if col in data:
            data[col] = default
    month_columns = [c for c in columns if c.startswith("Month_")]
    if month_columns:
        for c in month_columns:
            data[c] = 1 if c == "Month_May" else 0
        if sum(data[c] for c in month_columns) == 0:
            data[month_columns[0]] = 1
    vt_columns = [c for c in columns if c.startswith("VisitorType_")]
    if vt_columns:
        for c in vt_columns:
            data[c] = 0
        if scenario == "High-Risk shopper" and "VisitorType_New_Visitor" in vt_columns:
            data["VisitorType_New_Visitor"] = 1
        elif "VisitorType_Returning_Visitor" in vt_columns:
            data["VisitorType_Returning_Visitor"] = 1
        else:
            data[vt_columns[0]] = 1
    return pd.DataFrame([data])

def apply_advanced_tuning(input_df: pd.DataFrame) -> pd.DataFrame:
    st.sidebar.markdown("## Advanced Session Tuning")
    st.sidebar.caption("Optional: refine the selected simulated scenario. These controls reset when you switch shopper type.")
    df = input_df.copy()
    row = df.iloc[0].copy()

    editable_numeric = {
        "ProductRelated": ("Product Views", 0, int(row.get("ProductRelated", 0)), 1),
        "ProductRelated_Duration": ("Engagement Time (sec)", 0.0, float(row.get("ProductRelated_Duration", 0)), 1.0),
        "ExitRates": ("Exit Rate", 0.0, float(row.get("ExitRates", 0)), 0.01),
        "BounceRates": ("Bounce Rate", 0.0, float(row.get("BounceRates", 0)), 0.01),
        "PageValues": ("Page Value", 0.0, float(row.get("PageValues", 0)), 0.5),
        "Weekend": ("Weekend", 0, int(row.get("Weekend", 0)), 1),
    }

    for col, (label, min_val, default_val, step_val) in editable_numeric.items():
        if col not in df.columns:
            continue
        if isinstance(default_val, int):
            row[col] = st.sidebar.number_input(label, min_value=int(min_val), value=int(default_val), step=int(step_val), key=f"tune_{col}")
        else:
            row[col] = st.sidebar.number_input(label, min_value=float(min_val), value=float(default_val), step=float(step_val), key=f"tune_{col}", format="%.2f")

    vt_cols = [c for c in df.columns if c.startswith("VisitorType_")]
    if vt_cols:
        current_vt = vt_cols[0]
        for c in vt_cols:
            if int(row.get(c, 0)) == 1:
                current_vt = c
                break
        vt_options = [c.replace("VisitorType_", "") for c in vt_cols]
        current_option = current_vt.replace("VisitorType_", "")
        selected_option = st.sidebar.selectbox("Visitor Type", vt_options, index=vt_options.index(current_option) if current_option in vt_options else 0, key="tune_visitor")
        for c in vt_cols:
            row[c] = 1 if c == f"VisitorType_{selected_option}" else 0

    df.iloc[0] = row
    return df

def metric_card(label: str, value: str):
    st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
        </div>
        """, unsafe_allow_html=True)

def snapshot_card(label: str, value: str):
    st.markdown(f"""
        <div class="snapshot-card">
            <div class="snapshot-label">{label}</div>
            <div class="snapshot-value">{value}</div>
        </div>
        """, unsafe_allow_html=True)

def scenario_display_card(title: str, desc: str, tag_html: str, selected: bool = False):
    cls = "scenario-card selected-card" if selected else "scenario-card"
    st.markdown(f"""
        <div class="{cls}">
            <div class="scenario-title">{title}</div>
            <div class="scenario-desc">{desc}</div>
            {tag_html}
        </div>
        """, unsafe_allow_html=True)

def render_topbar():
    left, right = st.columns([5, 1])
    with left:
        st.markdown(f"""
            <div class="topbar">
                <b>Signed in as:</b> {st.session_state.get('auth_display_name')}
                <span class="small-note">({current_role()})</span>
            </div>
        """, unsafe_allow_html=True)
    with right:
        if st.button("Sign out"):
            logout_user()
            st.rerun()

def render_security_tab():
    st.markdown('<div class="section-title">Security & Trust</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-subtitle">Current controls built into this prototype and what should be added for production.</div>', unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    with c1:
        st.markdown(f"""
            <div class="card">
                <b>Current controls</b><br><br>
                <span class="security-good">✓ Login gate enabled</span><br>
                <span class="security-good">✓ Role-based access enabled</span><br>
                <span class="security-good">✓ Session timeout: {SESSION_TIMEOUT_MINUTES} min</span><br>
                <span class="security-good">✓ Failed-login lockout: {MAX_FAILED_ATTEMPTS} attempts</span><br>
                <span class="security-good">✓ Audit log written locally</span><br>
                <span class="security-good">✓ Generic UI errors (no stack traces shown)</span><br>
                <span class="security-good">✓ Public/non-production dataset only</span>
            </div>
        """, unsafe_allow_html=True)
    with c2:
        st.markdown("""
            <div class="card">
                <b>Production roadmap</b><br><br>
                <span class="security-warn">→ Replace form login with OIDC / SSO</span><br>
                <span class="security-warn">→ Enforce HTTPS/TLS at deployment</span><br>
                <span class="security-warn">→ Centralize logs and alerting</span><br>
                <span class="security-warn">→ Managed secrets rotation</span><br>
                <span class="security-warn">→ Formal RBAC policy and audit review</span><br>
                <span class="security-warn">→ Data minimization and retention controls</span>
            </div>
        """, unsafe_allow_html=True)
    if can_view_security_details():
        current_high, current_medium = get_thresholds()
        st.markdown(f"""
            <div class="card">
                <b>Admin note</b><br><br>
                This prototype writes a local JSONL audit log to the application folder. In production,
                this should be replaced by centralized logging with retention, access control, and alerting.<br><br>
                <b>Current session thresholds:</b><br>
                • High Risk: {current_high:.0%}<br>
                • Medium Risk: {current_medium:.0%}<br><br>
                Threshold changes are admin-only, session-scoped, and logged.
            </div>
        """, unsafe_allow_html=True)

auth_gate()
render_topbar()
render_admin_controls()

df, cleaned_df = load_data()
model, X, y, X_test, y_test, accuracy, feature_importance = train_model(df)

tabs = ["Live Demo", "Why It Matters"]
if can_view_decision_drivers():
    tabs.insert(1, "Decision Drivers")
if can_view_intervention_logic():
    tabs.insert(2 if "Decision Drivers" in tabs else 1, "Intervention Logic")
if can_view_security_tab():
    tabs.append("Security & Trust")

created_tabs = st.tabs(tabs)
tab_map = dict(zip(tabs, created_tabs))
tab1 = tab_map["Live Demo"]
tab4 = tab_map["Why It Matters"]
tab2 = tab_map.get("Decision Drivers")
tab3 = tab_map.get("Intervention Logic")
tab5 = tab_map.get("Security & Trust")

with tab1:
    st.markdown(f"""
        <div class="hero-wrap">
            <div class="hero-title">{APP_TITLE}</div>
            <div class="hero-subtitle">AI Intervention Engine for Smart E-Commerce</div>
            <div class="hero-note">
                Detect risk early, infer the likely reason for drop-off, and trigger the next best action before conversion is lost.
            </div>
            <div class="hero-subline">Scenario → Snapshot → Decision → Conclusion</div>
        </div>
        """, unsafe_allow_html=True)

    k1, k2, k3 = st.columns(3)
    with k1:
        metric_card("Rows Trained", f"{len(df):,}")
    with k2:
        metric_card("Model Accuracy", f"{accuracy:.2%}")
    with k3:
        metric_card("Purchase Rate", f"{y.mean():.2%}")

    st.markdown('<div class="section-title">1. Choose Scenario</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-subtitle">Use a real sample or simulate one of the shopper types.</div>', unsafe_allow_html=True)

    scenario_mode = st.radio("Demo source", ["Use Real Dataset Sample", "Simulate Live Intervention"], horizontal=True, label_visibility="collapsed", key="scenario_mode_main")

    lookup_title = {
        "High-Risk shopper": "Price-Hesitant Explorer",
        "Medium-Risk shopper": "Highly Engaged Comparer",
        "Low-Risk shopper": "Ready-to-Buy Shopper",
    }

    selected_name = None
    if scenario_mode == "Simulate Live Intervention":
        selected_name = st.radio(
            "Simulated shopper type",
            ["High-Risk shopper", "Medium-Risk shopper", "Low-Risk shopper"],
            horizontal=True,
            label_visibility="collapsed",
            key="simulated_scenario_main",
        )

    current_title = lookup_title.get(selected_name, "")

    s1, s2, s3 = st.columns(3)
    with s1:
        scenario_display_card("Price-Hesitant Explorer", "Lower purchase value and stronger exit signals. Best for recovery support.", '<span class="tag tag-high">High Risk</span><span class="tag">Price Hesitation</span>', selected=(current_title == "Price-Hesitant Explorer"))
    with s2:
        scenario_display_card("Highly Engaged Comparer", "Strong browsing activity, but decision friction is holding the shopper back.", '<span class="tag tag-medium">Medium Risk</span><span class="tag">Choice Overload</span>', selected=(current_title == "Highly Engaged Comparer"))
    with s3:
        scenario_display_card("Ready-to-Buy Shopper", "Strong purchase intent and healthy engagement. Best for value optimization.", '<span class="tag tag-low">Low Risk</span><span class="tag">High Intent</span>', selected=(current_title == "Ready-to-Buy Shopper"))

    if scenario_mode == "Use Real Dataset Sample":
        row_index = st.slider("Choose sample session", 0, len(X_test) - 1, 0)
        input_df = X_test.iloc[[row_index]].copy().reset_index(drop=True)
        actual_purchase = int(y_test.iloc[row_index])
        scenario_label = f"Real dataset sample #{row_index}"
    else:
        sync_simulated_scenario_state(selected_name)
        input_df = create_input_df_from_scenario(X.columns.tolist(), selected_name)
        input_df = apply_advanced_tuning(input_df)
        actual_purchase = None
        scenario_label = lookup_title.get(selected_name, selected_name)

    purchase_probability = float(model.predict_proba(input_df)[0][1])
    abandonment_probability = 1 - purchase_probability
    risk = risk_level(abandonment_probability)

    output_row = input_df.iloc[0].copy()
    output_row["abandonment_risk_level"] = risk
    reason = infer_dropoff_reason(output_row)
    action = next_best_action(output_row)
    explanation = explanation_text(output_row)
    persona = shopper_persona(output_row)
    message = recommended_message(risk)
    impact_copy = business_impact_copy(risk)

    audit_log("demo_view", details={"mode": scenario_mode, "reason": reason, "risk": risk})

    st.markdown(f"""
        <div class="active-banner">
            <b>Current scenario:</b> {scenario_label} &nbsp;&nbsp;|&nbsp;&nbsp;
            <b>Persona:</b> {persona} &nbsp;&nbsp;|&nbsp;&nbsp;
            <b>Risk:</b> {risk}
        </div>
    """, unsafe_allow_html=True)

    visitor_type = "Unknown"
    vt_cols = [c for c in input_df.columns if c.startswith("VisitorType_")]
    for c in vt_cols:
        if int(input_df.iloc[0][c]) == 1:
            visitor_type = c.replace("VisitorType_", "").replace("_", " ")
            break

    st.markdown('<div class="section-title">2. Snapshot</div>', unsafe_allow_html=True)
    snap1, snap2, snap3, snap4, snap5 = st.columns(5)
    with snap1:
        snapshot_card("Product Views", f"{int(input_df.iloc[0].get('ProductRelated', 0))}")
    with snap2:
        snapshot_card("Engagement", f"{int(input_df.iloc[0].get('ProductRelated_Duration', 0))} sec")
    with snap3:
        snapshot_card("Exit Rate", f"{float(input_df.iloc[0].get('ExitRates', 0)):.2f}")
    with snap4:
        snapshot_card("Page Value", f"{float(input_df.iloc[0].get('PageValues', 0)):.2f}")
    with snap5:
        snapshot_card("Visitor", visitor_type)

    st.markdown('<div class="section-title">3. Decision</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-subtitle">The main conclusion is shown first, with supporting details underneath.</div>', unsafe_allow_html=True)

    q1, q2, q3, q4 = st.columns(4)
    with q1:
        st.markdown(f"""
            <div class="quick-card">
                <div class="quick-label">Risk</div>
                <div class="quick-value">{risk}</div>
                <div class="quick-sub">{abandonment_probability:.1%} abandonment probability</div>
            </div>
        """, unsafe_allow_html=True)
    with q2:
        st.markdown(f"""
            <div class="quick-card">
                <div class="quick-label">Reason</div>
                <div class="quick-value">{reason}</div>
                <div class="quick-sub">{persona}</div>
            </div>
        """, unsafe_allow_html=True)
    with q3:
        st.markdown(f"""
            <div class="quick-card">
                <div class="quick-label">Action</div>
                <div class="quick-value">{message}</div>
                <div class="quick-sub">Next best intervention</div>
            </div>
        """, unsafe_allow_html=True)
    with q4:
        st.markdown(f"""
            <div class="quick-card">
                <div class="quick-label">Impact</div>
                <div class="quick-value">Conversion support</div>
                <div class="quick-sub">{impact_copy}</div>
            </div>
        """, unsafe_allow_html=True)

    left, right = st.columns([1, 1])
    with left:
        st.markdown(f"""
            <div class="focus-card">
                <div class="focus-title">Primary conclusion</div>
                <div class="{risk_css_class(risk)} focus-value">{risk} Risk</div>
                <div class="focus-note">{explanation}</div>
            </div>
        """, unsafe_allow_html=True)

    with right:
        st.markdown(f"""
            <div class="focus-card">
                <div class="focus-title">Recommended recovery strategy</div>
                <div class="quick-value">{action}</div>
                <div class="quick-sub">Use this action to move the shopper closer to conversion.</div>
            </div>
        """, unsafe_allow_html=True)

    st.markdown(f"""
        <div class="conclusion-strip">
            <b>Conclusion:</b> This shopper is <b>{risk.lower()} risk</b> and is most likely dropping off because of
            <b>{reason.lower()}</b>. The best next move is to trigger the recommended intervention above.
        </div>
    """, unsafe_allow_html=True)

    with st.expander("See supporting details"):
        d1, d2 = st.columns(2)
        with d1:
            st.markdown("**Why this decision was made**")
            st.write(explanation)
            st.markdown("**Purchase probability**")
            st.write(f"{purchase_probability:.1%}")
            if actual_purchase is not None:
                st.caption(f"Actual dataset outcome: {'Purchase' if actual_purchase == 1 else 'No Purchase'}")
        with d2:
            st.markdown("**Without intervention**")
            st.markdown("<ul class='clean-list'><li>Shopper may leave the session</li><li>No action triggered</li><li>Conversion opportunity can be lost</li></ul>", unsafe_allow_html=True)
            st.markdown("**With NextAct AI**")
            st.markdown("<ul class='clean-list'><li>Risk is flagged in-session</li><li>Likely reason is identified</li><li>Targeted action is triggered</li></ul>", unsafe_allow_html=True)

if tab2 is not None:
    with tab2:
        st.markdown('<div class="section-title">Decision Drivers</div>', unsafe_allow_html=True)
        st.markdown('<div class="section-subtitle">The strongest signals behind the intervention decision.</div>', unsafe_allow_html=True)
        top_n = st.slider("Number of decision drivers to show", 5, 15, 10)
        top_features = feature_importance.head(top_n).copy()
        st.bar_chart(top_features.set_index("Feature"))
        st.dataframe(top_features, use_container_width=True)
        st.markdown("""
            <div class="card">
                <b>Takeaway:</b> These signals explain what pushed the session toward convert, hesitate, or drop-off.
            </div>
        """, unsafe_allow_html=True)

if tab3 is not None:
    with tab3:
        st.markdown('<div class="section-title">Intervention Logic</div>', unsafe_allow_html=True)
        st.markdown('<div class="section-subtitle">How risk, reason, and action connect together.</div>', unsafe_allow_html=True)
        current_high, current_medium = get_thresholds()
        st.markdown(f"""
            <div class="card">
                <b>Risk Thresholds</b><br><br>
                • High Risk: abandonment probability ≥ {current_high:.0%}<br>
                • Medium Risk: abandonment probability between {current_medium:.0%} and {(current_high - 0.01):.0%}<br>
                • Low Risk: abandonment probability &lt; {current_medium:.0%}
            </div>
        """, unsafe_allow_html=True)

        l1, l2 = st.columns(2)
        with l1:
            st.markdown("""
                <div class="logic-card">
                    <b>Price Hesitation</b><br><br>
                    Show a cheaper alternative or better-value option.
                </div>
            """, unsafe_allow_html=True)
            st.markdown("""
                <div class="logic-card">
                    <b>Choice Overload</b><br><br>
                    Simplify the decision with a best-match recommendation.
                </div>
            """, unsafe_allow_html=True)
        with l2:
            st.markdown("""
                <div class="logic-card">
                    <b>Low Confidence</b><br><br>
                    Reinforce trust with ratings, reviews, and reassurance signals.
                </div>
            """, unsafe_allow_html=True)
            st.markdown("""
                <div class="logic-card">
                    <b>Ready to Buy</b><br><br>
                    Increase cart value with bundles, add-ons, or premium upsells.
                </div>
            """, unsafe_allow_html=True)

with tab4:
    st.markdown('<div class="section-title">Why NextAct AI Matters</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-subtitle">The core business value in one screen.</div>', unsafe_allow_html=True)
    w1, w2, w3 = st.columns(3)
    with w1:
        st.markdown("""
            <div class="card">
                <b>Problem</b><br><br>
                Many shoppers browse products but leave before checkout, causing lost conversion opportunities.
            </div>
        """, unsafe_allow_html=True)
    with w2:
        st.markdown("""
            <div class="card">
                <b>What NextAct AI changes</b><br><br>
                It predicts drop-off during the session, identifies the likely reason, and recommends an intervention in real time.
            </div>
        """, unsafe_allow_html=True)
    with w3:
        st.markdown("""
            <div class="card">
                <b>Business value</b><br><br>
                This helps e-commerce platforms recover conversions, personalize action more effectively, and improve customer experience.
            </div>
        """, unsafe_allow_html=True)

if tab5 is not None:
    with tab5:
        render_security_tab()
