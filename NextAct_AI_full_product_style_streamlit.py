from pathlib import Path
import textwrap

import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

APP_TITLE = "NextAct AI"
APP_SUBTITLE = "Predict • Explain • Intervene"

BASE_DIR = Path(__file__).resolve().parent
EXCEL_PATH = BASE_DIR / "online_shoppers_preprocessed.xlsx"

TARGET_COL = "Revenue"
TEST_SIZE = 0.20
RANDOM_STATE = 42

HIGH_RISK_THRESHOLD = 0.70
MEDIUM_RISK_THRESHOLD = 0.40

st.set_page_config(page_title="NextAct AI Dashboard", page_icon="🛒", layout="wide")

st.markdown("""
<style>
.main { padding-top: 1rem; background: #F8FAFC; }
.hero-wrap { padding: 1.5rem 1.6rem; border-radius: 22px; background: linear-gradient(135deg, #0F62FE 0%, #3B82F6 100%); color: white; margin-bottom: 1rem; box-shadow: 0 8px 24px rgba(15, 98, 254, 0.18); }
.hero-title { font-size: 2.2rem; font-weight: 800; margin-bottom: 0.35rem; }
.hero-subtitle { font-size: 1rem; opacity: 0.95; margin-bottom: 0.65rem; }
.hero-body { font-size: 0.98rem; opacity: 0.92; max-width: 820px; }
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
.risk-box { border-radius: 18px; padding: 1rem 1.05rem; border: 1px solid #E5E7EB; background: white; box-shadow: 0 2px 10px rgba(17, 24, 39, 0.05); }
.risk-high { color: #DC2626; font-size: 1.7rem; font-weight: 800; }
.risk-medium { color: #F59E0B; font-size: 1.7rem; font-weight: 800; }
.risk-low { color: #16A34A; font-size: 1.7rem; font-weight: 800; }
.snapshot-card { background: white; border: 1px solid #E5E7EB; border-radius: 16px; padding: 0.85rem 0.95rem; text-align: center; box-shadow: 0 2px 8px rgba(17, 24, 39, 0.04); }
.snapshot-label { color: #6B7280; font-size: 0.8rem; margin-bottom: 0.2rem; }
.snapshot-value { color: #111827; font-size: 1.15rem; font-weight: 800; }
.compare-box-left { background: #FEF2F2; border: 1px solid #FECACA; border-radius: 16px; padding: 1rem; }
.compare-box-right { background: #EFF6FF; border: 1px solid #BFDBFE; border-radius: 16px; padding: 1rem; }
.action-box { background: linear-gradient(180deg, #FFFFFF 0%, #F9FAFB 100%); border: 1px solid #E5E7EB; border-radius: 18px; padding: 1rem 1.05rem; box-shadow: 0 2px 10px rgba(17, 24, 39, 0.05); }
.impact-box { background: #EFF6FF; border-left: 5px solid #0F62FE; border-radius: 12px; padding: 0.9rem 1rem; margin-top: 0.75rem; margin-bottom: 1rem; }
.logic-card { background: white; border: 1px solid #E5E7EB; border-radius: 16px; padding: 0.95rem 1rem; box-shadow: 0 2px 8px rgba(17, 24, 39, 0.04); min-height: 150px; }
</style>
""", unsafe_allow_html=True)

@st.cache_data
def load_data():
    if not EXCEL_PATH.exists():
        st.error(f"Excel file not found: {EXCEL_PATH}")
        st.stop()
    try:
        model_df = pd.read_excel(EXCEL_PATH, sheet_name="Model Ready Full")
    except Exception as e:
        st.error(f"Could not load 'Model Ready Full' sheet: {e}")
        st.stop()
    cleaned_df = None
    try:
        cleaned_df = pd.read_excel(EXCEL_PATH, sheet_name="Cleaned Full")
    except Exception:
        cleaned_df = None
    return model_df, cleaned_df

@st.cache_resource
def train_model(df: pd.DataFrame):
    X = df.drop(columns=[TARGET_COL])
    y = df[TARGET_COL]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )
    model = RandomForestClassifier(
        n_estimators=200,
        random_state=RANDOM_STATE,
        class_weight="balanced",
        n_jobs=-1,
    )
    model.fit(X_train, y_train)
    accuracy = model.score(X_test, y_test)
    feature_importance = (
        pd.DataFrame({"Feature": X.columns, "Importance": model.feature_importances_})
        .sort_values("Importance", ascending=False)
        .reset_index(drop=True)
    )
    return model, X, y, X_test.reset_index(drop=True), y_test.reset_index(drop=True), accuracy, feature_importance

def risk_level(abandonment_probability: float) -> str:
    if abandonment_probability >= HIGH_RISK_THRESHOLD:
        return "High"
    if abandonment_probability >= MEDIUM_RISK_THRESHOLD:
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

def create_input_df_from_sidebar(columns: list[str]):
    data = build_manual_input_template(columns)
    st.sidebar.markdown("## Configure session")
    scenario = st.sidebar.selectbox(
        "Quick demo scenario",
        ["Custom input", "High-Risk shopper", "Medium-Risk shopper", "Low-Risk shopper"],
    )
    preset_values = {
        "High-Risk shopper": {
            "Administrative": 1, "Administrative_Duration": 8.0, "Informational": 0, "Informational_Duration": 3.0,
            "ProductRelated": 8, "ProductRelated_Duration": 35.0, "BounceRates": 0.12, "ExitRates": 0.22,
            "PageValues": 2.0, "SpecialDay": 0.0, "OperatingSystems": 2, "Browser": 2, "Region": 1, "TrafficType": 2, "Weekend": 0,
        },
        "Medium-Risk shopper": {
            "Administrative": 2, "Administrative_Duration": 15.0, "Informational": 1, "Informational_Duration": 8.0,
            "ProductRelated": 22, "ProductRelated_Duration": 300.0, "BounceRates": 0.02, "ExitRates": 0.08,
            "PageValues": 12.0, "SpecialDay": 0.0, "OperatingSystems": 2, "Browser": 2, "Region": 1, "TrafficType": 2, "Weekend": 0,
        },
        "Low-Risk shopper": {
            "Administrative": 3, "Administrative_Duration": 25.0, "Informational": 2, "Informational_Duration": 20.0,
            "ProductRelated": 32, "ProductRelated_Duration": 620.0, "BounceRates": 0.01, "ExitRates": 0.04,
            "PageValues": 24.0, "SpecialDay": 0.0, "OperatingSystems": 2, "Browser": 2, "Region": 1, "TrafficType": 2, "Weekend": 0,
        },
    }
    numeric_defaults = preset_values.get(
        scenario,
        {
            "Administrative": 2, "Administrative_Duration": 20.0, "Informational": 1, "Informational_Duration": 10.0,
            "ProductRelated": 20, "ProductRelated_Duration": 300.0, "BounceRates": 0.02, "ExitRates": 0.05,
            "PageValues": 8.0, "SpecialDay": 0.0, "OperatingSystems": 2, "Browser": 2, "Region": 1, "TrafficType": 2, "Weekend": 0,
        },
    )
    for col, default in numeric_defaults.items():
        if col in data:
            if col in ["Administrative", "Informational", "ProductRelated", "OperatingSystems", "Browser", "Region", "TrafficType", "Weekend"]:
                data[col] = st.sidebar.number_input(col, min_value=0, value=int(default), step=1)
            else:
                data[col] = st.sidebar.number_input(col, min_value=0.0, value=float(default), step=0.01)
    month_columns = [c for c in columns if c.startswith("Month_")]
    if month_columns:
        month_options = [c.replace("Month_", "") for c in month_columns]
        selected_month = st.sidebar.selectbox("Month", options=month_options, index=0)
        for c in month_columns:
            data[c] = 1 if c == f"Month_{selected_month}" else 0
    vt_columns = [c for c in columns if c.startswith("VisitorType_")]
    if vt_columns:
        vt_options = [c.replace("VisitorType_", "") for c in vt_columns]
        default_idx = 0
        if "High-Risk" in scenario and "New_Visitor" in vt_options:
            default_idx = vt_options.index("New_Visitor")
        elif ("Medium-Risk" in scenario or "Low-Risk" in scenario) and "Returning_Visitor" in vt_options:
            default_idx = vt_options.index("Returning_Visitor")
        selected_visitor_type = st.sidebar.selectbox("Visitor Type", options=vt_options, index=default_idx)
        for c in vt_columns:
            data[c] = 1 if c == f"VisitorType_{selected_visitor_type}" else 0
    return pd.DataFrame([data]), scenario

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

def scenario_display_card(title: str, desc: str, tag_html: str):
    st.markdown(f"""
        <div class="scenario-card">
            <div class="scenario-title">{title}</div>
            <div class="scenario-desc">{desc}</div>
            {tag_html}
        </div>
        """, unsafe_allow_html=True)

df, cleaned_df = load_data()
model, X, y, X_test, y_test, accuracy, feature_importance = train_model(df)

tab1, tab2, tab3, tab4 = st.tabs(["Live Demo", "Decision Drivers", "Intervention Logic", "Why It Matters"])

with tab1:
    st.markdown(f"""
        <div class="hero-wrap">
            <div class="hero-title">{APP_TITLE}</div>
            <div class="hero-subtitle">AI Intervention Engine for Smart E-Commerce</div>
            <div class="hero-body">
                NextAct AI helps e-commerce teams detect at-risk shoppers, infer the likely reason behind drop-off,
                and trigger the next best action before conversion is lost.
            </div>
        </div>
        """, unsafe_allow_html=True)

    k1, k2, k3 = st.columns(3)
    with k1:
        metric_card("Rows Trained", f"{len(df):,}")
    with k2:
        metric_card("Model Accuracy", f"{accuracy:.2%}")
    with k3:
        metric_card("Purchase Rate", f"{y.mean():.2%}")

    st.markdown("""
        <div class="impact-box">
        NextAct AI turns shopper behavior into real-time intervention decisions by predicting drop-off risk,
        identifying the likely reason behind hesitation, and recommending the most suitable action before conversion is lost.
        </div>
        """, unsafe_allow_html=True)

    st.markdown('<div class="section-title">Choose a Shopper Scenario</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-subtitle">See how NextAct AI adapts its intervention strategy across different shopper behaviors.</div>', unsafe_allow_html=True)

    s1, s2, s3 = st.columns(3)
    with s1:
        scenario_display_card("Price-Hesitant Explorer", "Shows weaker purchase value and stronger drop-off behavior.", '<span class="tag tag-high">High Risk</span><span class="tag">Price Hesitation</span>')
    with s2:
        scenario_display_card("Highly Engaged Comparer", "Shows strong browsing activity but may be stuck in decision overload.", '<span class="tag tag-medium">Medium Risk</span><span class="tag">Choice Overload</span>')
    with s3:
        scenario_display_card("Ready-to-Buy Shopper", "Shows healthy purchase intent and is close to conversion.", '<span class="tag tag-low">Low Risk</span><span class="tag">High Intent</span>')

    scenario_mode = st.radio("Run demo using:", ["Use Real Shopper Scenario", "Simulate Live Intervention"], horizontal=True)

    scenario_label = "Live sample from test data"
    if scenario_mode == "Use Real Shopper Scenario":
        row_index = st.slider("Choose sample session", 0, len(X_test) - 1, 0)
        input_df = X_test.iloc[[row_index]].copy().reset_index(drop=True)
        actual_purchase = int(y_test.iloc[row_index])
    else:
        input_df, scenario_label = create_input_df_from_sidebar(X.columns.tolist())
        actual_purchase = None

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

    st.markdown('<div class="section-title">Shopper Session Snapshot</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-subtitle">These key behavioral signals drive the intervention decision.</div>', unsafe_allow_html=True)

    visitor_type = "Unknown"
    vt_cols = [c for c in input_df.columns if c.startswith("VisitorType_")]
    for c in vt_cols:
        if int(input_df.iloc[0][c]) == 1:
            visitor_type = c.replace("VisitorType_", "").replace("_", " ")
            break

    c1, c2, c3, c4, c5, c6 = st.columns(6)
    with c1:
        snapshot_card("Product Views", f"{int(input_df.iloc[0].get('ProductRelated', 0))}")
    with c2:
        snapshot_card("Engagement Time", f"{int(input_df.iloc[0].get('ProductRelated_Duration', 0))} sec")
    with c3:
        snapshot_card("Exit Rate", f"{float(input_df.iloc[0].get('ExitRates', 0)):.2f}")
    with c4:
        snapshot_card("Bounce Rate", f"{float(input_df.iloc[0].get('BounceRates', 0)):.2f}")
    with c5:
        snapshot_card("Page Value", f"{float(input_df.iloc[0].get('PageValues', 0)):.2f}")
    with c6:
        snapshot_card("Visitor Type", visitor_type)

    st.markdown('<div class="section-title">Live Intervention Decision</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-subtitle">NextAct AI transforms session behavior into an explainable recovery strategy.</div>', unsafe_allow_html=True)

    left, right = st.columns(2)
    with left:
        st.markdown('<div class="risk-box">', unsafe_allow_html=True)
        st.markdown('<div class="metric-label">Predicted Risk Level</div>', unsafe_allow_html=True)
        st.markdown(f'<div class="{risk_css_class(risk)}">{risk}</div>', unsafe_allow_html=True)
        st.metric("Abandonment Probability", f"{abandonment_probability:.1%}")
        st.metric("Purchase Probability", f"{purchase_probability:.1%}")
        st.markdown(f"**Shopper Persona:** {persona}")
        st.markdown(f"**Recommended Intervention:** {message}")
        st.markdown("</div>", unsafe_allow_html=True)

        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown("### Likely Drop-Off Reason")
        st.write(reason)
        st.markdown("### Why this decision was made")
        st.write(explanation)
        if actual_purchase is not None:
            st.caption(f"Actual Dataset Outcome: {'Purchase' if actual_purchase == 1 else 'No Purchase'}")
        st.markdown("</div>", unsafe_allow_html=True)

    with right:
        st.markdown('<div class="action-box">', unsafe_allow_html=True)
        st.markdown("### Recommended Recovery Strategy")
        st.success(action)
        st.markdown("### Expected Conversion Impact")
        st.write(impact_copy)
        st.markdown("</div>", unsafe_allow_html=True)

        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown("### Suggested Next Best Action")
        st.markdown(f"""
            **Strategy Type:** {reason}  
            **Execution Trigger:** {risk}-risk shopper detected  
            **Action Goal:** Reduce hesitation and improve conversion outcome  
            """)
        st.button("View Intervention Strategy", disabled=True)
        st.markdown("</div>", unsafe_allow_html=True)

    st.markdown('<div class="section-title">Without vs With NextAct AI</div>', unsafe_allow_html=True)
    b1, b2 = st.columns(2)
    with b1:
        st.markdown("""
            <div class="compare-box-left">
                <h4>Without Intervention</h4>
                <ul>
                    <li>Shopper likely exits session</li>
                    <li>No targeted action triggered</li>
                    <li>Conversion opportunity may be lost</li>
                </ul>
            </div>
            """, unsafe_allow_html=True)

    with b2:
        st.markdown("""
            <div class="compare-box-right">
                <h4>With NextAct AI</h4>
                <ul>
                    <li>Drop-off risk identified in-session</li>
                    <li>Likely reason inferred</li>
                    <li>Targeted intervention triggered</li>
                </ul>
            </div>
            """, unsafe_allow_html=True)

with tab2:
    st.markdown('<div class="section-title">Decision Drivers</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-subtitle">These signals most influence NextAct AI’s intervention decisions.</div>', unsafe_allow_html=True)
    top_n = st.slider("Number of decision drivers to show", 5, 15, 10)
    top_features = feature_importance.head(top_n).copy()
    st.bar_chart(top_features.set_index("Feature"))
    st.dataframe(top_features, use_container_width=True)
    st.markdown("""
        <div class="card">
            <b>Interpretation:</b> These features help explain why a shopper is likely to convert, hesitate,
            or drop off, making the intervention more transparent and actionable.
        </div>
        """, unsafe_allow_html=True)

with tab3:
    st.markdown('<div class="section-title">Intervention Logic</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-subtitle">How risk, drop-off reason, and recommended action connect together.</div>', unsafe_allow_html=True)
    st.markdown("""
        <div class="card">
            <b>Risk Thresholds</b><br><br>
            • High Risk: abandonment probability ≥ 70%<br>
            • Medium Risk: abandonment probability between 40% and 69%<br>
            • Low Risk: abandonment probability &lt; 40%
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
    st.markdown('<div class="section-subtitle">.</div>', unsafe_allow_html=True)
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
