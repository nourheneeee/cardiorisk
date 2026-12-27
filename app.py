"""
CardioRisk by MedData - heart-disease screening with an optimised ensemble (G5, Ensemble Learning project)

Run:   streamlit run app.py
Needs: models/heart_d1_final.joblib (created by the notebook, section 12.4)
Educational prototype only - NOT a medical device.
"""
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap
import streamlit as st

HERE = Path(__file__).resolve().parent                       # works locally and on Streamlit Cloud
MODEL_PATH = HERE / "models" / "heart_d1_final.joblib"
if not MODEL_PATH.exists():  # also accept the model next to app.py
    MODEL_PATH = HERE / "heart_d1_final.joblib"

st.set_page_config(page_title="CardioRisk · MedData", page_icon="🫀", layout="wide",
                   initial_sidebar_state="collapsed")

BLUE, DEEP, PINK, INK, MUTED = "#344EC7", "#1E2F8A", "#DB3BD0", "#1B1F3B", "#6B7280"
GOOD, WARN, BAD = "#16A34A", "#F59E0B", "#E11D48"

# ------------------------------------------------------------------ style (MedData blue & white theme)
st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:opsz,wght@12..96,500;12..96,700&family=DM+Sans:wght@400;500;700&display=swap');
html, body, [class*="css"], .stMarkdown, .stText, label, input, button, select {{ font-family: 'DM Sans', sans-serif; }}
h1, h2, h3, .brand, .big {{ font-family: 'Bricolage Grotesque', sans-serif !important; }}
.block-container {{ padding-top: 2.2rem; padding-bottom: 2rem; max-width: 1250px; }}
#MainMenu, footer, [data-testid="stToolbar"], [data-testid="stDecoration"] {{ display: none !important; }}
header[data-testid="stHeader"] {{ background: transparent; height: 0; }}
[data-testid="stAppViewContainer"] * {{ font-family: 'DM Sans', sans-serif; }}
[data-testid="stIconMaterial"] {{ font-family: 'Material Symbols Rounded' !important; }}
div[data-testid="stVerticalBlockBorderWrapper"] {{ border:1px solid #E3E7F7 !important; border-left:5px solid {BLUE} !important;
        border-radius:14px !important; background:#FFFFFF; box-shadow:0 1px 2px rgba(30,47,138,.05); }}
.cardh {{ font-family:'Bricolage Grotesque',sans-serif !important; color:{BLUE}; font-weight:700; font-size:1.08rem; margin:-.2rem 0 .1rem 0; }}
.topbar {{ display:flex; align-items:center; justify-content:space-between; border-bottom:2px solid {BLUE};
          padding-bottom:.6rem; margin-bottom:1.1rem; }}
.brand {{ font-size:2.1rem; font-weight:700; color:{BLUE}; line-height:1; }}
.brand span {{ color:{PINK}; }}
.tag {{ color:{MUTED}; font-size:.95rem; margin-top:.25rem; }}
.pill {{ display:inline-block; padding:.28rem .75rem; border-radius:999px; background:#EEF1FD; color:{BLUE};
        font-weight:600; font-size:.8rem; margin-left:.35rem; }}
.card {{ background:#FFFFFF; border:1px solid #E3E7F7; border-left:5px solid {BLUE}; border-radius:14px;
        padding:1rem 1.1rem .4rem 1.1rem; margin-bottom:.9rem; box-shadow:0 1px 2px rgba(30,47,138,.04); }}
.card h4 {{ margin:0 0 .5rem 0; color:{BLUE}; font-family:'Bricolage Grotesque',sans-serif; font-size:1.05rem; }}
.result {{ background:linear-gradient(180deg,#F5F7FF 0%,#FFFFFF 70%); border:1px solid #E3E7F7; border-radius:18px;
          padding:1.2rem 1.3rem; }}
.gauge {{ width:190px; height:190px; border-radius:50%; margin:.3rem auto .6rem auto; display:flex; align-items:center;
         justify-content:center; }}
.gauge-in {{ width:146px; height:146px; border-radius:50%; background:#fff; display:flex; flex-direction:column;
            align-items:center; justify-content:center; box-shadow: inset 0 0 0 1px #EEF1FD; }}
.gauge-val {{ font-family:'Bricolage Grotesque',sans-serif; font-size:2.6rem; font-weight:700; line-height:1; }}
.gauge-lab {{ color:{MUTED}; font-size:.8rem; margin-top:.2rem; }}
.decision {{ text-align:center; border-radius:12px; padding:.7rem; font-weight:700; font-size:1.05rem; margin:.2rem 0 .6rem 0; }}
.reason {{ display:flex; align-items:center; gap:.6rem; padding:.42rem 0; border-bottom:1px dashed #E5E7EB; font-size:.93rem; }}
.reason:last-child {{ border-bottom:none; }}
.arrow {{ width:26px; height:26px; border-radius:8px; display:flex; align-items:center; justify-content:center;
         font-weight:700; color:#fff; flex-shrink:0; }}
.bar-row {{ display:grid; grid-template-columns: 210px 1fr 62px; align-items:center; gap:.6rem; margin:.28rem 0; font-size:.86rem; }}
.bar-track {{ position:relative; height:14px; background:#F3F4F6; border-radius:7px; }}
.bar-mid {{ position:absolute; left:50%; top:-3px; bottom:-3px; width:2px; background:#9CA3AF; }}
.bar-fill {{ position:absolute; top:0; bottom:0; border-radius:7px; }}
.kpi {{ background:#fff; border:1px solid #E3E7F7; border-radius:14px; padding:.9rem 1rem; text-align:left; }}
.kpi .v {{ font-family:'Bricolage Grotesque',sans-serif; font-size:2rem; font-weight:700; color:{BLUE}; line-height:1.1; }}
.kpi .l {{ color:{MUTED}; font-size:.82rem; }}
.kpi .d {{ color:{GOOD}; font-size:.82rem; font-weight:700; }}
.note {{ color:{MUTED}; font-size:.8rem; }}
.flow {{ display:flex; gap:.5rem; align-items:center; flex-wrap:wrap; margin:.4rem 0 1rem 0; }}
.node {{ border:1.5px solid {BLUE}; border-radius:10px; padding:.45rem .7rem; color:{INK}; font-size:.85rem; background:#fff; }}
.node.main {{ background:{BLUE}; color:#fff; font-weight:700; }}
.stTabs [data-baseweb="tab"] {{ font-weight:600; font-size:1rem; }}
.stTabs [aria-selected="true"] {{ color:{BLUE} !important; }}
div.stButton > button {{ border-radius:10px; border:1.5px solid {BLUE}; color:{BLUE}; font-weight:600; background:#fff; }}
div.stButton > button:hover {{ background:{BLUE}; color:#fff; border-color:{BLUE}; }}
</style>""", unsafe_allow_html=True)


# ------------------------------------------------------------------ model
def add_features(X):
    """Same two engineered features as the notebook (section 11.2)."""
    X = X.copy()
    X["hr_reserve"] = X["max_heart_rate"] / (220 - X["age"])
    X["st_depression"] = (X["oldpeak"] > 0).astype(int)
    return X


@st.cache_resource
def load_model(path):
    return joblib.load(path)


saved = load_model(str(MODEL_PATH))
model, threshold, FEATURES = saved["model"], saved["threshold"], saved["features"]
LABELS, RANGES = saved["labels"], saved["numeric_ranges"]


def predict(A):
    return model.predict_proba(add_features(pd.DataFrame(A, columns=FEATURES)))[:, 1]


@st.cache_resource
def get_explainer():
    background = saved["background"].sample(min(30, len(saved["background"])), random_state=0)
    return shap.PermutationExplainer(predict, shap.maskers.Independent(background), seed=0)


@st.cache_data(show_spinner=False)
def explain(values):
    exp = get_explainer()(pd.DataFrame([list(values)], columns=FEATURES), max_evals=2 * len(FEATURES) * 6 + 1, silent=True)
    return exp.values[0], float(exp.base_values[0])


NAMES = {"age": "Age", "sex": "Sex", "chest_pain_type": "Chest pain type", "resting_bp": "Resting blood pressure",
         "cholesterol": "Cholesterol", "fasting_blood_sugar": "Fasting blood sugar", "resting_ecg": "Resting ECG",
         "max_heart_rate": "Max heart rate", "exercise_angina": "Exercise angina", "oldpeak": "ST depression (oldpeak)",
         "st_slope": "ST slope"}
UNITS = {"age": "years", "resting_bp": "mmHg", "cholesterol": "mg/dl", "max_heart_rate": "bpm", "oldpeak": "mm"}
EXAMPLES = {
    "🟢 Low-risk example": {"age": 38, "sex": 0, "chest_pain_type": 2, "resting_bp": 120, "cholesterol": 210,
                            "fasting_blood_sugar": 0, "resting_ecg": 0, "max_heart_rate": 172, "exercise_angina": 0,
                            "oldpeak": 0.0, "st_slope": 1},
    "🔴 High-risk example": {"age": 63, "sex": 1, "chest_pain_type": 4, "resting_bp": 145, "cholesterol": 280,
                             "fasting_blood_sugar": 1, "resting_ecg": 1, "max_heart_rate": 108, "exercise_angina": 1,
                             "oldpeak": 2.3, "st_slope": 2},
}


def set_patient(p, truth=None):
    for f in FEATURES:
        v = p[f]
        if f == "cholesterol":
            st.session_state["chol_na"] = bool(pd.isna(v))
            v = RANGES[f][2] if pd.isna(v) else v
        st.session_state[f] = int(v) if f in LABELS else float(v)
    st.session_state["truth"] = truth


if "age" not in st.session_state:
    set_patient(EXAMPLES["🟢 Low-risk example"])


def pretty(f, v):
    if f in LABELS:
        return LABELS[f].get(int(v), v)
    if pd.isna(v):
        return "not measured"
    return f"{v:g} {UNITS.get(f, '')}".strip()


# ------------------------------------------------------------------ header
st.markdown(f"""<div class="topbar"><div><div class="brand">Cardio<span>Risk</span></div>
<div class="tag">Heart-disease screening in seconds · an optimised ensemble you can understand</div></div>
<div><span class="pill">MedData · Esprit</span><span class="pill">Ensemble learning</span><span class="pill">Explainable AI</span></div></div>""",
            unsafe_allow_html=True)

tab_screen, tab_model, tab_about = st.tabs(["🩺  Screening", "📊  Model & evidence", "ℹ️  About"])

# ================================================================== TAB 1 - screening
with tab_screen:
    b1, b2, b3, b4 = st.columns([1, 1, 1.25, 2.2])
    if b1.button("🟢 Low-risk example", use_container_width=True):
        set_patient(EXAMPLES["🟢 Low-risk example"])
    if b2.button("🔴 High-risk example", use_container_width=True):
        set_patient(EXAMPLES["🔴 High-risk example"])
    if b3.button("🎲 Real test patient", use_container_width=True, help="A patient the model never saw during training"):
        cases = saved.get("test_cases")
        if cases is not None:
            row = cases.sample(1, random_state=np.random.randint(1_000_000)).iloc[0]
            set_patient(row, truth=int(row["target"]))
    b4.markdown('<div class="note" style="padding-top:.55rem">Load an example, or type the patient\'s values below – the result updates instantly.</div>',
                unsafe_allow_html=True)

    left, right = st.columns([1.55, 1], gap="large")
    with left:
        c1, c2 = st.columns(2)
        with c1:
            box = st.container(border=True)
            box.markdown('<div class="cardh">👤 Patient</div>', unsafe_allow_html=True)
            box.number_input("Age (years)", 20.0, 90.0, key="age", step=1.0, format="%.0f")
            box.selectbox("Sex", list(LABELS["sex"]), key="sex", format_func=LABELS["sex"].get)
            box = st.container(border=True)
            box.markdown('<div class="cardh">🩸 Vitals & lab</div>', unsafe_allow_html=True)
            box.number_input("Resting blood pressure (mmHg)", 0.0, 250.0, key="resting_bp", step=1.0, format="%.0f")
            box.checkbox("Cholesterol not measured", key="chol_na")
            box.number_input("Cholesterol (mg/dl)", 50.0, 650.0, key="cholesterol", step=1.0, format="%.0f",
                            disabled=st.session_state["chol_na"])
            box.selectbox("Fasting blood sugar", list(LABELS["fasting_blood_sugar"]), key="fasting_blood_sugar",
                         format_func=LABELS["fasting_blood_sugar"].get)
        with c2:
            box = st.container(border=True)
            box.markdown('<div class="cardh">💬 Symptoms</div>', unsafe_allow_html=True)
            box.selectbox("Chest pain type", list(LABELS["chest_pain_type"]), key="chest_pain_type",
                         format_func=LABELS["chest_pain_type"].get)
            box.selectbox("Angina during exercise", list(LABELS["exercise_angina"]), key="exercise_angina",
                         format_func=LABELS["exercise_angina"].get)
            box = st.container(border=True)
            box.markdown('<div class="cardh">📈 ECG & stress test</div>', unsafe_allow_html=True)
            box.selectbox("Resting ECG", list(LABELS["resting_ecg"]), key="resting_ecg", format_func=LABELS["resting_ecg"].get)
            box.number_input("Max heart rate (bpm)", 50.0, 220.0, key="max_heart_rate", step=1.0, format="%.0f")
            box.number_input("ST depression – oldpeak (mm)", -3.0, 7.0, key="oldpeak", step=0.1, format="%.1f")
            box.selectbox("ST slope", list(LABELS["st_slope"]), key="st_slope", format_func=LABELS["st_slope"].get)

    patient = {f: st.session_state[f] for f in FEATURES}
    if st.session_state["chol_na"]:
        patient["cholesterol"] = np.nan
    X = pd.DataFrame([patient])[FEATURES].astype(float)
    risk = float(predict(X.values)[0])
    refer = risk >= threshold
    colour = BAD if refer else (WARN if risk >= threshold * 0.6 else GOOD)
    sv, base = explain(tuple(X.iloc[0].tolist()))
    order = np.argsort(-np.abs(sv))

    with right, st.container(border=True):
        st.markdown(f"""<div class="gauge" style="background:conic-gradient({colour} {risk*360:.1f}deg, #EEF1FD 0deg);">
            <div class="gauge-in"><div class="gauge-val" style="color:{colour}">{risk:.0%}</div>
            <div class="gauge-lab">risk of heart disease</div></div></div>""", unsafe_allow_html=True)
        if refer:
            st.markdown(f'<div class="decision" style="background:#FFE4E9;color:{BAD}">⚠️ Refer to a cardiologist</div>', unsafe_allow_html=True)
        else:
            st.markdown(f'<div class="decision" style="background:#DCFCE7;color:{GOOD}">✅ Low risk – routine follow-up</div>', unsafe_allow_html=True)
        st.markdown(f'<div class="note" style="text-align:center">Screening threshold {threshold:.0%} · chosen to miss as few sick patients as possible</div>',
                    unsafe_allow_html=True)
        if st.session_state.get("truth") is not None:
            truth = st.session_state["truth"]
            ok = (truth == 1) == refer
            st.markdown(f'<div class="note" style="text-align:center;margin-top:.4rem">Real test patient – true diagnosis: '
                        f'<b>{"heart disease" if truth else "healthy"}</b> · model {"✔ correct" if ok else "✘ wrong"}</div>',
                        unsafe_allow_html=True)
        st.markdown("<h4 style='margin:1rem 0 .3rem 0;color:%s'>Main reasons</h4>" % BLUE, unsafe_allow_html=True)
        html = ""
        for i in order[:4]:
            f, v = FEATURES[i], sv[i]
            up = v > 0
            html += (f'<div class="reason"><div class="arrow" style="background:{BAD if up else GOOD}">{"↑" if up else "↓"}</div>'
                     f'<div><b>{NAMES[f]}</b>: {pretty(f, patient[f])}<br><span class="note">{"raises" if up else "lowers"} the risk by '
                     f'{abs(v)*100:.0f} points</span></div></div>')
        st.markdown(html, unsafe_allow_html=True)

    st.markdown(f"<h3 style='color:{BLUE};margin-top:1.2rem'>Why this risk? – contribution of each measurement (SHAP)</h3>",
                unsafe_allow_html=True)
    st.markdown(f'<div class="note">Average patient: {base:.0%} → this patient: {risk:.0%}. Red bars push the risk up, green bars push it down.</div>',
                unsafe_allow_html=True)
    scale = max(np.abs(sv).max(), 0.05)
    rows = ""
    for i in order:
        f, v = FEATURES[i], sv[i]
        w = abs(v) / scale * 50
        side = f"left:50%;width:{w:.1f}%;background:{BAD}" if v > 0 else f"left:{50-w:.1f}%;width:{w:.1f}%;background:{GOOD}"
        rows += (f'<div class="bar-row"><div>{NAMES[f]} <span class="note">({pretty(f, patient[f])})</span></div>'
                 f'<div class="bar-track"><div class="bar-mid"></div><div class="bar-fill" style="{side}"></div></div>'
                 f'<div style="text-align:right;color:{BAD if v > 0 else GOOD};font-weight:700">{v*100:+.0f}</div></div>')
    st.markdown(rows, unsafe_allow_html=True)

    report = "\n".join([f"CardioRisk report – {datetime.now():%Y-%m-%d %H:%M}", "",
                        *[f"{NAMES[f]}: {pretty(f, patient[f])}" for f in FEATURES], "",
                        f"Predicted risk: {risk:.1%} (screening threshold {threshold:.0%})",
                        f"Decision: {'REFER to a cardiologist' if refer else 'Low risk - routine follow-up'}", "",
                        "Main reasons:", *[f"- {NAMES[FEATURES[i]]}: {'+' if sv[i] > 0 else ''}{sv[i]*100:.0f} points" for i in order[:5]],
                        "", "Educational prototype (Esprit, G5 MedData) - not a medical device."])
    st.download_button("⬇️ Download the patient report", report, file_name="cardiorisk_report.txt")

# ================================================================== TAB 2 - model & evidence
with tab_model:
    m = saved.get("test_metrics", {})
    k1, k2, k3, k4 = st.columns(4)
    cv, base_cv = saved.get("cv_auc"), saved.get("baseline_cv_auc")
    k1.markdown(f'<div class="kpi"><div class="l">Cross-validated AUC (D1, 15 folds)</div><div class="v">{cv:.3f}</div>'
                f'<div class="d">+{(cv-base_cv):.3f} vs baseline ({base_cv:.3f})</div></div>', unsafe_allow_html=True)
    k2.markdown(f'<div class="kpi"><div class="l">AUC on 184 new patients</div><div class="v">{saved.get("test_auc", 0):.3f}</div>'
                f'<div class="l">never seen in training</div></div>', unsafe_allow_html=True)
    k3.markdown(f'<div class="kpi"><div class="l">Sensitivity (sick patients found)</div><div class="v">{m.get("sensitivity (recall)", 0):.0%}</div>'
                f'<div class="l">{int(m.get("missed sick patients (FN)", 0))} missed of 102</div></div>', unsafe_allow_html=True)
    k4.markdown(f'<div class="kpi"><div class="l">Specificity (healthy recognised)</div><div class="v">{m.get("specificity", 0):.0%}</div>'
                f'<div class="l">{int(m.get("false alarms (FP)", 0))} false alarms of 82</div></div>', unsafe_allow_html=True)

    st.markdown(f"<h3 style='color:{BLUE};margin-top:1.3rem'>How the model works – optimised soft-voting ensemble</h3>", unsafe_allow_html=True)
    st.markdown("""<div class="flow"><div class="node">11 measurements</div>→<div class="node">+ 2 clinical features</div>→
        <div class="node">Logistic regression</div><div class="node">CatBoost</div><div class="node">Random forest</div>
        <div class="node">Extra trees</div>→<div class="node main">Average of the 4 risks</div>→<div class="node">Risk + SHAP reasons</div></div>""",
                unsafe_allow_html=True)
    st.markdown("Four different models – one linear model, one boosting ensemble (CatBoost) and two bagging ensembles (random forest, "
                "extra trees) – each estimate the risk, and the app averages their four probabilities (**soft voting**). "
                "They make different errors, so together they beat every single model: better than the logistic-regression "
                "baseline on 14 of 15 cross-validation folds (p = 0.023).")
    lb = saved.get("leaderboard")
    if lb:
        st.markdown(f"<h3 style='color:{BLUE};margin-top:1rem'>Leaderboard – mean AUC over the 3 heart-disease datasets</h3>", unsafe_allow_html=True)
        lo, hi = 0.75, 0.90
        rows = ""
        for name, v in sorted(lb.items(), key=lambda kv: -kv[1]):
            col = PINK if name.startswith("Optimised") else ("#9CA3AF" if name == "Logistic Regression" else BLUE)
            tag = " (baseline)" if name == "Logistic Regression" else ""
            w = max(0, min(1, (v - lo) / (hi - lo))) * 100
            rows += (f'<div class="bar-row" style="grid-template-columns:240px 1fr 62px"><div style="font-weight:{700 if col != BLUE else 400}">{name}{tag}</div>'
                     f'<div class="bar-track"><div class="bar-fill" style="left:0;width:{w:.1f}%;background:{col}"></div></div>'
                     f'<div style="text-align:right;font-weight:700;color:{col}">{v:.3f}</div></div>')
        st.markdown(rows, unsafe_allow_html=True)
        st.markdown(f'<div class="note">Pink: our optimised ensembles · grey: the logistic-regression baseline · blue: the 15 ensemble variants of the article (scale {lo}–{hi}).</div>',
                    unsafe_allow_html=True)
    st.markdown('<div class="note">16 ensemble alternatives of Mahajan et al. (2024) tested with 15-fold cross-validation, Friedman + Nemenyi tests, '
                'then the 4 strongest models optimised on AUC and combined by soft voting.</div>', unsafe_allow_html=True)

# ================================================================== TAB 3 - about
with tab_about:
    a1, a2 = st.columns([1.3, 1], gap="large")
    with a1:
        st.markdown(f"<h3 style='color:{BLUE}'>Why CardioRisk?</h3>", unsafe_allow_html=True)
        st.markdown("""Heart disease is the **first cause of death in the world** (17.9 million deaths a year).
Before costly tests (stress test, angiography), doctors must decide quickly **who needs them**.

**CardioRisk** gives a first risk estimate from **11 routine measurements**, in seconds and at no extra cost:
* a **risk** and a clear **decision**, with a threshold set to miss as few sick patients as possible;
* the **reasons** behind each risk (explainable AI), so the doctor can check them;
* it **supports** the doctor – it never replaces the clinical decision.""")
        st.markdown(f"<h3 style='color:{BLUE}'>How to use it</h3>", unsafe_allow_html=True)
        st.markdown("1. Enter the patient's measurements (or load an example).\n2. Read the risk and the decision.\n"
                    "3. Check the main reasons, then download the report for the patient file.")
    with a2:
        st.markdown(f"<h3 style='color:{BLUE}'>Team MedData – G5</h3>", unsafe_allow_html=True)
        st.markdown("Dhaker Nourhene · Trabelsi Mouhamed Yessine · Chekir Neyrouz · Belhaj Omar · Khalfaoui Siwar  \n"
                    "Esprit School of Engineering – Advanced Machine Learning")
        st.markdown("**Reference:** Mahajan P. et al. (2024). *A comparative evaluation of machine learning ensemble approaches "
                    "for disease prediction using multiple datasets.* Health and Technology 14, 597–613.")
        st.markdown("**Data:** Heart Failure Prediction dataset (918 patients, 5 hospitals: Cleveland, Hungary, Switzerland, Long Beach, Stalog).")
        st.warning("Educational prototype – not a medical device. It must not be used to diagnose real patients.")
