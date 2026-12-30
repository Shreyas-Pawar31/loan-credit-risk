import joblib, pandas as pd, streamlit as st
from pathlib import Path
st.set_page_config(page_title="Credit Risk System", layout="wide")
if not Path("outputs/model.joblib").exists(): st.error("Run `python train.py` first."); st.stop()
b = joblib.load("outputs/model.joblib"); thr = b["threshold"]
raw = pd.read_csv("data/german_credit.csv")
cols = b["num"] + b["cat"]

def score(d):
    d = d.copy(); d["monthly_burden"] = d.amount / d.duration
    p = b["model"].predict_proba(d[cols])[:,1]
    d["default_probability"] = p.round(3)
    d["risk_band"] = ["Low" if x < thr else "Medium" if x < .5 else "High" for x in p]
    d["decision"] = d.risk_band.map({"Low":"Eligible", "Medium":"Manual review", "High":"Not eligible"})
    return d

st.title("Loan Eligibility and Credit Risk Prediction")
t1, t2, t3, t4 = st.tabs(["Check an applicant", "Batch upload", "Insights", "Model performance"])
with t1:
    vals, area = {}, st.columns(3)
    inputs = [c for c in cols if c != "monthly_burden"]
    for i, c in enumerate(inputs):
        box, label = area[i % 3], c.replace("_", " ").title()
        if c in b["num"]: vals[c] = box.number_input(label, int(raw[c].min()), int(raw[c].max()), int(raw[c].median()))
        else: vals[c] = box.selectbox(label, sorted(raw[c].unique()))
    st.caption("Amounts are in Deutsche Mark, as in the source data.")
    if st.button("Predict", type="primary"):
        r = score(pd.DataFrame([vals])).iloc[0]
        a, c2, c3 = st.columns(3)
        a.metric("Default probability", f"{r.default_probability:.0%}"); c2.metric("Risk band", r.risk_band); c3.metric("Decision", r.decision)
        tips = []
        if r.duration > 24: tips.append("Consider a shorter loan term.")
        if r.amount > raw.amount.quantile(.75): tips.append("Consider a smaller loan amount.")
        if r.status in ("... < 0 DM", "... < 100 DM", "0 <= ... < 200 DM"): tips.append("Verify account cash flow before approval.")
        if r.risk_band != "Low":
            for tip in tips or ["Ask for a guarantor or more documents."]: st.info(tip)
with t2:
    st.download_button("Sample input CSV", raw.head(20).to_csv(index=False), "sample.csv")
    f = st.file_uploader("Upload applicants (CSV)", type="csv")
    if f:
        d = pd.read_csv(f); missing = [c for c in cols if c != "monthly_burden" and c not in d]
        if missing: st.error(f"Missing columns: {', '.join(missing)}")
        else:
            s = score(d); st.bar_chart(s.decision.value_counts()); st.dataframe(s)
            st.download_button("Download report", s.to_csv(index=False), "credit_report.csv")
with t3:
    for n in ["class_balance","bad_rate_status","boxplots","correlation","segments"]: st.image(f"outputs/{n}.png")
    for n, title in [("tests","Hypothesis tests"),("segments","Customer segments"),("rules","Association rules")]:
        st.subheader(title); st.dataframe(pd.read_csv(f"outputs/{n}.csv"))
with t4:
    st.dataframe(pd.read_csv("outputs/model_comparison.csv"))
    st.image("outputs/roc.png"); st.image("outputs/confusion.png")
