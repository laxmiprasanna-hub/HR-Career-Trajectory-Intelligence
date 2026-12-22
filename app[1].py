import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

st.set_page_config(page_title="Career Trajectory Intelligence", page_icon="📊", layout="wide")
st.title("📊 Career Trajectory Intelligence")
st.caption("HR analytics demonstration dashboard | Sample data is synthetic and for demonstration only.")

@st.cache_data
def load_default():
    return pd.read_csv("HR_Analytics_Sample_Dataset.csv")

uploaded = st.sidebar.file_uploader("Upload your employee CSV (optional)", type=["csv"])
try:
    df = pd.read_csv(uploaded) if uploaded is not None else load_default()
except Exception as e:
    st.error(f"Could not read the dataset: {e}")
    st.stop()

required = ["Employee_ID","Department","Job_Role","Monthly_Salary_INR","Total_Experience_Years",
            "Years_at_Company","Job_Satisfaction_1_to_5","Work_Life_Balance_1_to_5",
            "Performance_Rating_1_to_5","Training_Hours_Annual","Overtime",
            "Absenteeism_Days_Annual","Attrition"]
missing = [c for c in required if c not in df.columns]
if missing:
    st.error("Missing required columns: " + ", ".join(missing))
    st.stop()

st.sidebar.header("Dashboard filters")
dept_options = ["All"] + sorted(df["Department"].dropna().astype(str).unique().tolist())
dept = st.sidebar.selectbox("Department", dept_options)
role_options = ["All"] + sorted(df["Job_Role"].dropna().astype(str).unique().tolist())
role = st.sidebar.selectbox("Job role", role_options)
view = df.copy()
if dept != "All": view = view[view["Department"] == dept]
if role != "All": view = view[view["Job_Role"] == role]
if view.empty:
    st.warning("No employees match the selected filters.")
    st.stop()

total = len(view)
attrition_rate = (view["Attrition"].astype(str).str.lower().eq("yes").mean() * 100)
avg_tenure = view["Years_at_Company"].mean()
avg_sat = view["Job_Satisfaction_1_to_5"].mean()
c1,c2,c3,c4 = st.columns(4)
c1.metric("Employees", f"{total:,}")
c2.metric("Sample attrition rate", f"{attrition_rate:.1f}%")
c3.metric("Average tenure", f"{avg_tenure:.1f} years")
c4.metric("Average satisfaction", f"{avg_sat:.2f}/5")

st.subheader("Employee and attrition overview")
left,right = st.columns(2)
with left:
    counts = view["Department"].value_counts().rename_axis("Department").reset_index(name="Employees")
    st.plotly_chart(px.bar(counts, x="Department", y="Employees", title="Employees by department"), use_container_width=True)
with right:
    attr = view.groupby("Department")["Attrition"].apply(lambda s: (s.astype(str).str.lower()=="yes").mean()*100).reset_index(name="Attrition rate (%)")
    st.plotly_chart(px.bar(attr, x="Department", y="Attrition rate (%)", title="Attrition rate by department"), use_container_width=True)

st.subheader("Career development signals")
st.caption("This dataset does not contain promotion dates, time since last promotion, role history, or manager-change history. Tenure is not a direct measure of promotion stagnation.")
view = view.copy()
view["Career_Intervention_Score"] = (
    (6-view["Job_Satisfaction_1_to_5"])*7 +
    (6-view["Work_Life_Balance_1_to_5"])*4 +
    (view["Overtime"].astype(str).str.lower()=="yes").astype(int)*12 +
    (view["Training_Hours_Annual"].rank(pct=True).rsub(1))*15 +
    (view["Absenteeism_Days_Annual"].rank(pct=True))*10
).clip(0,100)
view["Intervention_Band"] = pd.cut(view["Career_Intervention_Score"], bins=[-1,33,66,100], labels=["Low","Medium","High"])
a,b = st.columns(2)
with a:
    band = view["Intervention_Band"].value_counts().reindex(["Low","Medium","High"], fill_value=0).reset_index()
    band.columns = ["Intervention band","Employees"]
    st.plotly_chart(px.bar(band, x="Intervention band", y="Employees", title="Career intervention bands"), use_container_width=True)
with b:
    st.plotly_chart(px.scatter(view, x="Years_at_Company", y="Job_Satisfaction_1_to_5",
        color="Intervention_Band", hover_data=["Employee_ID","Department","Job_Role"],
        title="Tenure vs job satisfaction"), use_container_width=True)

st.subheader("Exploratory employee clusters")
features = ["Years_at_Company","Total_Experience_Years","Job_Satisfaction_1_to_5",
            "Work_Life_Balance_1_to_5","Performance_Rating_1_to_5","Training_Hours_Annual",
            "Absenteeism_Days_Annual","Monthly_Salary_INR"]
cluster_data = view[features].apply(pd.to_numeric, errors="coerce")
cluster_data = cluster_data.fillna(cluster_data.median()).fillna(0)
if len(cluster_data) >= 4:
    scaled = StandardScaler().fit_transform(cluster_data)
    k = min(4, len(cluster_data))
    labels = KMeans(n_clusters=k, random_state=42, n_init=10).fit_predict(scaled)
    view["Exploratory_Cluster"] = labels.astype(str)
    st.plotly_chart(px.scatter(view, x="Years_at_Company", y="Training_Hours_Annual",
        color="Exploratory_Cluster", hover_data=["Employee_ID","Department","Job_Role"],
        title="Exploratory clusters: tenure and annual training"), use_container_width=True)
    st.dataframe(view.groupby("Exploratory_Cluster")[features].mean().round(2), use_container_width=True)
else:
    st.info("At least four employee records are needed for clustering.")

st.subheader("Employees for supportive career conversations")
st.caption("The score is a heuristic prioritisation aid, not a validated attrition probability or an automated employment decision.")
cols = ["Employee_ID","Department","Job_Role","Years_at_Company","Job_Satisfaction_1_to_5",
        "Training_Hours_Annual","Overtime","Career_Intervention_Score","Intervention_Band"]
st.dataframe(view.sort_values("Career_Intervention_Score", ascending=False)[cols], use_container_width=True)
st.download_button("Download filtered employee insights", view.to_csv(index=False).encode("utf-8"),
                   "career_trajectory_insights.csv", "text/csv")
st.info("HR recommendations: review workload and overtime, discuss career goals, offer relevant training, and investigate promotion history using additional HRIS fields before making promotion-stagnation claims.")
