import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

st.set_page_config(page_title="Career Trajectory Intelligence", layout="wide")
st.title("Career Trajectory Intelligence")
st.caption("HR analytics case study | Sample data, not verified Palo Alto Networks employee records")
uploaded=st.sidebar.file_uploader("Upload compatible employee CSV (optional)",type=["csv"])
@st.cache_data
def load_default():
    return pd.read_csv("HR_Analytics_Sample_Dataset.csv")
df=pd.read_csv(uploaded) if uploaded else load_default()
required=["Employee_ID","Department","Job_Role","Years_at_Company","Total_Experience_Years",
"Training_Hours_Annual","Job_Satisfaction_1_to_5","Work_Life_Balance_1_to_5",
"Performance_Rating_1_to_5","Monthly_Salary_INR","Overtime","Attrition","Absenteeism_Days_Annual"]
missing=[c for c in required if c not in df.columns]
if missing:
    st.error("Missing columns: "+", ".join(missing)); st.stop()
dept=st.sidebar.selectbox("Department",["All"]+sorted(df.Department.dropna().unique()))
role=st.sidebar.selectbox("Job role",["All"]+sorted(df.Job_Role.dropna().unique()))
stage=st.sidebar.selectbox("Career stage",["All","Early (0–2 years)","Developing (3–5 years)","Established (6+ years)"])
threshold=st.sidebar.slider("Intervention score threshold",0,100,60)
v=df.copy()
if dept!="All": v=v[v.Department==dept]
if role!="All": v=v[v.Job_Role==role]
if stage=="Early (0–2 years)": v=v[v.Years_at_Company<=2]
elif stage=="Developing (3–5 years)": v=v[v.Years_at_Company.between(3,5)]
elif stage=="Established (6+ years)": v=v[v.Years_at_Company>=6]
rank=v.Training_Hours_Annual.rank(pct=True).fillna(.5)
v["Career_Intervention_Score"]=(((5-v.Job_Satisfaction_1_to_5)/4)*.35+((5-v.Performance_Rating_1_to_5)/4)*.15+
((5-v.Work_Life_Balance_1_to_5)/4)*.20+v.Overtime.eq("Yes").astype(int)*.15+(1-rank)*.15)*100
a,b,c,d=st.columns(4)
a.metric("Employees",len(v))
b.metric("Attrition rate",f"{100*v.Attrition.eq('Yes').mean():.1f}%" if len(v) else "—")
c.metric("Above score threshold",int((v.Career_Intervention_Score>=threshold).sum()))
d.metric("Average tenure",f"{v.Years_at_Company.mean():.1f} yrs" if len(v) else "—")
st.subheader("1. Career path clustering explorer")
features=["Years_at_Company","Total_Experience_Years","Training_Hours_Annual","Job_Satisfaction_1_to_5",
"Performance_Rating_1_to_5","Work_Life_Balance_1_to_5","Absenteeism_Days_Annual","Monthly_Salary_INR"]
if len(v)>=4:
    X=v[features].fillna(v[features].median())
    X["Overtime"]=v.Overtime.map({"No":0,"Yes":1})
    Xs=StandardScaler().fit_transform(X)
    v["Career_Cluster"]=KMeans(n_clusters=min(4,len(v)),random_state=42,n_init=10).fit_predict(Xs)+1
    st.plotly_chart(px.scatter(v,x="Years_at_Company",y="Training_Hours_Annual",color=v.Career_Cluster.astype(str),
        hover_data=["Employee_ID","Job_Role"],title="Exploratory clusters based on available career-related features"),use_container_width=True)
else: st.info("At least four employees are required for clustering.")
st.subheader("2. Promotion gap monitor")
st.warning("The supplied dataset does not contain YearsSinceLastPromotion or YearsInCurrentRole. Promotion gaps cannot be directly measured. Tenure is shown only as context.")
st.plotly_chart(px.box(v,x="Department",y="Years_at_Company",title="Tenure distribution by department"),use_container_width=True)
st.subheader("3. Retention opportunity panel")
st.caption("Heuristic development-support score, not a probability of attrition or retention.")
candidates=v[v.Career_Intervention_Score>=threshold].sort_values("Career_Intervention_Score",ascending=False)
cols=["Employee_ID","Department","Job_Role","Years_at_Company","Training_Hours_Annual","Job_Satisfaction_1_to_5",
"Work_Life_Balance_1_to_5","Career_Intervention_Score"]
st.dataframe(candidates[cols],use_container_width=True)
st.download_button("Download intervention review list",candidates[cols].to_csv(index=False),"career_intervention_review.csv","text/csv")
st.subheader("4. Managerial and department insights")
st.info("Manager tenure and manager-change history are unavailable, so manager stability impact cannot be calculated.")
summary=v.groupby("Department").agg(Employees=("Employee_ID","count"),
 Attrition_Rate=("Attrition",lambda x:100*x.eq("Yes").mean()),
 Avg_Training_Hours=("Training_Hours_Annual","mean"),
 Avg_Satisfaction=("Job_Satisfaction_1_to_5","mean")).reset_index()
st.dataframe(summary.round(2),use_container_width=True)
st.plotly_chart(px.bar(summary,x="Department",y="Attrition_Rate",title="Attrition rate by department"),use_container_width=True)
