# Career Trajectory Intelligence HR Analytics Project
The project uses the supplied 100-row sample CSV. It is not verified Palo Alto Networks workforce data.
The dataset lacks promotion dates, years in current role, previous job levels, manager IDs and manager-change history. Direct promotion-gap and manager-stability metrics are therefore unavailable.

## Run
1. Install Python 3.9+.
2. `pip install -r requirements.txt`
3. `streamlit run app.py`
The app loads the included CSV by default. Upload another compatible CSV in the sidebar if needed.

## Contents
- app.py: Streamlit dashboard
- HR_Analytics_Sample_Dataset.csv: input data
- employee_career_analysis.csv: derived score and cluster output
- career_cluster_profiles.csv: cluster averages
- HR_Career_Trajectory_Project_Report.docx: report
- PNG charts: report visuals

The career intervention score is a heuristic, not a validated prediction. Use only for human-reviewed supportive career conversations.
