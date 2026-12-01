import streamlit as st
import pandas as pd
from datetime import datetime
from intelligence_engine import GrievanceIntelligenceEngine

st.set_page_config(
    page_title="Grievance Intelligence System",
    page_icon="🛡️",
    layout="wide"
)

# Initialize AI Engine
engine = GrievanceIntelligenceEngine(similarity_threshold=0.35)

# Load Initial Data
if "grievances" not in st.session_state:
    try:
        st.session_state.grievances = pd.read_csv("sample_grievances.csv")
    except FileNotFoundError:
        st.session_state.grievances = pd.DataFrame(columns=[
            "ID", "Date", "Department", "Location", "Urgency",
            "Complaint", "Status", "Linked_ID", "Root_Cause", "Preventive_Action"
        ])

st.title("🛡️ AI-Based Grievance Root Cause & Repeat-Complaint Prevention System")
st.markdown(
    "Automatically classify citizen/customer complaints, prevent duplicate tickets via **NLP Cosine Similarity**, "
    "and uncover **Systemic Root Causes**."
)

# Sidebar: Register Single Grievance & Bulk CSV Upload
st.sidebar.header("1. Register New Grievance")
with st.sidebar.form("new_grievance_form", clear_on_submit=True):
    location = st.text_input("Location / Ward", placeholder="e.g., Sector 4, MP Nagar")
    complaint_text = st.text_area("Complaint Description", placeholder="Describe the issue in detail...")
    submit_btn = st.form_submit_button("Analyze & Log Grievance")

    if submit_btn and complaint_text.strip():
        df_current = st.session_state.grievances
        dept = engine.classify_department(complaint_text)
        urgency = engine.detect_urgency(complaint_text)
        root_cause = engine.infer_root_cause(dept, complaint_text)
        action = engine.recommend_preventive_action(root_cause)
        is_repeat, matched_id, sim_score = engine.check_repeat_complaint(complaint_text, df_current)

        new_id = f"GRV-{101 + len(df_current)}"
        new_entry = pd.DataFrame([{
            "ID": new_id,
            "Date": datetime.today().strftime("%Y-%m-%d"),
            "Department": dept,
            "Location": location.strip() if location.strip() else "Unspecified",
            "Urgency": urgency,
            "Complaint": complaint_text.strip(),
            "Status": "Repeat Prevented" if is_repeat else "Open",
            "Linked_ID": matched_id if is_repeat else "None",
            "Root_Cause": root_cause,
            "Preventive_Action": action
        }])

        st.session_state.grievances = pd.concat([df_current, new_entry], ignore_index=True)

        if is_repeat:
            st.sidebar.warning(
                f"**Repeat Complaint Detected ({sim_score}% match with {matched_id})!**\n\n"
                f"Linked to existing root cause: **{root_cause}** instead of creating a duplicate ticket."
            )
        else:
            st.sidebar.success(
                f"**Logged as {new_id}** | Dept: **{dept}** | Urgency: **{urgency}**\n\n"
                f"Root Cause: **{root_cause}**"
            )

st.sidebar.divider()
st.sidebar.header("2. Bulk CSV Analysis")
uploaded_file = st.sidebar.file_uploader("Upload CSV (must have 'Complaint' & 'Location' columns)", type=["csv"])
if uploaded_file is not None:
    bulk_df = pd.read_csv(uploaded_file)
    if "Complaint" in bulk_df.columns:
        if st.sidebar.button("Process Uploaded CSV"):
            for _, row in bulk_df.iterrows():
                text = str(row["Complaint"])
                loc = str(row["Location"]) if "Location" in bulk_df.columns else "Unspecified"
                df_current = st.session_state.grievances
                dept = engine.classify_department(text)
                urgency = engine.detect_urgency(text)
                root_cause = engine.infer_root_cause(dept, text)
                action = engine.recommend_preventive_action(root_cause)
                is_repeat, matched_id, _ = engine.check_repeat_complaint(text, df_current)

                new_id = f"GRV-{101 + len(df_current)}"
                new_row = pd.DataFrame([{
                    "ID": new_id,
                    "Date": datetime.today().strftime("%Y-%m-%d"),
                    "Department": dept,
                    "Location": loc,
                    "Urgency": urgency,
                    "Complaint": text,
                    "Status": "Repeat Prevented" if is_repeat else "Open",
                    "Linked_ID": matched_id if is_repeat else "None",
                    "Root_Cause": root_cause,
                    "Preventive_Action": action
                }])
                st.session_state.grievances = pd.concat([df_current, new_row], ignore_index=True)
            st.sidebar.success(f"Processed {len(bulk_df)} records successfully!")
    else:
        st.sidebar.error("CSV must contain a 'Complaint' column.")

# Main Dashboard KPIs
df = st.session_state.grievances
total_count = len(df)
repeat_count = len(df[df["Status"] == "Repeat Prevented"])
high_urgency_count = len(df[df["Urgency"] == "High"])
top_root_cause = df["Root_Cause"].mode()[0] if not df.empty else "N/A"

kpi1, kpi2, kpi3, kpi4 = st.columns(4)
kpi1.metric("Total Grievances", total_count)
kpi2.metric("Repeat Tickets Prevented", repeat_count)
kpi3.metric("High Urgency Cases", high_urgency_count)
kpi4.metric("Top Systemic Root Cause", top_root_cause)

st.divider()

# Visual Analytics
col_left, col_right = st.columns(2)
with col_left:
    st.subheader("📊 Systemic Root Cause Distribution")
    if not df.empty:
        st.bar_chart(df["Root_Cause"].value_counts())

with col_right:
    st.subheader("🏢 Grievances by Department")
    if not df.empty:
        st.bar_chart(df["Department"].value_counts())

# Filter & Data Table
st.subheader("📋 Grievance Intelligence & Preventive Action Log")
dept_filter = st.selectbox("Filter by Department", ["All"] + sorted(df["Department"].unique().tolist()))
filtered_df = df if dept_filter == "All" else df[df["Department"] == dept_filter]

st.dataframe(filtered_df, use_container_width=True)

# Download Report Button
csv_export = filtered_df.to_csv(index=False).encode("utf-8")
st.download_button(
    label="⬇️ Download Intelligence Report (CSV)",
    data=csv_export,
    file_name="grievance_intelligence_report.csv",
    mime="text/csv"
)
