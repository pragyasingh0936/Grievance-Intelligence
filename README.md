# Grievance-Intelligence
**AI-Based Grievance Root Cause Intelligence and Repeat-Complaint Prevention System**

## Overview
Public and enterprise grievance portals often suffer from duplicate complaints and reactive ticket-closing without solving the underlying problem. **Grievance-Intelligence** uses Natural Language Processing (**TF-IDF & Cosine Similarity**) and automated rule-based classification to:
1. **Auto-Categorize Grievances:** Routes complaints to the right department (Water Supply, Electricity, Roads & Transport, Sanitation, Public Health).
2. **Prevent Repeat Complaints:** Compares incoming complaints against historical records in real time to flag duplicates and link them to existing root causes.
3. **Identify Systemic Root Causes:** Infers the core infrastructure or operational failure behind complaints and recommends preventive actions.
4. **Bulk CSV Processing & Reporting:** Allows administrators to analyze batches of grievances and export actionable intelligence reports.

## Project Structure
- `app.py` — Streamlit web interface, analytics dashboard, and CSV upload/export workflow.
- `intelligence_engine.py` — Core NLP similarity detection, department routing, urgency scoring, and root-cause inference engine.
- `sample_grievances.csv` — Preloaded sample dataset for immediate demonstration.
- `requirements.txt` — Python package dependencies.

## How to Run Locally
1. Clone the repository:
   ```bash
   git clone [https://github.com/pragyasingh0936/Grievance-Intelligence.git](https://github.com/pragyasingh0936/Grievance-Intelligence.git)
   cd Grievance-Intelligence
