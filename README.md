# SkillPath Navigator

An interactive ML capstone prototype for competency-gap analysis and career readiness.

## Features
- Live competency sliders and instant recalculation
- Role-specific weighted readiness score
- Random Forest career-role suggestion
- Cosine-similarity ranking of target roles
- K-Means learner-profile grouping
- Ranked skill gaps and adaptive learning activities
- Short practical quiz for skill verification

## Run locally
1. Install Python 3.10 or newer.
2. Open a terminal in this project folder.
3. Create and activate a virtual environment (recommended).
4. Install dependencies:

   `pip install -r requirements.txt`

5. Start the app:

   `streamlit run app.py`

6. Open the local URL shown in the terminal (normally http://localhost:8501).

## Machine learning methods
1. **Random Forest classifier:** predicts a career role from competency ratings.
2. **Cosine similarity:** compares a student's skill vector with each role's competency vector.
3. **K-Means:** groups competency profiles into exploratory learner clusters.
4. **Weighted competency-gap analysis:** computes readiness and prioritizes skill deficits.

## Important research limitation
The starter app trains on synthetic competency profiles derived from hand-defined role requirements. The reported validation accuracy only verifies the pipeline and must not be presented as real-world career prediction accuracy. For the final capstone, replace synthetic records with a consented, anonymized dataset of student assessments and verified job-role competency requirements. Use student-wise split, macro-F1, confusion matrix, and baseline comparisons.

## Real-time definition
The prototype updates predictions immediately when the user changes a competency slider or selects another target role. It does not claim a live connection to job portals. A future deployment can connect a verified job-posting API and extract skill requirements, subject to API terms and data quality.
