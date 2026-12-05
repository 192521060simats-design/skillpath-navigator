import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.cluster import KMeans
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

st.set_page_config(page_title="SkillPath Navigator", page_icon="🧭", layout="wide")

# Competency framework: skill importance and expected level are defined by role.
SKILLS = ["Python", "SQL", "Statistics", "Machine Learning", "Deep Learning", "Data Visualization", "Cloud", "Web Development", "Cybersecurity", "Communication", "Problem Solving"]
ROLES = {
    "Machine Learning Engineer": {"Python":5,"SQL":3,"Statistics":5,"Machine Learning":5,"Deep Learning":4,"Data Visualization":2,"Cloud":3,"Web Development":1,"Cybersecurity":1,"Communication":3,"Problem Solving":5},
    "Data Analyst": {"Python":3,"SQL":5,"Statistics":4,"Machine Learning":2,"Deep Learning":1,"Data Visualization":5,"Cloud":2,"Web Development":1,"Cybersecurity":1,"Communication":4,"Problem Solving":4},
    "Full Stack Developer": {"Python":3,"SQL":4,"Statistics":1,"Machine Learning":1,"Deep Learning":1,"Data Visualization":2,"Cloud":3,"Web Development":5,"Cybersecurity":3,"Communication":3,"Problem Solving":4},
    "Cloud Engineer": {"Python":3,"SQL":2,"Statistics":1,"Machine Learning":1,"Deep Learning":1,"Data Visualization":1,"Cloud":5,"Web Development":2,"Cybersecurity":4,"Communication":3,"Problem Solving":4},
    "Cybersecurity Analyst": {"Python":3,"SQL":2,"Statistics":2,"Machine Learning":1,"Deep Learning":1,"Data Visualization":2,"Cloud":3,"Web Development":2,"Cybersecurity":5,"Communication":3,"Problem Solving":5},
}

@st.cache_resource
def train_models():
    # Synthetic seed examples make the project runnable immediately.
    # Replace with anonymized real assessment outcomes for a production model.
    rng = np.random.default_rng(41)
    X, y = [], []
    for role, requirements in ROLES.items():
        target = np.array([requirements[s] for s in SKILLS], dtype=float)
        for _ in range(350):
            profile = np.clip(np.round(target + rng.normal(0, 1.25, len(SKILLS))), 1, 5)
            X.append(profile)
            y.append(role)
    X = np.array(X)
    y = np.array(y)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=.2, random_state=42, stratify=y)
    rf = make_pipeline(StandardScaler(), RandomForestClassifier(n_estimators=220, max_depth=12, class_weight="balanced", random_state=42))
    rf.fit(X_train, y_train)
    score = accuracy_score(y_test, rf.predict(X_test))
    # Learner clusters: exploratory profiles, not fixed labels of ability.
    km = KMeans(n_clusters=4, n_init=10, random_state=42).fit(X)
    return rf, km, score

model, cluster_model, validation_accuracy = train_models()

st.markdown("<style> .block-container{padding-top:1.6rem;max-width:1400px} .hero{padding:1.35rem 1.5rem;border-radius:18px;background:linear-gradient(115deg,#12233f,#245d74);color:white;margin-bottom:1rem} .hero h1{margin:0;font-size:2.15rem} .hero p{margin:.4rem 0 0;color:#dbeafe} .small-muted{color:#64748b;font-size:.9rem} .skill-card{border:1px solid #e2e8f0;border-radius:14px;padding:12px 14px;margin-bottom:8px}</style>", unsafe_allow_html=True)
st.markdown("<div class='hero'><h1>🧭 SkillPath Navigator</h1><p>Know your strengths. Close your competency gaps. Move toward your next career.</p></div>", unsafe_allow_html=True)

with st.sidebar:
    st.header("Your career profile")
    student = st.text_input("Student name (optional)")
    branch = st.selectbox("Engineering discipline", ["Computer Science", "Information Technology", "ECE", "EEE", "Mechanical", "Civil", "Other"])
    target_role = st.selectbox("Target career", list(ROLES.keys()))
    experience = st.selectbox("Experience level", ["Student / Fresher", "Internship experience", "0–2 years"])
    st.caption("Change any competency below. Results recalculate instantly.")

st.subheader("Live competency assessment")
st.write("Rate your current practical ability from **1 (beginner) to 5 (job-ready)**. Use evidence from projects, labs, or assessments—not just familiarity.")

# Sensible initial profile. Sliders trigger reruns and live model predictions.
initial = {"Python":3,"SQL":2,"Statistics":2,"Machine Learning":2,"Deep Learning":1,"Data Visualization":2,"Cloud":2,"Web Development":3,"Cybersecurity":1,"Communication":3,"Problem Solving":3}
cols = st.columns(3)
ratings = {}
for i, skill in enumerate(SKILLS):
    with cols[i % 3]:
        ratings[skill] = st.slider(skill, 1, 5, initial[skill], key=f"skill_{skill}")

profile = np.array([[ratings[s] for s in SKILLS]])
requirements = ROLES[target_role]
required = np.array([requirements[s] for s in SKILLS], dtype=float)
weights = required / required.sum()
weighted_ready = float(np.sum(np.minimum(profile[0] / 5, required / 5) * weights) * 100)
# Skill coverage: proportion of each requirement met, weighted by role importance.
coverage = np.minimum(profile[0], required) / np.maximum(required, 1)
readiness = float(np.sum(coverage * weights) * 100)
role_prediction = model.predict(profile)[0]
role_probs = model.predict_proba(profile)[0]
class_names = model.named_steps["randomforestclassifier"].classes_
prob_map = dict(zip(class_names, role_probs))
role_fit = {}
for role, req in ROLES.items():
    vec = np.array([req[s] for s in SKILLS], dtype=float)
    role_fit[role] = float(cosine_similarity(profile, vec.reshape(1,-1))[0,0] * 100)
cluster_id = int(cluster_model.predict(profile)[0])

# Identify gaps; focus on high-weight competencies and large deficits.
gap_rows = []
for i, skill in enumerate(SKILLS):
    deficit = max(0, requirements[skill] - ratings[skill])
    priority = deficit * weights[i]
    if deficit > 0:
        gap_rows.append({"Competency": skill, "Your level": ratings[skill], "Target": requirements[skill], "Gap": deficit, "Priority score": round(priority, 3)})
gaps = pd.DataFrame(gap_rows).sort_values("Priority score", ascending=False) if gap_rows else pd.DataFrame(columns=["Competency","Your level","Target","Gap","Priority score"])

st.divider()
st.subheader("Your career readiness result")
a,b,c,d = st.columns(4)
a.metric("Target-role readiness", f"{readiness:.0f}%", help="Weighted share of the target role's required competency levels currently met.")
b.metric("ML recommended role", role_prediction)
c.metric("Target role model confidence", f"{prob_map.get(target_role,0)*100:.1f}%")
d.metric("Competency gaps", len(gaps))

left, right = st.columns([1.1, .9])
with left:
    st.markdown("#### Target-role competency map")
    radar_data = pd.DataFrame({"Required": required, "Current": profile[0]}, index=SKILLS)
    st.bar_chart(radar_data, height=340)
with right:
    st.markdown("#### Best-fit career alternatives")
    alternatives = sorted(role_fit.items(), key=lambda x: x[1], reverse=True)
    for role, fit in alternatives[:4]:
        st.write(f"**{role}** · {fit:.1f}% competency similarity")
        st.progress(min(1.0, fit/100))
    st.caption(f"Learner profile cluster: {cluster_id+1} of 4 (K-Means). Cluster is descriptive, not a ranking.")

st.divider()
st.subheader("Priority competency gaps")
if gaps.empty:
    st.success("You meet or exceed all defined target competency levels. Validate with practical tasks and project evidence.")
else:
    st.dataframe(gaps.drop(columns=["Priority score"]), use_container_width=True, hide_index=True)
    first = gaps.iloc[0]["Competency"]
    st.info(f"Start with **{first}**. It has the highest weighted gap for {target_role}.")

st.subheader("Adaptive learning path")
learning = {
    "Python": ("Python practice + mini automation", "Build a file-processing or API data collection tool."),
    "SQL": ("SQL query lab", "Write joins, aggregations, subqueries and window functions against a sample database."),
    "Statistics": ("Applied statistics notebook", "Explain distributions, confidence intervals, hypothesis tests and correlation using data."),
    "Machine Learning": ("Supervised ML project", "Train and compare classification models; evaluate precision, recall and F1."),
    "Deep Learning": ("Neural network fundamentals", "Build a small neural network and compare it with a baseline model."),
    "Data Visualization": ("Data storytelling task", "Create a decision-focused report with clear metrics and actionable findings."),
    "Cloud": ("Deploy a small cloud-ready service", "Containerize a project and document deployment, monitoring and cost assumptions."),
    "Web Development": ("Build a portfolio web application", "Create a responsive UI connected to an API and persistent storage."),
    "Cybersecurity": ("Secure application lab", "Practice threat modeling, input validation, access control and safe vulnerability testing."),
    "Communication": ("Technical explanation challenge", "Present a project in 3 minutes and document trade-offs for a nontechnical audience."),
    "Problem Solving": ("Timed coding and debugging practice", "Solve a problem, analyze complexity and write tests for edge cases."),
}
if gaps.empty:
    st.write("Your next step: complete a role-specific capstone and collect evidence through project review or mock interviews.")
else:
    for _, row in gaps.head(5).iterrows():
        title, task = learning[row["Competency"]]
        with st.expander(f"{row['Competency']} · {int(row['Your level'])} → {int(row['Target'])}"):
            st.write(f"**Suggested activity:** {title}")
            st.write(f"**Evidence task:** {task}")
            st.write("**Completion evidence:** submit a Git repository, notebook, demo, or short explanation for review.")

st.divider()
st.subheader("Practical skill verification")
st.write("Self-ratings can be optimistic. Use this mini-check to collect assessment evidence.")
quiz_skill = st.selectbox("Choose a competency for a quick check", ["Python", "SQL", "Statistics", "Machine Learning", "Cloud", "Web Development", "Cybersecurity"])
questions = {
 "Python": ("What does a Python dictionary store?", ["Ordered numeric values only", "Key–value pairs", "Only strings", "A compiled binary"], 1, "A dictionary maps keys to values."),
 "SQL": ("Which clause filters grouped aggregate results?", ["WHERE", "ORDER BY", "HAVING", "LIMIT"], 2, "HAVING filters groups after aggregation."),
 "Statistics": ("What does a p-value represent under the null hypothesis?", ["Probability the null is true", "Probability of data at least as extreme", "Effect size", "Sample size"], 1, "It is the probability of results at least as extreme, assuming the null hypothesis."),
 "Machine Learning": ("Which metric is useful when false negatives are costly?", ["Recall", "Accuracy only", "Training time", "Number of features"], 0, "Recall measures the fraction of actual positives detected."),
 "Cloud": ("Which practice helps scale stateless web services?", ["Store session only in process memory", "Use horizontally scalable instances", "Disable health checks", "Use one fixed server"], 1, "Stateless services can scale across multiple instances."),
 "Web Development": ("What is the main purpose of HTTP status 404?", ["Success", "Unauthorized", "Resource not found", "Server unavailable"], 2, "404 means the requested resource was not found."),
 "Cybersecurity": ("What is the safest way to store passwords?", ["Plain text", "Reversible encryption only", "Salted adaptive password hash", "Base64 encoding"], 2, "Use a salted adaptive hash such as Argon2id or bcrypt."),
}
q, opts, correct, explain = questions[quiz_skill]
answer = st.radio(q, opts, key="quiz_answer")
if st.button("Check answer", type="primary"):
    if opts.index(answer) == correct:
        st.success("Correct — competency evidence recorded for this session.")
    else:
        st.warning("Not quite. Review the explanation and try a practical task.")
    st.write(explain)

with st.expander("Model transparency and project evaluation"):
    st.write(f"Random Forest validation accuracy on the generated seed dataset: **{validation_accuracy*100:.1f}%**")
    st.write("This score is only a software-pipeline check. It is not evidence of real-world career prediction accuracy because the initial training data is synthetic.")
    st.write("Algorithms used: Random Forest classification (career role suggestion), weighted competency-gap analysis (readiness and priorities), cosine similarity (role fit), and K-Means clustering (learner profile grouping).")
    st.write("For a final-year research evaluation, collect consented anonymized assessment data, use a student-wise train/test split, report macro-F1 and confusion matrix, and compare against a majority-class baseline.")

st.caption("SkillPath Navigator · Prototype · Readiness is an educational estimate, not a hiring guarantee.")
