import os
import pandas as pd
import streamlit as st
from agents import PlannerOrchestrator

st.set_page_config(page_title="Agentic Job Recommender", page_icon="💼", layout="wide")
st.title("💼 Agentic AI based Job Recommendation System")
st.caption("Resume Parser → Job Matcher → Skill Gap Analyzer, coordinated by an Orchestrator agent")

DEFAULT_CSV = "data/jobs_real.csv" if os.path.exists("data/jobs_real.csv") else "data/jobs_sample.csv"


@st.cache_resource
def load_orchestrator(csv_path):
    return PlannerOrchestrator(pd.read_csv(csv_path))


with st.sidebar:
    st.header("Input")
    csv_file = st.file_uploader("Jobs CSV (optional)", type="csv")
    pdf = st.file_uploader("Upload resume (PDF)", type="pdf")
    pasted = st.text_area("...or paste resume text", height=200)
    top_k = st.slider("Number of recommendations", 3, 10, 5)
    location = st.text_input("Location filter (optional)", placeholder="e.g. Texas, CA, Remote")
    use_llm = st.checkbox("LLM-driven orchestrator", value=True,
                          help="Needs GEMINI_API_KEY or ANTHROPIC_API_KEY. Falls back to rules without a key.")
    go = st.button("Recommend jobs", type="primary")

orch = load_orchestrator(csv_file if csv_file else DEFAULT_CSV)
st.sidebar.info(f"Matching backend: {orch.matcher.backend}\n\nJobs loaded: {len(orch.matcher.jobs)}\n\n"
                f"LLM provider: {orch.llm.provider or 'none (rule-based mode)'}")

if go:
    text = orch.parser.read_pdf(pdf) if pdf else pasted
    if not text or not text.strip():
        st.warning("Please upload a PDF or paste your resume text.")
        st.stop()

    with st.spinner("Agents are working..."):
        out = orch.run(text, top_k=top_k, location=location, use_llm=use_llm)

    st.subheader(f"🤖 Agent workflow trace ({out['mode']})")
    for step in out["trace"]:
        st.write("•", step)

    p = out["profile"]
    st.subheader("📄 Extracted profile")
    c1, c2, c3 = st.columns(3)
    c1.metric("Skills found", len(p["skills"]))
    c2.metric("Experience (yrs)", f"{p['experience_years']:.0f}")
    c3.metric("Education", ", ".join(p["education"]) or "n/a")
    st.write(", ".join(p["skills"]) or "No known skills detected")

    if out["summary"]:
        st.subheader("🧭 AI career summary")
        st.info(out["summary"])

    st.subheader("🎯 Top recommendations")
    if out["results"].empty:
        st.warning("No jobs match this location filter. Try a different one or clear it.")
    for (_, job), gap in zip(out["results"].iterrows(), out["gaps"]):
        with st.expander(f"{job['title']} @ {job['company']} ({job['location']}) - score {job['match_score']}"):
            st.write(job["description"])
            st.success("Matched skills: " + (", ".join(gap["matched"]) or "none"))
            if gap["missing"]:
                st.error("Missing skills: " + ", ".join(gap["missing"]))
                st.write("**Learning plan**")
                for item in gap["plan"]:
                    st.write("-", item)
                if gap["llm_advice"]:
                    st.info(gap["llm_advice"])
            else:
                st.write("You already meet all listed skills. 🎉")
