"""
Ablation study: compares 4 ranking methods using Precision@K, Hit@1 and MRR.

  1. Keyword matching        (skill overlap only - traditional baseline)
  2. TF-IDF cosine           (lexical vector similarity)
  3. Sentence-BERT cosine    (semantic embeddings; skipped if sentence-transformers is missing)
  4. Hybrid (proposed)       (0.7 * semantic + 0.3 * skill overlap)

Ground truth: a job is "relevant" if its `category` equals the category the test resume was written for.
Run:  python evaluate.py
Outputs: ablation_summary.csv, ablation_per_resume.csv, ablation_weights.csv, ablation_chart.png
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from agents import Orchestrator

import sys
JOBS_CSV = sys.argv[1] if len(sys.argv) > 1 else "data/jobs_sample.csv"   # e.g. python evaluate.py data/jobs_real.csv
rng = np.random.default_rng(42)     # random tie-breaking so job order cannot help any method

# ----- 18 test resumes (3 per category). The 2nd one in each group is paraphrased on purpose:
# ----- it avoids exact skill keywords, which is where keyword matching should struggle.
TESTS = [
 ("data_ml", "B.Tech CSE final year. Built house price prediction using python, pandas and scikit-learn and a sentiment analysis project with machine learning. Studied statistics."),
 ("data_ml", "I enjoy finding patterns in data. Built models that predict customer churn and visualised the results in notebooks. Coursework in probability and regression."),
 ("data_ml", "Completed a deep learning course. Trained an image classifier with tensorflow and deployed it using docker. Interested in mlops."),
 ("web_frontend", "Built portfolio and e-commerce website using html, css, javascript and react. Comfortable with git."),
 ("web_frontend", "Designed responsive web pages from mockups with attention to accessibility and mobile layouts. Created a landing page for the college fest."),
 ("web_frontend", "Developed a single page application in react with typescript and redux for a task manager. Styled it using tailwind."),
 ("backend", "Developed REST API using node.js and express with mongodb for a library management system. Knows sql and git."),
 ("backend", "Created a server side application that handles user login, stores records in a relational database and exposes endpoints for a mobile client. Built with java."),
 ("backend", "Built the backend for an expense tracker using django and postgresql with docker. Wrote rest api endpoints."),
 ("devops_cloud", "Learned docker and linux, deployed apps on aws with a ci/cd pipeline using jenkins."),
 ("devops_cloud", "Interested in automating deployments and keeping servers healthy. Set up monitoring dashboards and scripts that restart failing services on a virtual machine."),
 ("devops_cloud", "Completed kubernetes and terraform labs and provisioned cloud infrastructure on azure with linux servers."),
 ("mobile", "Built an Android app in kotlin with firebase authentication and REST API integration."),
 ("mobile", "Developed a cross platform application with a single codebase for both phones, featuring offline notes and push notifications. Used dart."),
 ("mobile", "Created an iOS app using swift and xcode, and a react native version of the same app."),
 ("cybersecurity", "Completed an ethical hacking course. Practised penetration testing with kali linux and burp suite, studied network security and cryptography."),
 ("cybersecurity", "Participated in capture the flag contests, found injection and authentication flaws in practice websites and wrote reports on how to fix them."),
 ("cybersecurity", "Analysed logs and alerts in a lab using splunk and siem, learned incident response and network security basics."),
]

jobs = pd.read_csv(JOBS_CSV)
K = 5 if len(jobs) >= 100 else 4   # sample data has only 4 jobs per category
orch = Orchestrator(jobs)
m = orch.matcher
cats = m.jobs["category"].values

tfidf = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
J = tfidf.fit_transform(m.jobs["text"])
has_sbert = m.backend == "sentence-transformers"


def s_keyword(p):
    return m._overlap(p["skills"])


def s_tfidf(p):
    return cosine_similarity(tfidf.transform([p["raw"]]), J).ravel()


def s_sbert(p):
    q = m.model.encode([p["raw"]], normalize_embeddings=True)
    return (m.job_vecs @ q.T).ravel()


def s_hybrid(p, w=0.7):
    query = " ".join(p["skills"]) + ". " + p["raw"][:2000]
    return w * m._semantic(query) + (1 - w) * m._overlap(p["skills"])


def metrics(score, cat):
    order = np.argsort(-(score + rng.random(len(score)) * 1e-9))
    rel = (cats[order] == cat)
    first = int(np.argmax(rel)) + 1 if rel.any() else len(rel) + 1
    return rel[:K].mean(), float(rel[0]), 1.0 / first


methods = {"Keyword matching": s_keyword, "TF-IDF cosine": s_tfidf}
if has_sbert:
    methods["Sentence-BERT cosine"] = s_sbert
methods["Hybrid (proposed)"] = s_hybrid

rows = []
for cat, text in TESTS:
    p = orch.parser.run(text)
    for name, fn in methods.items():
        pk, h1, rr = metrics(fn(p), cat)
        rows.append({"resume_category": cat, "method": name, f"P@{K}": pk, "Hit@1": h1, "MRR": rr})

per = pd.DataFrame(rows)
summary = per.groupby("method", sort=False)[[f"P@{K}", "Hit@1", "MRR"]].mean().round(3)
print(f"Semantic backend: {m.backend} | test resumes: {len(TESTS)} | jobs: {len(jobs)} | K={K}")
if not has_sbert:
    print("NOTE: sentence-transformers not installed -> Sentence-BERT row skipped, hybrid uses TF-IDF.")
print("\n=== ABLATION SUMMARY ===")
print(summary.to_string())

# paraphrased resumes only (2nd of every group) - shows the benefit of semantic matching
para_idx = [i for i in range(len(TESTS)) if i % 3 == 1]
para = per[per.index.isin([i * len(methods) + j for i in para_idx for j in range(len(methods))])]
print("\n=== PARAPHRASED RESUMES ONLY (no exact skill keywords) ===")
print(para.groupby("method", sort=False)[[f"P@{K}", "MRR"]].mean().round(3).to_string())

# sweep of the semantic weight inside the hybrid score
sweep = []
for w in [0.0, 0.3, 0.5, 0.7, 0.9, 1.0]:
    vals = [metrics(s_hybrid(orch.parser.run(t), w), c)[0] for c, t in TESTS]
    sweep.append({"semantic_weight": w, f"P@{K}": round(float(np.mean(vals)), 3)})
sweep = pd.DataFrame(sweep)
print("\n=== HYBRID WEIGHT SWEEP ===")
print(sweep.to_string(index=False))

summary.to_csv("ablation_summary.csv")
per.to_csv("ablation_per_resume.csv", index=False)
sweep.to_csv("ablation_weights.csv", index=False)

# bar chart
ax = summary[[f"P@{K}", "MRR"]].plot(kind="bar", figsize=(8, 4.5), rot=15, ylim=(0, 1.05))
ax.set_title(f"Ablation study: ranking methods (n={len(TESTS)} resumes)")
ax.set_ylabel("score")
for c in ax.containers:
    ax.bar_label(c, fmt="%.2f", fontsize=8)
plt.tight_layout()
plt.savefig("ablation_chart.png", dpi=160)
print("\nSaved: ablation_summary.csv, ablation_per_resume.csv, ablation_weights.csv, ablation_chart.png")
