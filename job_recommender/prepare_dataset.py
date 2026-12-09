"""
Convert a raw Kaggle job-postings CSV into the format used by this project.

Usage:
    python prepare_dataset.py path/to/job_postings.csv                 # writes data/jobs_real.csv
    python prepare_dataset.py raw.csv --out data/jobs_real.csv --per-cat 400

What it does
  1. Auto-detects the title / description / company / location / skills columns.
  2. Extracts skills from the job text using the same SKILL_VOCAB as the Resume Parser Agent.
  3. Assigns a category from the job title (used ONLY as ground truth for evaluation).
  4. Keeps jobs with >= 2 detected skills and takes a balanced sample per category.
     Jobs that fit none of the 6 categories become 'other' (realistic distractors).
"""
import argparse
import html
import re
import pandas as pd
from agents import SKILL_VOCAB

# first matching rule wins (order matters)
CATEGORY_RULES = [
    ("mobile", r"android|\bios\b|flutter|mobile (app|dev|engineer)|react native|kotlin|swift"),
    ("cybersecurity", r"cyber|information security|infosec|penetration|pentest|soc analyst|security (engineer|analyst|architect)|ethical hack"),
    ("devops_cloud", r"devops|cloud|site reliability|\bsre\b|infrastructure engineer|platform engineer|kubernetes"),
    ("data_ml", r"data scien|machine learning|\bml\b|\bai\b|\bnlp\b|data analyst|deep learning|data engineer"),
    ("web_frontend", r"front.?end|\breact|angular|\bvue\b|\bui\b|web developer|web designer"),
    ("backend", r"back.?end|java developer|python developer|node|software engineer|software developer|full.?stack|\bapi\b|\.net|django|spring"),
]
COLS = {
    "title": ["title", "job_title", "job title", "jobtitle", "position", "role"],
    "description": ["description", "job_description", "job description", "jobdescription", "details"],
    "company": ["company_name", "company", "company name", "employer"],
    "location": ["location", "job_location", "city"],
    "skills": ["skills", "skills_desc", "key_skills", "skill", "required_skills"],
}
SKILL_RES = [(s, re.compile(r"(?<![a-z0-9])" + re.escape(s) + r"(?![a-z0-9+#])")) for s in SKILL_VOCAB]


def pick(df, names):
    low = {c.lower().strip(): c for c in df.columns}
    for n in names:
        if n in low:
            return low[n]
    return None


def clean(text):
    text = html.unescape(str(text))
    text = re.sub(r"<[^>]+>", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def categorize(title):
    t = str(title).lower()
    for cat, pat in CATEGORY_RULES:
        if re.search(pat, t):
            return cat
    return "other"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("input")
    ap.add_argument("--out", default="data/jobs_real.csv")
    ap.add_argument("--per-cat", type=int, default=400)
    a = ap.parse_args()

    try:
        raw = pd.read_csv(a.input)
    except UnicodeDecodeError:
        raw = pd.read_csv(a.input, encoding="latin-1")

    c = {k: pick(raw, v) for k, v in COLS.items()}
    if not c["title"] or not c["description"]:
        print("Could not find title/description columns. Your columns are:\n", list(raw.columns))
        print("Edit the COLS dictionary at the top of prepare_dataset.py and run again.")
        return

    df = pd.DataFrame({
        "title": raw[c["title"]].fillna("").astype(str).str.strip(),
        "company": raw[c["company"]].fillna("Unknown").astype(str) if c["company"] else "Unknown",
        "location": raw[c["location"]].fillna("India").astype(str) if c["location"] else "India",
        "description": raw[c["description"]].fillna("").astype(str),
        "extra": raw[c["skills"]].fillna("").astype(str) if c["skills"] else "",
    })
    del raw
    df = df[(df["title"] != "") & (df["description"].str.len() > 30)]
    df = df.drop_duplicates(subset=["title", "company"])
    df["category"] = df["title"].map(categorize)
    print(f"{len(df)} usable postings. Sampling before the (slow) skill extraction ...")

    # speed-up: sample first, extract skills afterwards (4x per_cat leaves room for jobs dropped later)
    df = pd.concat([g.sample(min(len(g), a.per_cat * 4), random_state=42) for _, g in df.groupby("category")])

    for col in ["company", "location", "description", "extra"]:
        df[col] = df[col].map(clean)
    text = (df["title"] + " " + df["description"] + " " + df["extra"]).str.lower()
    df["skills"] = text.map(lambda t: ";".join([s for s, rx in SKILL_RES if rx.search(t)][:12]))
    df = df[df["skills"].str.count(";") >= 1]          # at least 2 skills
    df["description"] = df["description"].str.slice(0, 1500)

    parts = [g.sample(min(len(g), a.per_cat), random_state=42) for _, g in df.groupby("category")]
    out = pd.concat(parts).sample(frac=1, random_state=42).reset_index(drop=True)
    out.insert(0, "id", out.index + 1)
    out = out[["id", "title", "company", "location", "category", "skills", "description"]]
    out.to_csv(a.out, index=False)

    print(f"Saved {len(out)} jobs to {a.out}")
    print(out["category"].value_counts().to_string())
    low = [k for k, v in out["category"].value_counts().items() if k != "other" and v < 5]
    if low:
        print("WARNING: too few jobs for", low, "- evaluation for these categories will be unreliable.")


if __name__ == "__main__":
    main()
