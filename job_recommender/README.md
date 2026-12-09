# Agentic AI based Job Recommendation System

Minor project - B.Tech CSE (Final Year)

## What it does
Upload a resume (PDF / text) -> a team of AI agents extracts your profile, ranks the best jobs, and tells you which skills you are missing with a learning plan.

## Agents
| Agent | Role |
|---|---|
| Resume Parser Agent | Extracts skills, education, experience |
| Job Matcher Agent | Hybrid ranking: 70% semantic similarity (embeddings) + 30% skill overlap |
| Skill Gap Agent | Matched vs missing skills + learning plan (optional LLM advice) |
| Orchestrator Agent | Controls workflow and decides matching strategy based on parsed output |

## Run
```
pip install -r requirements.txt
streamlit run app.py        # web UI
python evaluate.py          # Precision@4: keyword baseline vs agentic system
```
Optional: `set ANTHROPIC_API_KEY=...` to enable LLM-written career advice.

## Use a real dataset (recommended)
1. Download a job-postings CSV from Kaggle (e.g. "LinkedIn Job Postings" - any file with a title and a description column works).
2. Convert it:
```
python prepare_dataset.py path/to/job_postings.csv
```
   This writes `data/jobs_real.csv` (skills extracted, category assigned, balanced sample).
3. Run the evaluation and the app on it:
```
python evaluate.py data/jobs_real.csv
```
   In `app.py` upload `data/jobs_real.csv` from the sidebar (or change the default path).

The first run on a big file encodes all jobs with Sentence-BERT (1-3 minutes); the vectors are cached in a `.emb_cache_*.npy` file so later runs are fast.
