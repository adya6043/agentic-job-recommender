"""
Agentic AI based Job Recommendation System - core agents.

Agents:
  1. ResumeParserAgent  - extracts skills / education / experience from a resume
  2. JobMatcherAgent    - ranks jobs using semantic embeddings + skill overlap
  3. SkillGapAgent      - finds missing skills and suggests a learning path
  4. Orchestrator       - decides which agent runs when and passes data between them
"""
import os
import re
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# --------------------------------------------------------------------------
# Skill vocabulary (extend this list for better coverage)
# --------------------------------------------------------------------------
SKILL_VOCAB = sorted({
    "python", "java", "c++", "c#", "javascript", "typescript", "kotlin", "swift", "dart", "golang",
    "html", "css", "react", "react native", "redux", "angular", "vue", "tailwind", "bootstrap", "figma",
    "node.js", "express", "django", "flask", "spring boot", "rest api", "fastapi",
    "sql", "mysql", "postgresql", "mongodb", "firebase", "excel", "power bi", "tableau",
    "pandas", "numpy", "scikit-learn", "tensorflow", "pytorch", "machine learning", "deep learning",
    "nlp", "transformers", "statistics", "mlops", "data structures", "algorithms",
    "docker", "kubernetes", "jenkins", "terraform", "ci/cd", "linux", "aws", "azure", "gcp",
    "prometheus", "git", "networking", "android", "ios", "xcode", "flutter",
    "network security", "siem", "splunk", "incident response", "penetration testing",
    "kali linux", "burp suite", "cryptography", "owasp",
}, key=len, reverse=True)

LEARNING_RESOURCES = {
    "python": "CS50P / official Python tutorial", "sql": "SQLBolt + Mode SQL tutorial",
    "machine learning": "Andrew Ng ML Specialization (Coursera)", "deep learning": "fast.ai / DeepLearning.AI",
    "docker": "Docker official 'Get Started' guide", "kubernetes": "Kubernetes basics (kubernetes.io)",
    "aws": "AWS Cloud Practitioner free training", "react": "react.dev learn", "javascript": "javascript.info",
    "git": "Pro Git book (free)", "linux": "Linux Journey (linuxjourney.com)",
    "rest api": "Build a small CRUD API with FastAPI/Express", "tensorflow": "TensorFlow tutorials",
    "pytorch": "PyTorch 60-minute blitz", "nlp": "HuggingFace NLP course",
}


# --------------------------------------------------------------------------
# Agent 1: Resume Parser
# --------------------------------------------------------------------------
class ResumeParserAgent:
    name = "Resume Parser Agent"
    EDUCATION = ["b.tech", "btech", "m.tech", "mtech", "bca", "mca", "b.sc", "m.sc", "mba", "diploma"]

    def read_pdf(self, file_like) -> str:
        import pdfplumber
        with pdfplumber.open(file_like) as pdf:
            return "\n".join((page.extract_text() or "") for page in pdf.pages)

    def run(self, text: str) -> dict:
        low = text.lower()
        skills = [
            s for s in SKILL_VOCAB
            if re.search(r"(?<![a-z0-9])" + re.escape(s) + r"(?![a-z0-9+#])", low)
        ]
        years = [float(x) for x in re.findall(r"(\d+(?:\.\d+)?)\+?\s*(?:years?|yrs?)", low)]
        education = [e for e in self.EDUCATION if e in low]
        return {
            "skills": skills,
            "education": education,
            "experience_years": min(max(years), 15) if years else 0,
            "raw": text,
        }


# --------------------------------------------------------------------------
# Agent 2: Job Matcher (semantic + skill overlap)
# --------------------------------------------------------------------------
class JobMatcherAgent:
    name = "Job Matcher Agent"

    def __init__(self, jobs: pd.DataFrame):
        self.jobs = jobs.reset_index(drop=True).copy()
        self.jobs["skill_list"] = self.jobs["skills"].fillna("").apply(
            lambda s: [x.strip().lower() for x in s.split(";") if x.strip()]
        )
        self.jobs["text"] = (
            self.jobs["title"].fillna("") + ". "
            + self.jobs["description"].fillna("") + " "
            + self.jobs["skills"].fillna("").str.replace(";", ", ")
        )
        self.backend = "tfidf"
        try:  # preferred: sentence embeddings
            from sentence_transformers import SentenceTransformer
            self.model = SentenceTransformer("all-MiniLM-L6-v2")
            self.job_vecs = self._cached_embeddings()
            self.backend = "sentence-transformers"
        except Exception:  # fallback keeps the project runnable anywhere
            self.tfidf = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
            self.job_vecs = self.tfidf.fit_transform(self.jobs["text"])

    def _cached_embeddings(self):
        """Encode job texts once and cache them on disk (big datasets take a minute or two)."""
        import hashlib
        texts = self.jobs["text"].tolist()
        key = hashlib.md5("||".join(texts).encode("utf-8")).hexdigest()[:12]
        path = f".emb_cache_{key}.npy"
        if os.path.exists(path):
            return np.load(path)
        vecs = self.model.encode(texts, normalize_embeddings=True, batch_size=64, show_progress_bar=True)
        np.save(path, vecs)
        return vecs

    def _semantic(self, query: str) -> np.ndarray:
        if self.backend == "sentence-transformers":
            q = self.model.encode([query], normalize_embeddings=True)
            return (self.job_vecs @ q.T).ravel()
        return cosine_similarity(self.tfidf.transform([query]), self.job_vecs).ravel()

    def _overlap(self, skills) -> np.ndarray:
        s = set(skills)
        return np.array([len(s & set(j)) / max(len(j), 1) for j in self.jobs["skill_list"]])

    def keyword_baseline(self, profile: dict, top_k: int = 5) -> pd.DataFrame:
        """Traditional approach: only count matching keywords. Used for comparison."""
        score = self._overlap(profile["skills"])
        out = self.jobs.assign(score=score).sort_values("score", ascending=False).head(top_k)
        return out.reset_index(drop=True)

    def run(self, profile: dict, top_k: int = 5, w_semantic: float = 0.7,
            location: str = "", one_per_company: bool = True) -> pd.DataFrame:
        query = " ".join(profile["skills"]) + ". " + profile["raw"][:2000]
        sem = self._semantic(query)
        score = w_semantic * sem + (1 - w_semantic) * self._overlap(profile["skills"])
        df = self.jobs.assign(score=score)
        if location.strip():
            df = df[df["location"].fillna("").str.contains(location.strip(), case=False, regex=False)]
        df = df.sort_values("score", ascending=False)
        if one_per_company:  # variety: best job of each company first, then fill up if needed
            first = df.drop_duplicates(subset="company")
            df = pd.concat([first, df.drop(first.index)]) if len(first) < top_k else first
        out = df.head(top_k).copy()
        out["match_score"] = (out["score"] * 100).round(1)
        return out.reset_index(drop=True)


# --------------------------------------------------------------------------
# Agent 3: Skill Gap Analyzer
# --------------------------------------------------------------------------
class SkillGapAgent:
    name = "Skill Gap Agent"

    def _llm_advice(self, profile, job, missing):
        """Optional: uses Claude if ANTHROPIC_API_KEY is set. Returns None otherwise."""
        if not os.getenv("ANTHROPIC_API_KEY") or not missing:
            return None
        try:
            import anthropic
            client = anthropic.Anthropic()
            prompt = (
                f"A student knows: {', '.join(profile['skills'])}.\n"
                f"Target job: {job['title']}. Missing skills: {', '.join(missing)}.\n"
                "Give a short 3-step learning plan (max 80 words)."
            )
            msg = client.messages.create(
                model=os.getenv("LLM_MODEL", "claude-sonnet-5-5"),
                max_tokens=300,
                messages=[{"role": "user", "content": prompt}],
            )
            return msg.content[0].text
        except Exception:
            return None

    def run(self, profile: dict, job) -> dict:
        have = set(profile["skills"])
        need = list(job["skill_list"])
        matched = [s for s in need if s in have]
        missing = [s for s in need if s not in have]
        plan = [f"{s}: {LEARNING_RESOURCES.get(s, 'search a beginner course + build a mini project')}"
                for s in missing]
        return {
            "job": job["title"],
            "matched": matched,
            "missing": missing,
            "plan": plan,
            "llm_advice": self._llm_advice(profile, job, missing),
        }


# --------------------------------------------------------------------------
# Agent 4: Orchestrator (decides the workflow)
# --------------------------------------------------------------------------
class Orchestrator:
    name = "Orchestrator Agent"

    def __init__(self, jobs: pd.DataFrame):
        self.parser = ResumeParserAgent()
        self.matcher = JobMatcherAgent(jobs)
        self.gap = SkillGapAgent()

    def run(self, resume_text: str, top_k: int = 5, location: str = "") -> dict:
        trace = []

        profile = self.parser.run(resume_text)
        trace.append(f"{self.parser.name}: found {len(profile['skills'])} skills, "
                     f"{profile['experience_years']:.0f} yrs experience")

        # Decision step: how much to trust extracted skills?
        if len(profile["skills"]) < 3:
            w = 1.0
            trace.append(f"{self.name}: few skills detected -> relying only on semantic matching of full resume text")
        else:
            w = 0.7
            trace.append(f"{self.name}: enough skills detected -> hybrid score (70% semantic + 30% skill overlap)")

        results = self.matcher.run(profile, top_k=top_k, w_semantic=w, location=location)
        trace.append(f"{self.matcher.name}: ranked {len(self.matcher.jobs)} jobs using {self.matcher.backend}")

        gaps = [self.gap.run(profile, row) for _, row in results.iterrows()]
        trace.append(f"{self.gap.name}: analysed skill gaps for top {len(gaps)} jobs")

        return {"profile": profile, "results": results, "gaps": gaps, "trace": trace,
                "mode": "rule-based", "summary": None}


# --------------------------------------------------------------------------
# Agent 4b: LLM-driven Orchestrator (plans its own steps, ReAct style)
# --------------------------------------------------------------------------
class PlannerOrchestrator:
    """The LLM decides which tool to call next, observes the result, and decides again.
    Falls back to the rule-based Orchestrator when no API key is set or the LLM fails."""
    name = "LLM Orchestrator Agent"
    MAX_STEPS = 6

    PROMPT = """You are the Orchestrator of a job-recommendation system. Decide the next step.
Tools:
1. parse_resume()  - extract skills, education and experience from the resume
2. match_jobs(strategy)  - rank jobs. strategy = "hybrid" (skills + semantic, best when many skills were found) or "semantic_only" (use when few skills were found)
3. analyze_skill_gaps()  - find matched and missing skills for the recommended jobs
4. finish(summary)  - stop. summary = 2-3 sentences of career advice for the candidate, based only on the observations below
Rules: parse_resume must run first; match_jobs before analyze_skill_gaps; finish only after analyze_skill_gaps.
Reply with ONE JSON object and nothing else: {{"thought": "<short reason>", "action": "<tool name>", "args": {{}}}}

Resume length: {n} characters.
Observations so far:
{obs}

Next step?"""

    def __init__(self, jobs: pd.DataFrame, llm=None):
        from llm import LLM
        self.base = Orchestrator(jobs)
        self.parser, self.matcher, self.gap = self.base.parser, self.base.matcher, self.base.gap
        self.llm = llm if llm is not None else LLM()

    # ---- tools -------------------------------------------------------
    def _tool(self, name, args, st, text, top_k, location):
        if name == "parse_resume":
            st["profile"] = self.parser.run(text)
            p = st["profile"]
            return (f"found {len(p['skills'])} skills ({', '.join(p['skills'][:8]) or 'none'}), "
                    f"{p['experience_years']:.0f} years experience, education: {', '.join(p['education']) or 'n/a'}")
        if name == "match_jobs":
            if not st["profile"]:
                return "ERROR: call parse_resume first"
            strategy = args.get("strategy", "hybrid")
            w = 1.0 if strategy == "semantic_only" else 0.7
            st["results"] = self.matcher.run(st["profile"], top_k=top_k, w_semantic=w, location=location)
            r = st["results"]
            if r.empty:
                return f"no jobs found for location filter '{location}'"
            return f"strategy={strategy}; top jobs: " + "; ".join(
                f"{t} ({s})" for t, s in zip(r["title"].head(3), r["match_score"].head(3)))
        if name == "analyze_skill_gaps":
            if st["results"] is None:
                return "ERROR: call match_jobs first"
            st["gaps"] = [self.gap.run(st["profile"], row) for _, row in st["results"].iterrows()]
            counts = {}
            for g in st["gaps"]:
                for m in g["missing"]:
                    counts[m] = counts.get(m, 0) + 1
            top = sorted(counts.items(), key=lambda x: -x[1])[:5]
            return "most common missing skills: " + (", ".join(f"{k} ({v} jobs)" for k, v in top) or "none")
        return f"ERROR: unknown tool '{name}'"

    # ---- main loop ---------------------------------------------------
    def _plan(self, text, top_k, location):
        from llm import parse_json_object
        st = {"profile": None, "results": None, "gaps": None}
        trace, obs, summary = [], [], None
        for step in range(1, self.MAX_STEPS + 1):
            reply = self.llm.complete(self.PROMPT.format(n=len(text), obs="\n".join(obs) or "(none yet)"))
            act = parse_json_object(reply)
            tool, args = act.get("action", ""), act.get("args") or {}
            trace.append(f"Step {step} | thought: {act.get('thought', '')} | action: {tool}({', '.join(f'{k}={v!r}' for k, v in args.items() if k != 'summary')})")
            if tool == "finish":
                summary = args.get("summary") or act.get("summary")
                break
            result = self._tool(tool, args, st, text, top_k, location)
            obs.append(f"{tool} -> {result}")
            trace.append(f"        observation: {result}")
        # safety net: make sure every stage ran even if the LLM stopped early
        if st["profile"] is None:
            self._tool("parse_resume", {}, st, text, top_k, location)
            trace.append("Safety net: parse_resume run by default")
        if st["results"] is None:
            self._tool("match_jobs", {}, st, text, top_k, location)
            trace.append("Safety net: match_jobs run by default")
        if st["gaps"] is None:
            self._tool("analyze_skill_gaps", {}, st, text, top_k, location)
            trace.append("Safety net: analyze_skill_gaps run by default")
        return {"profile": st["profile"], "results": st["results"], "gaps": st["gaps"],
                "trace": trace, "mode": "llm-driven", "summary": summary}

    def run(self, resume_text: str, top_k: int = 5, location: str = "", use_llm: bool = True) -> dict:
        if not (use_llm and self.llm.available):
            out = self.base.run(resume_text, top_k=top_k, location=location)
            out["trace"].insert(0, "LLM orchestration off or no API key -> using rule-based orchestration")
            return out
        try:
            return self._plan(resume_text, top_k, location)
        except Exception as e:  # network error, bad JSON, wrong model name ...
            out = self.base.run(resume_text, top_k=top_k, location=location)
            out["trace"].insert(0, f"LLM orchestration failed ({type(e).__name__}: {str(e)[:120]}) -> fell back to rule-based")
            return out
