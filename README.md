# 🎓 ML Mentor AI

**Your Personal AI Machine Learning Instructor**
*Learn. Build. Get Feedback. Become an ML Engineer.*

ML Mentor AI is an AI-powered machine-learning school for beginners, data-science students, career changers, undergraduates and AfriCDSA learners. It runs entirely on **Streamlit Cloud**, with **Supabase** (PostgreSQL + Storage) for data and files and **OpenAI** for the AI instructor and notebook reviews.

## What learners can do

1. **Onboard:** enter a name, a learning goal and an experience level, then take a 12-question **readiness check** (Python, Statistics, Machine Learning).
2. **Get a personalised learning path**, with plain-language reasons, and a **Student ID** (`MLA-2026-0001`) to resume on any device.
3. **Learn with the AI Instructor.** It knows your current path, module, lesson and level, teaches Socratically (I DO → WE DO → YOU DO), and stays on the lesson.
4. **Generate synthetic datasets:** 13 domains (Healthcare, Agriculture, Finance, Education, Retail, Monitoring & Evaluation, linked Baseline/Midline/Endline surveys, Food Security, Livelihoods, WASH, Maternal Health) × 3 difficulties × 100–5000 rows. Each includes missing values, outliers, duplicates, categorical features, a target, a project description and learning objectives. CSVs are saved to Supabase Storage.
5. **Upload notebooks** for review. A deterministic static analysis (cells, train/test split, model training, metrics, visualisations, leakage) runs first; then OpenAI grades six criteria (Knowledge, Coding, Data Cleaning, Modeling, Documentation, Visualization) and returns a score, strengths, weaknesses and a recommended lesson. The notebook, report and metadata are saved to Supabase.
6. **Track progress:** completion %, current level, lessons, datasets, notebook submissions, skill badges and milestones, with Plotly charts.

The curriculum has 5 paths (Python Foundations, Data Analysis, Machine Learning, Deep Learning, AI Engineering), 23 modules and 30 lessons, each with exercises, outcomes and resources.

---

## Quick start (VS Code)

```bash
cd ml_mentor_ai
python -m venv .venv
.venv\Scripts\activate                 # macOS/Linux: source .venv/bin/activate
pip install -r requirements-dev.txt
copy .streamlit\secrets.toml.example .streamlit\secrets.toml   # macOS/Linux: cp …
streamlit run app.py                   # or Run and Debug → "Run ML Mentor AI (Streamlit)"
pytest                                 # or the VS Code Testing panel
```

The app runs end to end **even before you add secrets**:
- With no Supabase secrets it runs in **demo mode**: an in-memory store with the same API, which loses data on restart.
- With no OpenAI key it runs in **offline AI mode**: the instructor teaches from the curriculum and reviews use the static analysis.

Banners show when either mode is active. **Supabase setup and Streamlit Cloud deployment are covered step by step in [DEPLOYMENT.md](DEPLOYMENT.md).**

## Secrets

All credentials come from `st.secrets` (`.streamlit/secrets.toml` locally, **App settings → Secrets** on Streamlit Cloud). Nothing is hard-coded.

| Name | Required | Purpose |
|---|---|---|
| `OPENAI_API_KEY` | For AI features | AI Instructor and notebook reviews |
| `SUPABASE_URL` | For persistence | `https://<project-ref>.supabase.co` |
| `SUPABASE_KEY` | For persistence | The **secret** (`sb_secret_…`) or legacy `service_role` key, used server-side only |
| `OPENAI_MODEL` | No | Defaults to `gpt-4o-mini` |

## Folder structure

```text
ml_mentor_ai/
├── app.py                         # Entry point: onboarding until a student_id exists, then 6-page navigation
├── requirements.txt               # streamlit, supabase, openai, pandas, numpy, plotly, nbformat
├── requirements-dev.txt           # + pytest
├── pytest.ini
├── README.md
├── DEPLOYMENT.md                  # Supabase + GitHub + Streamlit Cloud, step by step
├── .gitignore
├── .streamlit/
│   ├── config.toml                # Theme, 5 MB upload limit
│   └── secrets.toml.example       # OPENAI_API_KEY, SUPABASE_URL, SUPABASE_KEY
├── .vscode/                       # Run/debug configs, pytest integration, recommended extensions
├── assets/
│   ├── logo.svg
│   └── sample_notebook.ipynb      # Try the Notebook Reviewer with this
├── curriculum/
│   └── machine_learning.json      # All 5 paths: modules, lessons, exercises, outcomes, resources
├── database/
│   ├── schema.sql                 # Tables, sequential student_id allocator, RLS, storage buckets
│   ├── supabase_client.py         # Reads st.secrets, creates the client, demo-mode fallback
│   ├── memory_client.py           # In-memory Supabase stand-in (demo mode and tests)
│   └── models.py                  # All CRUD: profiles, progress, reviews, datasets, Storage files
├── components/
│   ├── session.py                 # Session-state identity contract (student_id, name, goal, level, path)
│   ├── onboarding.py              # Onboarding wizard + readiness check + Student ID; resume by ID
│   └── ui.py                      # Shared styling, banners, static-analysis panel, review report
├── services/
│   ├── curriculum_manager.py      # Lesson retrieval, goals, path/module/overall progress
│   ├── readiness_assessment.py    # Placement questions → level + recommended path + reasons
│   ├── prompts.py                 # All LLM prompt templates
│   ├── openai_client.py           # OpenAI client from st.secrets
│   ├── ai_instructor.py           # Lesson-aware Socratic tutor (streaming)
│   ├── dataset_generator.py       # Mess injection, generation, summaries, CSV bytes
│   ├── domain_template.py         # DomainTemplate type
│   ├── templates_general.py       # General domain catalogue
│   ├── templates_development.py   # M&E / development domain catalogue
│   ├── domains_general.py         # Data builders: Healthcare … Retail
│   ├── domains_development.py     # Data builders: survey panel, Food Security, Livelihoods, WASH, Maternal Health
│   ├── static_analysis.py         # Deterministic AST analysis of notebooks
│   ├── notebook_reviewer.py       # Parse → analyse → OpenAI → normalised report
│   ├── progress_tracker.py        # Completion, level, skills, badges, milestones
│   └── progress_charts.py         # Plotly figures for My Progress
├── pages/
│   ├── 1_Home.py
│   ├── 2_Learning_Paths.py
│   ├── 3_AI_Instructor.py
│   ├── 4_Dataset_Lab.py
│   ├── 5_Notebook_Review.py
│   └── 6_My_Progress.py
├── tests/
│   ├── conftest.py                # Fresh in-memory database per test; OpenAI never called
│   ├── test_supabase.py           # IDs, CRUD, Storage, real-SDK request checks, opt-in live test
│   ├── test_dataset_generator.py  # All 13 domains, survey panel, DiD impact, FCS rules
│   ├── test_notebook_reviewer.py  # Parsing, static analysis, analysis-in-prompt, scoring
│   ├── test_progress_tracker.py   # Curriculum, progress %, levels, badges, charts
│   ├── test_ai_instructor.py      # Lesson context and alignment rules reach OpenAI
│   └── test_readiness_assessment.py
├── docs/
│   └── ARCHITECTURE.md            # Architecture, schema ER diagram, service and page flows
├── generated_datasets/            # Kept for layout; files live in Supabase Storage
└── uploads/                       # Kept for layout; files live in Supabase Storage
```

## Database (Supabase)

| Table | Key columns |
|---|---|
| `users_profile` | `student_id` (`MLA-YYYY-NNNN`, allocated atomically by the database), `student_name` (display only), `goal`, `level`, `learning_path`, `recommended_path`, `readiness` (jsonb) |
| `progress` | `student_id`, `path`, `lesson`, `status`, `score`, `reflection`, `updated_at` (unique per student and lesson) |
| `notebook_reviews` | `student_id`, `filename`, `score`, `feedback` (jsonb, incl. static analysis), `notebook_path`, `report_path` |
| `generated_datasets` | `student_id`, `domain`, `difficulty`, `rows`, `dataset_name`, `storage_path` |
| `student_id_counters` | Per-year counter behind `allocate_student_id()` |

Private buckets: `notebooks`, `datasets`, `reports`. Object keys start with the learner's `student_id`.

## Testing

```bash
pytest                       # 200+ tests, about 5 s, no network or secrets needed
```

`test_supabase.py` checks the data layer three ways: against the in-memory backend (which mirrors the schema's constraints and the sequential ID default); against the **real** `supabase-py` SDK through a mocked HTTP transport (exact PostgREST and Storage requests); and, optionally, against your live project (`RUN_LIVE_SUPABASE_TESTS=1`).

## Customising

| Change | Where |
|---|---|
| Lessons, outcomes, exercises | `curriculum/machine_learning.json` (validated at start-up) |
| Learning goals | `GOALS` in `services/curriculum_manager.py` |
| Readiness questions and path thresholds | `QUESTIONS`, `PATH_REQUIREMENTS` in `services/readiness_assessment.py` |
| Teaching voice | `services/prompts.py` |
| Dataset domains | a builder in `domains_*.py` + a `DomainTemplate` in `templates_*.py` |
| Rubric weights | `RUBRIC_WEIGHTS` in `services/notebook_reviewer.py` |
| Badges and milestones | `BADGES`, `MILESTONES` in `services/progress_tracker.py` |

## Security notes (V1)

- There is no login in V1. A learner's Student ID gives access to their progress, and sequential IDs are easy to guess, so **share the Streamlit app privately** (App → Settings → Sharing). Supabase Auth is planned next (see `docs/ARCHITECTURE.md` §8).
- Secrets come only from `st.secrets`; `secrets.toml` is git-ignored. The Supabase secret key stays on the server, and RLS blocks the public key.
- Notebooks are **parsed, never executed**. Uploads are limited to 5 MB and `.ipynb` only.
- Learners can delete their profile, progress and files from **My Progress**, confirming with their Student ID.

## Roadmap

- **V1.1:** Supabase Auth (learners claim their Student ID), per-learner RLS, daily AI usage limits, cached reads.
- **V1.2:** auto-graded lesson quizzes, saved instructor chats, deeper Deep Learning and AI Engineering paths.
- **V2:** an instructor dashboard for cohorts, assignments with fixed-seed datasets, certificates, and a Swahili/French interface.
