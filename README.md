# ML Mentor AI

**Your Personal AI Machine Learning Instructor**
*Learn. Build. Get Feedback. Become an ML Engineer.*

ML Mentor AI is an AI-powered machine-learning school for beginners, data-science students, career changers, undergraduates and AfriCDSA learners. It runs entirely on **Streamlit Cloud**, with **Supabase** (PostgreSQL + Storage) for data and files. AI answers for the instructor and notebook reviews come through one AI gateway: in the pilot, free models on **OpenRouter**, then **NVIDIA**, then the built-in **Offline Mentor**, so learners are never blocked.

## What learners can do

1. **Onboard:** enter a name, a learning goal and an experience level, then take a 12-question **readiness check** (Python, Statistics, Machine Learning).
2. **Get a personalised learning path**, with plain-language reasons, and a **Student ID** (`MLA-2026-0001`) to resume on any device.
3. **Learn with the AI Instructor.** It knows your current path, module, lesson and level, teaches Socratically (I DO → WE DO → YOU DO), and stays on the lesson.
4. **Generate synthetic datasets:** 13 domains (Healthcare, Agriculture, Finance, Education, Retail, Monitoring & Evaluation, linked Baseline/Midline/Endline surveys, Food Security, Livelihoods, WASH, Maternal Health) × 3 difficulties × 100–5000 rows. Each includes missing values, outliers, duplicates, categorical features, a target, a project description and learning objectives. CSVs are saved to Supabase Storage.
5. **Upload notebooks** for review. A deterministic static analysis (cells, train/test split, model training, metrics, visualisations, leakage) runs first; then the AI gateway grades six criteria (Knowledge, Coding, Data Cleaning, Modeling, Documentation, Visualization) and returns a score, strengths, weaknesses and a recommended lesson. The notebook, report and metadata are saved to Supabase.
6. **Complete a real project with a coach (the flagship).** Upload Dataset, Understand, Decide, Explain, Get feedback, Model, Evaluate, Notebook, Portfolio:
   - **Project roadmap** the moment a dataset is uploaded: project title, target, difficulty with reasons, estimated time, a seven-stage workflow with progress, recommended models and learning outcomes.
   - **Project Coach (predict, then compare):** at every stage the learner commits to a choice, an expectation (a number or a category) and a reason before seeing any recommendation, then sees it next to the mentor's choice and the actual result on their data. The comparison can be recorded straight into the Decision Journal.
   - **Project rubric** before export: six weighted categories scored from evidence, the learner's self-assessment next to it, and the three changes that would raise the score most.
   - **Reasoning Growth Dashboard** (My Progress): is reasoning improving, which category is weakest, which decisions are revised most, journal quality and prediction accuracy. All computed locally.
7. **Learn with their own data:** upload a CSV, Excel or Parquet file to the **Dataset Workspace** to see its shape, columns, missing values, summary statistics and distributions. **Learn using this dataset** turns the AI Instructor into a **Dataset Mentor**: it receives the dataset profile, column names and sample rows, and guides the learner through eight steps (columns, data types, missing values, distributions, outliers, feature engineering, model selection, evaluation) using their real columns, e.g. "Let's apply One-Hot Encoding to your `water_source` column."
   - **Decision Journal:** every major choice (target, missing values, duplicates, encoding, scaling, model) is recorded with what the learner chose, why, and what happened after.
     - "What happened" is measured on their data, and each choice gets an assessment from the mentor.
     - The mentor refers back to earlier decisions ("Earlier you decided to use One-Hot Encoding on `water_source`. That choice was appropriate because the variable is nominal").
     - **Reflection scoring:** each reason is scored 0-100 on evidence, reasoning, alternatives considered and expected consequence, with one concrete tip that uses the learner's own columns. Learners can improve a reason and see the score change; earlier wording is kept.
     - **Decision Timeline:** a chart of every decision over time, with revisions linked, and plain-language stories of how choices changed ("Ordinal encoding, then One-hot encoding; the assessment went from May cause problems to Appropriate").
   - **Portfolio Builder:** combines the dataset summary, decision log, cleaning log, EDA, modeling, evaluation and reflections into a professional project. A readiness checklist says what is still missing. The learner writes the problem statement, findings and reflection; the rest is generated. **Build** runs the notebook on their data and exports a GitHub-ready repository: README with figures, an executed publication-quality notebook, a project report, decision and cleaning logs, a data dictionary, `requirements.txt` and `.gitignore`, with the data file optional. Nine automatic publish checks confirm it can go on GitHub without manual editing.
8. **Project Completion Analytics** (Settings, Project Analytics): the funnel from dataset uploaded to portfolio exported, the primary product KPI. Shows where learners stop, completion rate, time to export, and filters by period and dataset source. Aggregate counts only.
9. **Track progress:** completion %, current level, lessons, datasets, notebook submissions, reasoning quality over time, skill badges and milestones, with Plotly charts.

The interface is deliberately calm and professional: no emojis, a **Dark Blue** default theme and a **Light** theme (Settings, Theme), and a **Focus Mode** that hides the sidebar and widens the content. Navigation is grouped into Learn, Practice, Progress and Settings.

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
- With no AI key at all, the **Offline Mentor** answers: the instructor teaches from the curriculum, the dataset profile and the learner's journal, and reviews use the static analysis and rubric.

Banners show when either mode is active. **Supabase setup and Streamlit Cloud deployment are covered step by step in [DEPLOYMENT.md](DEPLOYMENT.md).**

## Secrets

All credentials come from `st.secrets` (`.streamlit/secrets.toml` locally, **App settings → Secrets** on Streamlit Cloud). Nothing is hard-coded.

| Name | Required | Purpose |
|---|---|---|
| `SUPABASE_URL` | For persistence | `https://<project-ref>.supabase.co` |
| `SUPABASE_KEY` | For persistence | The **secret** (`sb_secret_…`) or legacy `service_role` key, used server-side only |
| `ADMIN_PASSWORD` | Recommended | Opens AI Configuration (Settings, System Diagnostics) |
| `AI_PROVIDER_MODE` | No | `FREE_ONLY` (default, the pilot: OpenRouter, NVIDIA, Offline Mentor; never paid), `OFFLINE_ONLY`, `AUTO`, `OPENAI_ONLY`, `OPENROUTER_ONLY`, `GEMINI_ONLY`, `LOCAL_ONLY` |
| `OPENAI_API_KEY`, `OPENAI_MODEL` | No | OpenAI (model default `gpt-4o-mini`); used only when the mode allows it |
| `OPENROUTER_API_KEY`, `OPENROUTER_MODEL` | Pilot | OpenRouter; both required. In FREE_ONLY the model must be free (`...:free` or `openrouter/free`) |
| `NVIDIA_API_KEY`, `NVIDIA_MODEL` | Pilot | NVIDIA NIM; model default `meta/llama-3.3-70b-instruct` |
| `GEMINI_API_KEY`, `GEMINI_MODEL` | No | Gemini; both required |
| `AI_FREE_CHANNELS` | No | Free-tier order; default `openrouter,nvidia` then any optional channel that has a key (see `services/ai_gateway/free_channels.py`) |
| `AI_FAILOVER_SECONDS` | No | Stop trying providers after this many seconds (default 30) |
| `LOCAL_MODEL_URL`, `LOCAL_MODEL` | No | A local OpenAI-compatible server; both required |
| `MONTHLY_AI_BUDGET`, `AI_COST_PER_1K_TOKENS` | No | Cost protection: warn at 80%, OFFLINE_ONLY at 100% |
| `DEBUG_MODE` | No | `true` shows full stack traces in the app (developers only) |
| `ANALYTICS_PASSWORD` | No | Protects Settings, Project Analytics. Recommended for the pilot |

**Something not working?** Open **Settings, System Diagnostics** in the app (green/red checks for secrets, `SELECT 1`, RLS, tables, buckets, provider health and the provider that answered last), then follow [docs/TROUBLESHOOTING.md](docs/TROUBLESHOOTING.md). If every AI provider is unavailable, learners keep working: the Offline Mentor answers, with no error shown.

## Folder structure

```text
ml_mentor_ai/
├── app.py                         # Entry point: onboarding, then grouped navigation (Learn, Practice, Progress, Settings)
├── requirements.txt               # streamlit, supabase, openai, pandas, numpy, plotly, nbformat, openpyxl, pyarrow
├── requirements-dev.txt           # + pytest
├── pytest.ini
├── README.md
├── DEPLOYMENT.md                  # Supabase + GitHub + Streamlit Cloud, step by step
├── .gitignore
├── .streamlit/
│   ├── config.toml                # Dark Blue base theme, 25 MB upload limit, minimal toolbar
│   └── secrets.toml.example       # SUPABASE_URL, SUPABASE_KEY, ADMIN_PASSWORD, AI provider settings
├── .vscode/                       # Run/debug configs, pytest integration, recommended extensions
├── assets/
│   ├── logo.svg
│   ├── favicon.svg
│   └── sample_notebook.ipynb      # Try the Notebook Reviewer with this
├── curriculum/
│   └── machine_learning.json      # All 5 paths: modules, lessons, exercises, outcomes, resources
├── database/
│   ├── migrations/                # migration_001 ... migration_007: every schema change, in order
│   ├── migrator.py                # Lint, list, pending, and build schema.sql from the migrations
│   ├── schema.sql                 # GENERATED from migrations/: one paste sets up a new project
│   ├── supabase_client.py         # Reads st.secrets, creates the client, demo-mode fallback
│   ├── memory_client.py           # In-memory Supabase stand-in (demo mode and tests)
│   ├── core.py                    # Constants, DatabaseError, feature-table availability, storage keys
│   ├── models.py                  # CRUD: profiles, progress, reviews, datasets, Storage files (re-exports the rest)
│   ├── workspace_store.py         # CRUD: uploads, Decision Journal, portfolio projects
│   ├── coach_store.py             # CRUD: stage predictions, rubric self-assessment
│   ├── analytics_store.py         # Project milestone events (recorded once, never raises) and funnel reads
│   ├── errors.py                  # Classifies Supabase/network errors: type, code, HTTP status, cause, fix
│   ├── schema_consistency.py      # Static check: schema.sql vs code (tables, columns, functions, buckets)
│   └── diagnostics.py             # System checks: credentials, SELECT 1, RLS, tables, buckets, AI providers
├── components/
│   ├── session.py                 # Session-state identity contract (student_id, name, goal, level, path)
│   ├── onboarding.py              # Onboarding wizard + readiness check + Student ID; resume by ID
│   ├── theme_manager.py           # Dark Blue / Light design tokens, stylesheet, Focus Mode, chart styling
│   ├── settings.py                # Settings pages: Theme, Reset Session
│   ├── diagnostics_page.py        # Settings, System Diagnostics (green/red health check)
│   ├── decision_journal_ui.py     # Decision Journal section of the Dataset Workspace
│   ├── project_coach_ui.py        # Project roadmap and Project Coach in the Dataset Workspace
│   ├── rubric_ui.py               # Portfolio Builder: rubric tab with self-assessment
│   ├── reasoning_dashboard.py     # My Progress: Reasoning Growth Dashboard
│   ├── ai_config_ui.py            # Diagnostics: Provider Health and admin-only AI Configuration
│   ├── tracking.py                # Records project milestones without interrupting the learner
│   ├── errors.py                  # Error display, DEBUG_MODE, stack traces
│   ├── schema_guard.py            # Startup schema validation against the live database
│   └── ui.py                      # Page headers, cards, tables, charts, notices, review report
├── services/
│   ├── curriculum_manager.py      # Lesson retrieval, goals, path/module/overall progress
│   ├── readiness_assessment.py    # Placement questions → level + recommended path + reasons
│   ├── prompts.py                 # All LLM prompt templates
│   ├── ai_gateway/                # The only route to an AI provider (see docs/ARCHITECTURE.md 4.7)
│   │   ├── gateway.py             # generate() and stream(): failover, then the Offline Mentor
│   │   ├── provider_factory.py    # Modes (default FREE_ONLY) and provider order
│   │   ├── provider_base.py       # Provider interface; OpenAI-compatible implementation
│   │   ├── openai_provider.py, openrouter_provider.py, gemini_provider.py, local_provider.py
│   │   ├── free_channels.py       # Free tier: OpenRouter free models, NVIDIA, optional channels
│   │   ├── offline_provider.py    # Offline Mentor: dataset, journal, roadmap, rubric, reasoning, lesson
│   │   ├── health_monitor.py      # Last success, latency, cooldowns, automatic offline and recovery
│   │   └── cost_tracker.py        # MONTHLY_AI_BUDGET: warn at 80%, OFFLINE_ONLY at 100%
│   ├── ai_instructor.py           # Lesson-aware Socratic tutor (streaming), dataset-aware when a dataset is active
│   ├── dataset_profiler.py        # Read CSV/Excel/Parquet; column kinds, missing, stats, outliers, targets
│   ├── dataset_mentor.py          # 8-step Dataset Journey, lesson-to-column bridge, offline guidance
│   ├── home_feed.py               # Home: recent-activity feed and recommended next step
│   ├── dataset_guidance.py        # Local engine: column explanations, prioritised cleaning plan
│   ├── decision_journal.py        # Decision types, measured outcomes, assessment, mentor recall
│   ├── decision_exports.py        # Code for each decision; project report (.md)
│   ├── reflection_scoring.py      # Rubric for the quality of learner reasoning and outcome notes
│   ├── decision_timeline.py       # Decision Timeline figure and revision stories
│   ├── portfolio_analysis.py      # Data dictionary, cleaning log, plain-language findings, model results
│   ├── notebook_builder.py        # Publication-quality project notebook (9 sections + appendix)
│   ├── notebook_runner.py         # Runs a notebook in-process and keeps outputs and figures
│   ├── portfolio.py               # Readiness checklist, README, GitHub-ready repository zip, model metrics
│   ├── portfolio_publish.py       # Project report and the publish check on the repository zip
│   ├── project_roadmap.py         # Project roadmap: title, target, difficulty, time, stages, models, outcomes
│   ├── project_coach.py           # Predict-then-compare challenges for every stage
│   ├── project_rubric.py          # Evidence-based project rubric and self-assessment comparison
│   ├── reasoning_analytics.py     # Reasoning growth: trend, weakest category, revisions, journal quality
│   ├── release_check.py           # Release verification run from System Diagnostics
│   ├── completion_analytics.py    # Milestones, completion funnel, drop-off, backfill (primary product KPI)
│   ├── ai_errors.py               # Classifies provider errors (quota vs rate limit...), safe logging
│   ├── runtime_config.py          # DEBUG_MODE and other runtime settings
│   ├── dataset_generator.py       # Mess injection, generation, summaries, CSV bytes
│   ├── domain_template.py         # DomainTemplate type
│   ├── templates_general.py       # General domain catalogue
│   ├── templates_development.py   # M&E / development domain catalogue
│   ├── domains_general.py         # Data builders: Healthcare … Retail
│   ├── domains_development.py     # Data builders: survey panel, Food Security, Livelihoods, WASH, Maternal Health
│   ├── static_analysis.py         # Deterministic AST analysis of notebooks
│   ├── notebook_reviewer.py       # Parse → analyse → AI gateway → normalised report
│   ├── progress_tracker.py        # Completion, level, skills, badges, milestones
│   └── progress_charts.py         # Plotly figures for My Progress
├── pages/
│   ├── 1_Home.py
│   ├── 2_Learning_Paths.py
│   ├── 3_AI_Instructor.py
│   ├── 4_Dataset_Lab.py
│   ├── 5_Notebook_Review.py
│   ├── 6_My_Progress.py
│   ├── 7_Dataset_Workspace.py
│   ├── 8_Portfolio.py             # Portfolio Builder
│   └── 9_Project_Analytics.py     # Settings: project completion funnel (aggregate only)
├── tests/
│   ├── conftest.py                # Fresh in-memory database per test; no AI provider called
│   ├── test_supabase.py           # IDs, CRUD, Storage, real-SDK request checks, opt-in live test
│   ├── test_dataset_generator.py  # All 13 domains, survey panel, DiD impact, FCS rules
│   ├── test_notebook_reviewer.py  # Parsing, static analysis, analysis-in-prompt, scoring
│   ├── test_progress_tracker.py   # Curriculum, progress %, levels, badges, charts
│   ├── test_ai_instructor.py      # Lesson context and alignment rules reach OpenAI
│   ├── test_dataset_workspace.py  # Profiler, Dataset Mentor, uploads, Home feed, workspace badges
│   ├── test_ui_standards.py       # Theme tokens, chart styling, no emojis in UI source or docs
│   ├── test_diagnostics.py        # Every failure scenario against the real SDK; credential checks
│   ├── test_schema_consistency.py # schema.sql vs code drift detection; startup schema guard
│   ├── test_ai_resilience.py      # OpenAI failure modes via the real SDK, fallbacks, retry, logging
│   ├── test_decision_journal.py   # Options, outcomes, assessments, mentor recall, exports (notebook runs)
│   ├── test_learning_loop.py      # Reflection scoring, timeline, reason revisions, portfolio storage
│   ├── test_portfolio.py          # Notebook runner, executed notebook, readiness, README, repository zip
│   ├── test_ai_gateway.py         # Modes, failover, recovery, budget, learner safety
│   ├── test_pilot_providers.py    # Pilot: FREE_ONLY, OpenRouter -> NVIDIA -> Offline Mentor, release check 6
│   ├── test_free_channels.py      # Free-tier channels, FREE_ONLY, provider quirks, failover time limit
│   ├── test_completion_analytics.py # Milestones, funnel, recorded once, never raises, backfill, paging
│   ├── test_project_coach.py      # Roadmap, predict-then-compare, rubric, growth analytics, publish and release checks
│   ├── test_migrations.py         # Migration lint, schema.sql is current, pending, optional real Postgres
│   └── test_readiness_assessment.py
├── docs/
│   ├── ARCHITECTURE.md            # Architecture, schema ER diagram, service and page flows
│   ├── MIGRATIONS.md              # How schema changes are made and applied
│   ├── PILOT_TESTING.md           # How to run the learner pilot and read the funnel
│   ├── RELEASE_NOTES.md           # This release: verification steps, changes, points for review
│   └── TROUBLESHOOTING.md         # Deployment troubleshooting: causes, SQL checks, fixes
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
| `decision_journal` | `student_id`, `upload_id`, `decision_type`, `subject`, `choice`, `reason`, `outcome`, `details` (jsonb: measured outcome, assessment). Feature table for the Decision Journal |
| `uploaded_datasets` | `student_id`, `filename`, `file_format`, `rows`, `columns`, `profile` (jsonb), `journey_stage` (0-7), `storage_path`. Learners' own files for the Dataset Workspace; separate from `generated_datasets` (Dataset Lab). A feature table: if it is missing, only the Workspace is disabled |
| `portfolio_projects` | `student_id`, `upload_id` (unique), `title`, `problem_statement`, `audience`, `key_findings`, `limitations`, `next_steps`, `what_i_learned`. Feature table for the Portfolio Builder |
| `stage_predictions` | `student_id`, `upload_id`, `stage`, `challenge`, `subject`, `predicted_choice`, `expectation`, `reason`, `mentor_choice`, `actual`, `matched`, `details` (jsonb). Feature table for the Project Coach (migration 005). `portfolio_projects.self_assessment` (jsonb) holds the rubric self-ratings |
| `project_events` | `student_id`, `project_key`, `upload_id`, `event`, `details`, `created_at`; unique per (project, milestone). Feature table for Project Analytics (migration 006) |
| `student_id_counters` | Per-year counter behind `allocate_student_id()` |
| `schema_migrations` | Which migrations this database has applied |

Private buckets: `notebooks`, `datasets`, `reports`, `workspace`. Object keys start with the learner's `student_id`.

**Schema changes are migrations** in `database/migrations/`. A new project runs `schema.sql` once (generated from the migrations). An existing project applies only what is pending: **System Diagnostics** lists it and shows the SQL to copy. Learner data is never deleted. See [docs/MIGRATIONS.md](docs/MIGRATIONS.md).

## Testing

```bash
pytest                       # about 535 tests, under 15 s, no network or secrets needed
python -m database.schema_consistency   # migrations vs code: tables, columns, functions, buckets
python -m database.migrator check       # migration rules, and schema.sql matches the migrations
```

`test_supabase.py` checks the data layer three ways: against the in-memory backend (which mirrors the schema's constraints and the sequential ID default); against the **real** `supabase-py` SDK through a mocked HTTP transport (exact PostgREST and Storage requests); and, optionally, against your live project (`RUN_LIVE_SUPABASE_TESTS=1`).

## Customising

| Change | Where |
|---|---|
| Lessons, outcomes, exercises | `curriculum/machine_learning.json` (validated at start-up) |
| Learning goals | `GOALS` in `services/curriculum_manager.py` |
| Readiness questions and path thresholds | `QUESTIONS`, `PATH_REQUIREMENTS` in `services/readiness_assessment.py` |
| Teaching voice | `services/prompts.py` |
| Theme colours | `THEMES` in `components/theme_manager.py` (and `[theme]` in `.streamlit/config.toml` for Dark Blue) |
| Dataset Journey steps | `JOURNEY` in `services/dataset_mentor.py` |
| Dataset domains | a builder in `domains_*.py` + a `DomainTemplate` in `templates_*.py` |
| Rubric weights | `RUBRIC_WEIGHTS` in `services/notebook_reviewer.py` |
| Badges and milestones | `BADGES`, `MILESTONES` in `services/progress_tracker.py` |

## Security notes (V1)

- There is no login in V1. A learner's Student ID gives access to their progress, and sequential IDs are easy to guess, so **share the Streamlit app privately** (App → Settings → Sharing). Supabase Auth is planned next (see `docs/ARCHITECTURE.md` §8).
- Secrets come only from `st.secrets`; `secrets.toml` is git-ignored. The Supabase secret key stays on the server, and RLS blocks the public key.
- Notebooks are **parsed, never executed** (5 MB, `.ipynb` only). Workspace datasets are read with pandas only (25 MB; CSV, Excel, Parquet). Ask learners not to upload personal data.
- Learners can delete their profile, progress and files from **My Progress**, confirming with their Student ID.

## Roadmap

- **V1.1:** Supabase Auth (learners claim their Student ID), per-learner RLS, daily AI usage limits, cached reads.
- **V1.2:** auto-graded lesson quizzes, saved instructor chats, deeper Deep Learning and AI Engineering paths.
- **V2:** an instructor dashboard for cohorts, assignments with fixed-seed datasets, certificates, and a Swahili/French interface.
