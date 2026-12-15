# ML Mentor AI: V1 Architecture (Approved)

| Layer | Technology |
|---|---|
| Frontend & hosting | Streamlit Cloud |
| Application logic | Python (`services/`) |
| Database | Supabase PostgreSQL |
| File storage | Supabase Storage |
| AI | OpenAI API |
| Notebook parsing | nbformat (+ Python `ast` for static analysis) |
| Visualisation | Plotly |
| Data processing | pandas / NumPy |

**No authentication in V1.** Onboarding generates a **Student ID** (`MLA-YYYY-NNNN`), which is the identity key for every table, file and internal reference. `student_name` is for display only. Supabase Auth comes in a later release (§8).

---

## 1. Final architecture

```mermaid
flowchart LR
    subgraph Browser["Learner's browser"]
        U((Learner))
    end

    subgraph SC["Streamlit Cloud (single Python process per app)"]
        direction TB
        APP["app.py<br/>navigation"]
        ONB["components/onboarding.py<br/>about you → readiness check<br/>→ results → Student ID"]
        SS[["st.session_state<br/>student_id · student_name · goal · level<br/>learning_path · chats · active_dataset<br/>theme · focus_mode"]]
        THM["components/theme_manager.py<br/>Dark Blue / Light · Focus Mode"]
        PAGES["pages/1-7 + Settings"]
        SVC["services/<br/>ai_instructor · dataset_mentor · dataset_profiler<br/>notebook_reviewer · static_analysis<br/>dataset_generator · templates_* · domains_*<br/>readiness_assessment · progress_tracker · progress_charts<br/>home_feed · curriculum_manager · prompts · ai_gateway/"]
        DBL["database/<br/>models.py (all data access)<br/>supabase_client.py (connection)"]
        CUR[["curriculum/machine_learning.json<br/>(all 5 paths)"]]
    end

    subgraph SB["Supabase"]
        PG[("PostgreSQL<br/>users_profile · progress · notebook_reviews<br/>generated_datasets · uploaded_datasets")]
        ST[("Storage (private buckets)<br/>notebooks · datasets · reports · workspace")]
    end

    OAI(["OpenAI API"])
    SEC{{"st.secrets<br/>SUPABASE_URL · SUPABASE_KEY<br/>AI_PROVIDER_MODE · provider keys"}}

    U <-->|HTTPS / websocket| APP
    APP --> ONB --> SS
    APP --> THM
    APP --> PAGES
    PAGES --> SVC
    PAGES --> DBL
    SVC --> CUR
    SVC --> DBL
    SVC --> OAI
    DBL -->|PostgREST| PG
    DBL -->|Storage API| ST
    SEC -.-> SVC
    SEC -.-> DBL
```

**Principles**

1. **Everything runs inside Streamlit Cloud.** There is no Docker, FastAPI, Redis, Celery or separate backend.
2. **Layering:** pages handle screens only; `services/` holds the logic; `database/models.py` is the only code that talks to Supabase.
3. **One identity key:** `student_id` (`MLA-YYYY-NNNN`) is used in every table, foreign key and storage path. Names are never used as keys.
4. **Deterministic before generative:** the readiness assessment and notebook static analysis are pure Python and are computed first. The LLM receives their results as facts.
5. **Secrets only from `st.secrets`.** The Supabase key stays server-side.
6. **Nothing is stored permanently on local disk.** Files are processed in memory and stored in Supabase Storage.
7. **Calm, professional interface:** no emojis anywhere; two themes (Dark Blue default, Light) from one set of design tokens; typography and whitespace instead of borders and badges (§4.7). A test fails the build if an emoji appears in UI source, curriculum or docs.
8. **Graceful degradation:** with no OpenAI key, the app uses curriculum-based and rule-based fallbacks. With no Supabase secrets, it runs in a labelled **demo mode** (an in-memory store with the same API).

---

## 2. Identity: the Student ID

| Property | Value |
|---|---|
| Format | `MLA-YYYY-NNNN`, e.g. `MLA-2026-0001`, `MLA-2026-0002`, … (continues as `MLA-2026-10000` after 9999) |
| `YYYY` | UTC year of onboarding; numbering restarts at 0001 each year |
| Generation | **In the database:** `users_profile.student_id` defaults to `allocate_student_id()`, which atomically increments a per-year row in `student_id_counters` (`INSERT … ON CONFLICT DO UPDATE … RETURNING`). Concurrent onboardings can never receive the same number; 40 parallel inserts were tested. |
| Enforcement | `CHECK (student_id ~ '^MLA-[0-9]{4}-[0-9]{4,}$')` and `UNIQUE` in Postgres; only `service_role` may execute the allocator |
| Input tolerance | `normalize_student_id` accepts `mla 2026 0001`, `MLA20260001`, `MLA-2026-1` and similar |
| Display name | `student_name` is validated but **not unique**, so two learners can share a name |

Returning learners resume by entering their Student ID. It works like a short access code, so learners are told to keep it safe (§7).

---

## 3. Supabase schema

The source of truth is the ordered migrations in [`database/migrations/`](../database/migrations/). [`database/schema.sql`](../database/schema.sql) is generated from them (`python -m database.migrator build`) so a new project needs one paste. Both have been validated on PostgreSQL 16 and are idempotent. The workflow is in [MIGRATIONS.md](MIGRATIONS.md).

```mermaid
erDiagram
    users_profile ||--o{ progress : "student_id"
    users_profile ||--o{ notebook_reviews : "student_id"
    users_profile ||--o{ generated_datasets : "student_id"
    users_profile ||--o{ uploaded_datasets : "student_id"
    uploaded_datasets ||--o{ decision_journal : "upload_id"

    users_profile {
        bigint id PK
        text student_id UK "MLA-YYYY-NNNN (CHECK)"
        text student_name "display only"
        text goal
        text level "Beginner | Intermediate | Advanced"
        text learning_path "active path"
        text recommended_path "from readiness assessment"
        jsonb readiness "skills, level, reasons..."
        timestamptz created_at
        timestamptz updated_at
    }
    progress {
        bigint id PK
        text student_id FK
        text path
        text lesson "UNIQUE(student_id, lesson)"
        text status "in_progress | completed"
        int score "0-100"
        text reflection
        timestamptz updated_at
    }
    notebook_reviews {
        bigint id PK
        text student_id FK
        text filename
        int score "0-100"
        jsonb feedback "report incl. static analysis"
        text notebook_path "Storage key"
        text report_path "Storage key"
        timestamptz created_at
    }
    generated_datasets {
        bigint id PK
        text student_id FK
        text domain
        text difficulty
        int rows
        text dataset_name "includes _seedNNNN"
        text storage_path "Storage key"
        timestamptz created_at
    }
    uploaded_datasets {
        bigint id PK
        text student_id FK
        text filename
        text file_format "csv | excel | parquet"
        int rows
        int columns
        jsonb profile "dataset_profiler output"
        int journey_stage "0-7, Dataset Journey step"
        text storage_path "Storage key"
        timestamptz created_at
        timestamptz updated_at
    }
    decision_journal {
        bigint id PK
        text student_id FK
        bigint upload_id FK
        text decision_type "target | missing_values | duplicates | encoding | scaling | model"
        text subject "column, or empty for the whole dataset"
        text choice "what the learner chose"
        text reason "why"
        text outcome "learner's note on what happened after"
        jsonb details "measured outcome, assessment, previous choice"
        timestamptz created_at
        timestamptz updated_at
    }
```

Foreign keys use `ON DELETE CASCADE`, so deleting a profile removes the learner's rows. RLS is enabled with no policies, so the public key can access nothing.

| Bucket (private) | Object key |
|---|---|
| `notebooks` | `<student_id>/<UTC timestamp>_<filename>.ipynb` |
| `reports` | `<student_id>/<UTC timestamp>_<filename>_review.md` |
| `datasets` | `<student_id>/<UTC timestamp>_<dataset_name>.csv` |
| `workspace` | `<student_id>/<UTC timestamp>_<filename>` (learner's own CSV, Excel or Parquet) |

`portfolio_projects` (migration 004) holds the learner-written parts of a portfolio project, one row per uploaded dataset (`upload_id` unique, cascades with the upload). `schema_migrations` records applied versions.

**Upgrading an existing project:** apply the pending migrations listed by System Diagnostics. They only add tables, columns, indexes, functions and buckets; a linter rejects any statement that could delete data. The upgrade from the previous release's `schema.sql` was tested on PostgreSQL 16 with learner data: every row and Student ID was preserved and allocation continued at the next number.

---

## 4. Service interaction diagram

### 4.1 Dependencies

```mermaid
flowchart TB
    subgraph UI
        ONB[onboarding wizard]
        H[1_Home] & LP[2_Learning_Paths] & AI[3_AI_Instructor] & DL[4_Dataset_Lab] & NR[5_Notebook_Review] & MP[6_My_Progress]
    end
    subgraph Services
        RA[readiness_assessment]
        CM[curriculum_manager]
        PT[progress_tracker]
        AIS[ai_instructor]
        SA[static_analysis]
        NRS[notebook_reviewer]
        DG[dataset_generator]
        DD[domains_development]
        PR[prompts]
        OC[ai_gateway]
    end
    subgraph Database
        M[models]
        SBC[supabase_client]
    end

    ONB --> RA & M
    RA --> CM
    H --> PT & CM
    LP --> PT & CM
    AI --> AIS & PT & CM
    DL --> DG & M
    NR --> SA & NRS & PT & M
    MP --> PT & RA & M
    PT --> M & CM
    AIS --> CM & PR & OC
    NRS --> SA & CM & PR & OC
    DG --> DD
    M --> SBC --> SUPA[(Supabase)]
    OC --> OPENAI([OpenAI])
```

### 4.2 Onboarding and the Learning Readiness Assessment

```mermaid
sequenceDiagram
    autonumber
    actor L as Learner
    participant W as onboarding wizard
    participant R as readiness_assessment
    participant M as models
    participant S as Supabase
    L->>W: name, goal, experience level
    W->>L: 12 questions (Python 4 · Statistics 4 · ML 4), each with "I don't know yet"
    L->>W: answers
    W->>R: assess(answers, experience, goal)
    R-->>W: skill %, placement level, recommended path, reasons
    W->>L: results + path choice (recommended pre-selected)
    L->>W: Create my Student ID
    W->>M: create_profile(name, goal, level, path, recommended_path, readiness)
    M->>S: probe ID → insert users_profile (retry on collision)
    W->>L: shows MLA-YYYY-NNNN, then "I've saved it" → Start learning
```

**Recommendation rules** (deterministic, in `readiness_assessment.py`):

| Path | Needs |
|---|---|
| Python Foundations | (none) |
| Data Analysis | Python ≥ 50% |
| Machine Learning | Python ≥ 50%, Statistics ≥ 50% |
| Deep Learning | Python ≥ 75%, Statistics ≥ 50%, ML ≥ 75% |
| AI Engineering | Python ≥ 75%, ML ≥ 50% |

The assessment starts from the path that matches the learner's **goal** and walks back to the first prerequisite they haven't met: a Python gap leads to Python Foundations, a Statistics gap to Data Analysis, and an ML gap to Machine Learning. Every step back produces a plain-language reason, for example *"Machine Learning works best with Statistics at 50%+; you scored 25%, so we start with Data Analysis."*

**Placement level:** the measured level (from scores) is clamped to within one step of the self-reported **experience level**. Learners can retake the assessment from My Progress.

### 4.3 Lesson-aware AI Instructor

The chat always has a lesson in focus. It defaults to the learner's current lesson: the one in progress, otherwise the next one in their active path. Each request's system prompt contains:

```text
LEARNER            name · level · goal
CURRENT LEARNING CONTEXT
  Learning path:   Machine Learning (2/14 lessons completed)
  Module 3 of 11:  Encoding
  Lesson 5 of 14:  One-Hot Encoding [in progress]
  Objective, I DO explanation, WE DO example code, YOU DO task, reflection question
  Earlier lessons in this path / Coming later in this path
LESSON ALIGNMENT RULES
  1 keep every answer on this lesson's objective
  2 only build on earlier lessons; name (don't teach) later concepts
  3 off-lesson questions: answer in 2-3 sentences, then connect back
  4 use the lesson's own example/task as the backbone of WE DO / YOU DO
  5 when the objective is met, suggest completing the lesson and moving to <next lesson>
```

Conversation memory is kept in `st.session_state["chats"][lesson_id]`, with one thread per lesson for the session.

### 4.4 Notebook review: deterministic first, then the LLM

```mermaid
sequenceDiagram
    autonumber
    actor L as Learner
    participant P as 5_Notebook_Review
    participant A as static_analysis
    participant R as notebook_reviewer
    participant O as OpenAI
    participant M as models
    L->>P: upload .ipynb
    P->>R: parse_notebook (nbformat, in memory)
    P->>A: analyze_notebook (Python ast, never executed)
    A-->>P: structure · documentation · workflow (cells per step) · risks
    P-->>L: Step 1 panel: counts, 12-step checklist, leakage warning
    L->>P: Get feedback
    P->>R: review_notebook(parsed, analysis)
    R->>O: prompt = rubric + STATIC ANALYSIS JSON + notebook text
    O-->>R: rubric scores + feedback (JSON mode)
    R->>R: normalise, weighted score
    P->>M: save_review (report incl. analysis, files → Storage)
```

**What the static analysis detects** (with the cells where it found each one):

| Group | Detections |
|---|---|
| Structure | markdown, code, executed and unexecuted cells; cells with errors; lines of code; functions defined |
| Documentation | title, headings, section titles, word count, markdown ratio, conclusion |
| Workflow | data loading, inspection, missing values, duplicates, outliers, category cleaning, encoding, scaling, **train_test_split** (test_size, stratify, random_state), cross-validation, pipeline, **model training** (estimators, `.fit` calls; transformer fits are excluded), **evaluation** (metrics used), **visualisation** (plot calls, image outputs, libraries) |
| Risks | **possible leakage** (a scaler, encoder or imputer fitted before the split, named by cell), errors, unexecuted cells, cells that wouldn't parse |

The analysis uses the AST, so text in comments or strings never counts as a detection. Cells with `%magic` lines are cleaned before parsing, and invalid Python falls back to regular expressions. The prompt tells the LLM to treat these results as facts and to grade quality on top of them.

### 4.5 Dataset Lab domains

| Group | Domains | Targets |
|---|---|---|
| General | Healthcare, Agriculture, Finance, Education, Retail | readmission · yield · default · score · churn |
| M&E and Development | Monitoring & Evaluation | endline income |
| | **Baseline Survey** | food insecure (0/1) |
| | **Midline Survey** | adopted improved practices (0/1) |
| | **Endline Survey** | monthly income (KES) |
| | **Food Security** | FCS category: Poor / Borderline / Acceptable (multiclass) |
| | **Livelihoods** | monthly income (KES) |
| | **WASH** | child diarrhoea in the last 2 weeks (0/1) |
| | **Maternal Health** | facility delivery (0/1) |

**Linked survey panel:** Baseline, Midline and Endline draw from one household panel seeded by the dataset seed. **The same seed gives the same households across rounds.** Follow-up rounds have realistic attrition (6% at midline, 11% at endline) plus replacement households, and treatment households receive a built-in income effect, so a difference-in-differences analysis recovers a positive impact. The Lab always shows the seed it used and puts it in the file name.

### 4.6 Dataset Workspace and the AI Dataset Mentor

```mermaid
sequenceDiagram
    participant L as Learner
    participant W as 7 · Dataset Workspace
    participant P as dataset_profiler
    participant M as models
    participant I as 3 · AI Instructor
    participant DM as dataset_mentor
    participant O as OpenAI
    L->>W: upload CSV / Excel / Parquet (or sample, or Dataset Lab file)
    W->>P: read_dataset + profile_dataset (in memory)
    P-->>W: kinds, missing, stats, IQR outliers, targets, warnings, sample rows
    L->>W: Learn using this dataset
    W->>M: save_upload (file → workspace bucket, profile → uploaded_datasets)
    W->>I: active_dataset = {id, filename, profile, stage}
    I->>DM: dataset_context(profile, stage, lesson)
    DM-->>I: profile text + journey step + lesson-to-column bridge + mentor rules
    I->>O: system prompt = lesson context + dataset context
    L->>I: Next step
    I->>M: set_upload_stage (0-7)
```

* **Profiler** (`services/dataset_profiler.py`): reads up to 25 MB, auto-detects CSV delimiters and encodings, infers each column's kind (numeric, numbers stored as text, categorical, boolean, datetime, identifier, text), and finds likely targets from name hints and position. It detects the target of all 13 Dataset Lab domains correctly (tested).
* **Dataset Journey** (`services/dataset_mentor.py`): eight steps, each with a goal and a Socratic opening question. The step is saved per upload, so the learner resumes where they stopped.
* **Lesson-to-dataset bridge:** maps the current lesson onto real columns, e.g. One-Hot Encoding becomes "`water_source` (4 values)". The mentor's opening line is "Let's explore your dataset together."
* **Offline mode:** without an OpenAI key, each step returns dataset-specific guidance and runnable code using the learner's file name and columns.
* The Dataset Lab's "Learn using this dataset" button opens a generated dataset in the Workspace, so practice data and real data follow the same journey.

### 4.6.1 Decision Journal

`decision_journal` holds one row per learner decision on a dataset. It is append-only: a revised decision is a new row, so learners can see how their thinking changed.

* **Decision types:** six, defined in `services/decision_journal.py`: target, missing values, duplicates, encoding, scaling, model. The options offered come from the profile, e.g. median/mean only for numeric columns, and classifiers only for a categorical target.
* **What is stored:** for each decision, the choice, the learner's reason (required), and what happened after. "What happened after" has two parts: a **measured outcome** computed on the learner's data (rows removed, values filled, indicator columns created, class balance, the majority-class baseline to beat) and the learner's own note, added later.
* **Assessment:** each decision gets a deterministic verdict (appropriate / worth revisiting / may cause problems) with a reason. Examples: one-hot on a nominal column, ordinal encoding on a nominal one, mean imputation of a skewed column, scaling judged against the chosen model. It is shown only after the learner records the decision, so they commit to their reasoning first.
* **Mentor recall:**
  - The AI system prompt includes the journal with rules to refer back, e.g. "Earlier you decided to use One-Hot Encoding on water_source. That choice was appropriate because the variable is nominal".
  - The dataset welcome message recalls the latest decision.
  - The fallback mentor answers with the same recap sentences.
* **Exports** (`services/decision_exports.py`):
  - **Notebook:** a self-documenting notebook in pipeline order, with a Markdown cell (choice, why, what happened, assessment, revisions) before each code cell, plus reflection questions. Generated notebooks were executed end to end for every Dataset Lab domain with 12 decision mixes (156 runs).
  - **Report:** a Markdown project report with the decision table, decision log, open issues and reflection questions.
* **Progress:** decisions appear in Home's recent activity. The Decision Maker badge needs a reasoned decision in all six categories.

### 4.6.2 Reflection scoring and the Decision Timeline

* **Reflection scoring** (`services/reflection_scoring.py`) is a deterministic rubric, so scores are explainable, instant and free. A reason is scored 0-3 on four criteria: **evidence** (facts from the data: column names, numbers, data terms), **reasoning** (connectives and concepts relevant to the decision type), **alternatives** (naming or rejecting another option) and **consequence** (what the learner expects and how they will check it). Very short reasons are capped. Levels: Emerging, Developing, Proficient, Strong. Outcome notes are scored on observation, interpretation, comparison and next step.
* Each score comes with one tip targeting the weakest criterion, using the learner's own data ("Add a fact from your data, for example: `water_source` has 9.1% missing").
* Learners can **improve a reason**: the new wording is scored, and the earlier wording and score are kept in `details.reason_history`.
* The mentor sees each decision's score and weakest criterion and, below 55, coaches that criterion.
* **Decision Timeline** (`services/decision_timeline.py`): a Plotly chart (one lane per decision type, colour by assessment, diamonds for revisions, dotted links between versions) and revision stories in plain language. My Progress shows the average score and its trend.

### 4.6.3 Portfolio Builder and the publication-quality notebook

* `services/notebook_builder.py` builds the project notebook in nine sections: overview, setup, data, cleaning, exploratory analysis, feature preparation, modeling, evaluation, reflections, plus an appendix. Each decision is a Markdown callout next to the code that implements it. Constants (`DATA_PATH`, `TARGET`, `RANDOM_STATE`) are set once, so the notebook is reproducible.
* Evaluation always compares the model with a majority-class (or mean) baseline and reports balanced accuracy or MAE and R2, so imbalanced data cannot hide a weak model.
* `services/notebook_runner.py` executes the notebook in-process (matplotlib Agg backend, one run at a time) and stores outputs and figures in the cells, so the notebook renders with results on GitHub. If scikit-learn is unavailable it stops quietly before modeling and adds a "run this notebook" note.
* `services/portfolio_analysis.py` writes plain-language findings from the cleaned data (group rates and numeric differences above minimum thresholds, so trivial gaps are not reported).
* `services/portfolio.py` holds the readiness checklist (eight sections, each with a next action), the README write-up and the repository zip (README, executed notebook, figures, decision log, cleaning log, data dictionary, `requirements.txt`, `.gitignore`; the data file only if the learner opts in).
* `pages/8_Portfolio.py`: Write (the learner's sections, saved to `portfolio_projects`), Rubric, Preview (the README as GitHub shows it) and Export (evaluation prediction, build, publish check, downloads).
* `services/portfolio_publish.py` writes `reports/project_report.md` and runs nine publish checks on the zip exactly as GitHub would see it: README title, links and figures resolve, the notebook is valid with no error outputs, no machine-specific paths, requirements cover the imports, `.gitignore`, no empty sections, no placeholder text, project report included.

### 4.6.4 The Project Coach: roadmap, predict-then-compare, rubric, reasoning growth

The product is a machine learning project coach. The flagship flow is: upload dataset, understand it, make decisions, explain them, get feedback, build and evaluate models, create the notebook, create the portfolio project. Everything below is computed locally (no AI call), so it works when the AI provider is unavailable.

* **Project roadmap** (`services/project_roadmap.py`): from the profile alone, on upload. Title from the target (`income_kes` becomes "Predict income (KES)"), difficulty from size and messiness (rows, columns, missing share, cleaning issues, many-label categories, imbalance, text or date columns), estimated time per stage, seven stages with tasks written for this dataset, two recommended models from the existing curriculum (an interpretable baseline and Random Forest) and learning outcomes. Stage status comes from the journal, predictions and portfolio, so the roadmap is also the progress view.
* **Project Coach** (`services/project_coach.py`, `components/project_coach_ui.py`): nine challenges across six stages (target, duplicates, missing values, which group stands out, strongest numeric feature, encoding, feature scales, model and baseline, beating the baseline). The learner gives a choice, an expectation and a reason before seeing anything; `compare()` returns the mentor's choice (the first option the Decision Journal rules assess as appropriate), the assessment of the learner's choice, the actual result measured on the data, how close the estimate was, the reasoning score and a takeaway question. Results are stored in `stage_predictions`. The evaluation prediction is checked when the Portfolio Builder runs the notebook.
* **Project rubric** (`services/project_rubric.py`, `components/rubric_ui.py`): Dataset Understanding 20, Data Cleaning 15, EDA 15, Feature Engineering 15, Modeling 20, Communication 15. Each category has 4 to 6 criteria tied to evidence; wrong predictions never cost points. The learner rates themselves first (`portfolio_projects.self_assessment`), then sees the evidence beside each rating and the three changes worth the most points. The rubric report is left out of the public repository unless the learner opts in.
* **Reasoning Growth Dashboard** (`services/reasoning_analytics.py`, `components/reasoning_dashboard.py`, on My Progress): trend of reasoning scores (first third against last third, with a rolling average), the gain from rewritten reasons, the weakest rubric criterion for reasons and for outcome notes, choice changes and reason rewrites per decision type, journal quality (reasoning 40, notes written 20, note quality 20, decision coverage 20) and prediction agreement and accuracy.
* **Project Completion Analytics** (`services/completion_analytics.py`, `database/analytics_store.py`, `components/tracking.py`, `pages/9_Project_Analytics.py`): the primary product KPI. A project is one dataset of one learner (`project_key` = student, file name and shape, stable before and after the dataset is saved). Seven milestones are recorded the first time they are reached, in `project_events` (unique per project and milestone; inserts ignore duplicates): dataset uploaded, roadmap generated, cleaning, EDA, feature engineering (the roadmap's rules), model trained (the notebook run trained it, or a result with a number was recorded) and portfolio exported (zip or notebook downloaded). Tracking is best-effort: it never raises into the learner's flow, and each milestone is written at most once per session. The funnel groups projects by start date and shows reached, percent of started, conversion from the previous step, where projects stopped (furthest milestone), the biggest drop and median time from upload. Counts only; optional `ANALYTICS_PASSWORD`. Projects saved before tracking can be reconstructed (marked backfilled, excluded by default and never used for timings).
* **Release verification** (`services/release_check.py`, System Diagnostics): migrations applied, database health, Portfolio Builder tables readable, a sample notebook built and run on the server, and its repository zip passing every publish check. Read-only.

### 4.7 Theme, layout and Focus Mode

* `components/theme_manager.py` holds both palettes as `Theme` tokens. The native Streamlit theme (`.streamlit/config.toml`) is Dark Blue. The Light theme is a CSS-variable layer injected on every run, so switching is instant and lasts for the session.
* Tables are rendered as themed HTML (`ui.table`) and Plotly figures pass through `style_figure`, which sets the template, fonts, grid and maps fixed trace colours onto the theme palette.
* **Focus Mode** hides the sidebar and header and widens the content to 1440 px; an "Exit focus mode" control stays at the top of the page.
* Navigation groups: **Learn** (Home, Learning Paths, AI Instructor), **Practice** (Dataset Workspace, Dataset Lab, Notebook Review), **Progress** (My Progress), **Settings** (Theme, Reset Session).
* **Home** (`services/home_feed.py`): current learning path, current lesson with Continue Learning, one recommended next step chosen by rules (first lesson, low review score, unfinished dataset journey, first notebook review, first real dataset, next lesson), a recent-activity feed merged from lessons, generated datasets, uploads and reviews, and a progress overview.

### 4.8 Error reporting and System Diagnostics

* Every data-layer failure becomes a `DatabaseError` carrying the **operation** (e.g. `get_uploads()`) and an `ErrorInfo` from `database/errors.py`: exception type, PostgREST/Storage code, HTTP status and reason (recorded by an httpx response hook, because the SDK drops it), server message, likely cause and fix. It is logged with its traceback.
* `components/errors.py` renders it: operation, error and cause always; a "Technical details" section; the full stack trace when `DEBUG_MODE = true`. Other uncaught page errors are friendly by default and show their trace in debug mode.
* **Settings, System Diagnostics** (`database/diagnostics.py`), also reachable before onboarding:
  - credential validation: presence, URL shape, key type and project match;
  - `SELECT 1` via `health_check()`;
  - a write-permission probe that RLS must allow and the CHECK constraint rejects, so nothing is written;
  - every table and bucket;
  - OpenAI.
  It produces a copyable report with no secrets. See [TROUBLESHOOTING.md](TROUBLESHOOTING.md).
* **Startup schema validation** (`components/schema_guard.py`, cached 60 s per project):
  - **Required tables** (`models.REQUIRED_TABLES`): if one is missing, the app shows a "Database setup required" page instead of failing at runtime.
  - **Feature tables** (`models.FEATURE_TABLES`: `uploaded_datasets` for the Dataset Workspace, `decision_journal` for the Decision Journal): if one is missing, only its feature is disabled. Reads return `[]`, and saving raises a clear `DatabaseError`.
* **AI resilience:** see 4.7. Every AI call goes through the AI gateway; learners never see provider errors.
* **Schema Consistency Check** (`database/schema_consistency.py`, `python -m database.schema_consistency`): statically compares `schema.sql` with the data-layer code. It covers tables, the columns used in filters, orders, upserts, inserts and updates, `rpc()` functions, buckets and the in-memory store. It runs in the test suite, so drift between the repository's schema and code fails CI.

---


### 4.7 The AI gateway (multi-provider, zero-cost pilot)

`services/ai_gateway/` is the only route to an AI provider; a test fails if any other module imports `openai`.
Callers build a `GenerateRequest` (operation, messages, and an `offline` function that writes the local answer)
and call `gateway.generate()` or `gateway.stream()`. They never learn which provider answered.

* **Modes** (`provider_factory.py`): `FREE_ONLY` (default; the pilot: OpenRouter with a free model, NVIDIA NIM,
  Offline Mentor; never a paid provider), `OFFLINE_ONLY` (no external calls), `AUTO` (OpenAI, OpenRouter, Gemini,
  free channels, local model, Offline Mentor), `OPENAI_ONLY`, `OPENROUTER_ONLY`, `GEMINI_ONLY`, `LOCAL_ONLY`. The mode
  comes from an administrator override (AI Configuration, this process only), else `AI_PROVIDER_MODE`, else
  `FREE_ONLY`; an invalid value also means `FREE_ONLY`. Having credentials never changes the mode. The Offline Mentor
  is last in every mode and cannot be disabled.
* **Providers** (`provider_base.py`): OpenAI, OpenRouter (`https://openrouter.ai/api/v1`), Gemini (its
  OpenAI-compatible endpoint) and a local server share one OpenAI-protocol implementation, so no new dependency
  is needed. Models come from secrets; only OpenAI keeps its existing default (`gpt-4o-mini`). A provider
  without a key or model is skipped.
* **Free tier** (`free_channels.py`): OpenRouter joins it only when `OPENROUTER_MODEL` is free (an ID ending in
  `:free`, or `openrouter/free`), so `FREE_ONLY` never spends money. NVIDIA NIM is a `ChannelSpec` (base URL
  `https://integrate.api.nvidia.com/v1`, default model `meta/llama-3.3-70b-instruct`). Further optional channels from
  the community list of free AI APIs are defined the same way (base URL, settings prefix, JSON-mode and stream-usage
  support); each stays disabled, unlisted and silent until its key is set. Order: `AI_FREE_CHANNELS`, default
  OpenRouter, NVIDIA, then the optional channels. Estimated cost 0. Diagnostics always list OpenRouter, NVIDIA and
  the Offline Mentor, and any other provider once one of its settings is present.
* **Failover** (`gateway.py`): any provider error (quota, rate limit, service unavailable, timeout, connection,
  configuration) moves to the next provider, and is logged with provider, model, latency and error type. Streaming
  fails over before the first chunk; if a stream breaks midway, the answer is finished by the Offline Mentor.
  Failover stops after `AI_FAILOVER_SECONDS` (default 30), so a long chain of slow providers never keeps a learner
  waiting. The effective mode is `OFFLINE_ONLY` when the budget is used up, when every provider failed (10 minutes, then
  automatic retry), or when every configured provider is cooling down.
* **Last answer** (`Gateway.last_answer`): the provider, model, operation, time and earlier failures of the latest
  request on this server, shown in Provider Health, AI Configuration and the "Last answer" diagnostics check.
* **Release verification** (`release_check.check_ai_providers`, check 6): in an external mode (FREE_ONLY by default)
  at least one external provider of that mode must be configured; a paid OpenRouter model in FREE_ONLY is a warning.
  Passive: no request is sent.
* **Health** (`health_monitor.py`): per provider, last success, average latency and cooldowns (30 minutes for
  quota, key, access or model problems; the provider's retry-after for rate limits; 2 minutes otherwise).
* **Cost** (`cost_tracker.py`): estimated cost per call (`AI_COST_PER_1K_TOKENS`, per-provider overrides; local
  models cost 0) stored in `ai_usage` (migration 007). `MONTHLY_AI_BUDGET`: warning at 80%, `OFFLINE_ONLY` at 100%.
* **Offline Mentor** (`offline_provider.py`): the primary mentor in the pilot. Answers from the lesson, the
  dataset profile (column explanations, the prioritised cleaning plan with real numbers), the Decision Journal, the
  roadmap stage and next task, the weakest reasoning habit with a concrete tip, and the most valuable rubric change.
  Its replies are kept out of later model prompts.
* **Migrated callers:** the AI Instructor (including the dataset mentor and Decision Journal coaching in its
  prompts) and the Notebook Reviewer. The Project Coach, reflection scoring and rubric always ran locally and never
  called a provider. Diagnostics report provider health from live traffic; only the administrator's **Test
  providers** contacts a provider.

## 5. Page flow diagram

```mermaid
flowchart TD
    START([Open app]) --> Q{student_id in<br/>session_state?}
    Q -- no --> TABS{New or returning?}
    TABS -- "I'm new here" --> S1["1 · About you<br/>name, goal, experience"]
    S1 --> S2["2 · Readiness check<br/>12 questions"]
    S2 --> S3["3 · Results<br/>skills chart, recommended path + reasons<br/>(learner can pick another path)"]
    S3 --> S4["4 · Student ID<br/>MLA-YYYY-NNNN + 'I've saved it'"]
    TABS -- "I have a Student ID" --> RID["Enter ID → load profile"]
    S4 --> HOME
    RID --> HOME
    Q -- yes --> HOME

    HOME["1 · Home<br/>current path and lesson, next step,<br/>recent activity, progress overview"]
    HOME --> LESSON
    HOME --> LP["2 · Learning Paths<br/>cards → modules"] --> LESSON
    LESSON["Lesson<br/>I DO → WE DO → YOU DO → Reflect"]
    LESSON -->|Learn with AI| AIP["3 · AI Instructor<br/>lesson-aware Socratic chat"]
    LESSON -->|Practice| DLP["4 · Dataset Lab<br/>General + M&E domains"]
    LESSON -->|Use my own data| WS["7 · Dataset Workspace<br/>upload, profile, Learn using this dataset"]
    DLP -->|Learn using this dataset| WS
    WS -->|active dataset| AIP
    DLP --> NRP["5 · Notebook Review<br/>static analysis → AI feedback"]
    NRP -->|recommended next lesson| LESSON
    HOME & LESSON & NRP --> PROG["6 · My Progress<br/>charts, badges, readiness (retake),<br/>settings, delete data"]
    PROG -.->|Settings: Reset Session| START
```

**Session-state contract** (`components/session.py`): `student_id` · `student_name` · `goal` · `level` · `learning_path`, plus transient `chats` (keyed by lesson and dataset), `instructor_ctx`, `lp_path`, `lp_lesson`, `lab_dataset`, `active_dataset`, `ws_view`, `onboarding`. `theme` and `focus_mode` survive **Reset Session**.

---

## 6. Implementation plan

| # | Step | Status |
|---|---|---|
| 1 | Schema keyed by `student_id`; ID CHECK; readiness columns; RLS; buckets | Done, validated on Postgres 16, idempotent |
| 2 | `supabase_client.py` (secrets → client, demo-mode fallback) | Done |
| 3 | `models.py`: ID generation with collision retry, profiles, progress, reviews, datasets, Storage | Done |
| 4 | `readiness_assessment.py` + onboarding wizard + Student ID screen + resume by ID | Done |
| 5 | Lesson-aware `ai_instructor.py` (path/module/lesson context + alignment rules) | Done |
| 6 | `static_analysis.py` (AST) → reviewer prompt JSON → UI panel → stored report | Done |
| 7 | 7 new Dataset Lab domains, including a linked Baseline/Midline/Endline panel | Done |
| 8 | Pages updated; My Progress gains the readiness section and retake | Done |
| 9 | Tests: `test_supabase`, `test_dataset_generator`, `test_notebook_reviewer`, `test_readiness_assessment`, `test_ai_instructor`, `test_progress_tracker` | Done, all passing |
| 10 | Docs + browser walkthrough (onboarding → all pages → resume by ID) | Done |
| 11 | Build spec alignment: sequential IDs allocated in Postgres, single curriculum file with outcomes, learning objectives per domain, Plotly chart module, every file < 500 lines, root DEPLOYMENT.md, VS Code config | Done |
| 12 | UX refinement: no emojis, Dark Blue and Light themes, Focus Mode, grouped navigation, Home redesign | Done, checked in the browser in both themes |
| 13 | Dataset Workspace (`uploaded_datasets`, `workspace` bucket, profiler) and AI Dataset Mentor (8-step journey) | Done, `test_dataset_workspace`, `test_ui_standards` |
| 14 | Diagnostics, startup schema validation, schema consistency check, AI resilience (fallback mentor, retry) | Done, `test_diagnostics`, `test_schema_consistency`, `test_ai_resilience` |
| 15 | Decision Journal (`decision_journal`): record, measure, assess, mentor recall, notebook and report exports | Done, `test_decision_journal`; 156 generated notebooks executed |

---

## 7. V1 security model and risks

- **Student ID as access code:** anyone who enters a learner's ID can open their progress. Because IDs are sequential, they are easy to guess, so **share the app privately** (Streamlit **App settings → Sharing**: invite the cohort by email). Supabase Auth removes this risk (§8).
- Names are display-only, so typing someone's name reveals nothing.
- The Supabase **secret** key is used only on the server. RLS with no policies blocks the public key.
- Notebooks are parsed, **never executed**, and limited to 5 MB. Workspace datasets are parsed with pandas only (never executed), limited to 25 MB, and only CSV, Excel and Parquet are accepted. Learners are asked not to upload personal data.
- Learners can delete all their data (rows and files) by typing their Student ID to confirm.
- **Lost ID:** an admin can look it up in Supabase (Table Editor → `users_profile`, filter by `student_name`).

---

## 8. Path to Supabase Auth (future release)

1. `alter table users_profile add column auth_user_id uuid unique references auth.users(id);`
2. On first sign-in, the learner enters their Student ID once to **claim** the existing profile, which sets `auth_user_id`.
3. Add RLS policies on all five tables, joined through `student_id`, e.g. `using (student_id in (select student_id from users_profile where auth_user_id = auth.uid()))`. Use the same policy on Storage objects, keyed on the first path segment.
4. In code, only `database/supabase_client.py` (a per-user client with the user's JWT) and `components/session.py` (identity from the auth session) change. Every service and page keeps calling `models.*(student_id, …)`.

---

## 9. Scaling notes

| Concern | V1 approach | Next step |
|---|---|---|
| DB round-trips per rerun | ~3–4 small queries per page view | `st.cache_data(ttl=…)` on reads, cleared after writes |
| OpenAI cost | `gpt-4o-mini`; 20-message history; ~14k-char notebook; static analysis as compact JSON | Per-learner daily limits |
| Student ID space | Sequential per year, unbounded (grows past 4 digits) | No change needed |
| Large uploads | 5 MB notebooks, 25 MB datasets (first 500,000 rows profiled) | Supabase bucket `file_size_limit` |
