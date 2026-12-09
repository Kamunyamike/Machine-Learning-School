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
        SVC["services/<br/>ai_instructor · dataset_mentor · dataset_profiler<br/>notebook_reviewer · static_analysis<br/>dataset_generator · templates_* · domains_*<br/>readiness_assessment · progress_tracker · progress_charts<br/>home_feed · curriculum_manager · prompts · openai_client"]
        DBL["database/<br/>models.py (all data access)<br/>supabase_client.py (connection)"]
        CUR[["curriculum/machine_learning.json<br/>(all 5 paths)"]]
    end

    subgraph SB["Supabase"]
        PG[("PostgreSQL<br/>users_profile · progress · notebook_reviews<br/>generated_datasets · uploaded_datasets")]
        ST[("Storage (private buckets)<br/>notebooks · datasets · reports · workspace")]
    end

    OAI(["OpenAI API"])
    SEC{{"st.secrets<br/>OPENAI_API_KEY<br/>SUPABASE_URL · SUPABASE_KEY"}}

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

The source of truth is [`database/schema.sql`](../database/schema.sql). It has been validated on PostgreSQL 16 and is idempotent.

```mermaid
erDiagram
    users_profile ||--o{ progress : "student_id"
    users_profile ||--o{ notebook_reviews : "student_id"
    users_profile ||--o{ generated_datasets : "student_id"
    users_profile ||--o{ uploaded_datasets : "student_id"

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
```

Foreign keys use `ON DELETE CASCADE`, so deleting a profile removes the learner's rows. RLS is enabled with no policies, so the public key can access nothing.

| Bucket (private) | Object key |
|---|---|
| `notebooks` | `<student_id>/<UTC timestamp>_<filename>.ipynb` |
| `reports` | `<student_id>/<UTC timestamp>_<filename>_review.md` |
| `datasets` | `<student_id>/<UTC timestamp>_<dataset_name>.csv` |
| `workspace` | `<student_id>/<UTC timestamp>_<filename>` (learner's own CSV, Excel or Parquet) |

**Upgrading an existing project:** re-run `schema.sql`. It is idempotent and adds `uploaded_datasets` and the `workspace` bucket without touching existing data.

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
        OC[openai_client]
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
  - **Feature tables** (`models.FEATURE_TABLES`, currently `uploaded_datasets`): if one is missing, only its feature is disabled. `get_uploads()` returns `[]`, and saving raises a clear `DatabaseError`.
* **Schema Consistency Check** (`database/schema_consistency.py`, `python -m database.schema_consistency`): statically compares `schema.sql` with the data-layer code. It covers tables, the columns used in filters, orders, upserts, inserts and updates, `rpc()` functions, buckets and the in-memory store. It runs in the test suite, so drift between the repository's schema and code fails CI.

---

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
