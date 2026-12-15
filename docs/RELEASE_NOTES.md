# Release notes

## Zero-cost pilot: FREE_ONLY with OpenRouter, NVIDIA and the Offline Mentor

The pilot runs without paid OpenAI access. No learner-facing change and no new pages.

* **FREE_ONLY is the default mode** (it was OFFLINE_ONLY). Order: **OpenRouter** (free model) → **NVIDIA NIM** →
  **Offline Mentor**. OpenAI and other paid providers are never called in FREE_ONLY, even with a key set.
* **OpenRouter** joins FREE_ONLY only with a free model (an ID ending in `:free`, or `openrouter/free`); with a paid
  model it is left out and diagnostics warn. No OpenRouter model is assumed.
* **NVIDIA NIM** (`https://integrate.api.nvidia.com/v1`) defaults to `meta/llama-3.3-70b-instruct` when `NVIDIA_MODEL`
  is unset, so a key alone enables it.
* **Failover:** quota exhausted, payment required (HTTP 402), rate limit, timeout, outage and connection failures move
  to the next provider. `AI_FAILOVER_SECONDS` (default 30) caps how long one request tries providers. Learners never
  see provider errors; the notebook reviewer also reads JSON wrapped in a code fence.
* **System Diagnostics** now reports the **last answer**: which provider answered the latest request on this server,
  with its model, time, and what failed before it. Provider Health always lists OpenRouter, NVIDIA and the Offline
  Mentor; any other provider appears only once one of its settings is present.
* **Release verification check 6, "AI providers":** fails when FREE_ONLY (or another external mode) is enabled with no
  external provider configured; warns about a paid OpenRouter model in FREE_ONLY; passes for OFFLINE_ONLY.
* **Optional channels:** further free providers from the community list of free AI APIs
  (github.com/RitOnchain/awesome-free-ai-apis, CC BY 4.0) remain supported in `free_channels.py`. Each is disabled,
  unlisted and silent until its key is set, and none is part of the pilot configuration.
* **Cost:** OpenRouter free models, NVIDIA and optional channels are counted at 0.

**Decisions to review:**
1. The default changed from OFFLINE_ONLY to FREE_ONLY. A deployment without OpenRouter or NVIDIA keys still works
   (the Offline Mentor answers), but diagnostics show "no provider of FREE_ONLY is configured" and release check 6
   fails until a key is set or `AI_PROVIDER_MODE = "OFFLINE_ONLY"` is chosen on purpose.
2. OpenRouter's free models allow 20 requests per minute and 50 per day per account (1,000 per day after a 10 USD
   credit purchase), so in a class NVIDIA will carry most requests once the daily quota is used.
3. Prompts include the learner's first name, dataset column names and journal notes. Free tiers may log prompts, and
   NVIDIA's API is a trial service: check both providers' terms.
4. "Last answer" is kept per server process (Streamlit Cloud runs one), not per learner, and resets on restart.

---

## Multi-provider AI gateway (offline-first pilot)

Every AI request now goes through one gateway (`services/ai_gateway/`). Callers ask for an answer and never learn
which provider gave it. No new pages, learner workflows or algorithms.

**Pilot default: OFFLINE_ONLY.** No external AI calls and no AI costs, even when keys are set. External providers are
used only after an administrator sets `AI_PROVIDER_MODE` (or chooses a mode in AI Configuration).

* **Modes:** OFFLINE_ONLY (default), AUTO (OpenAI, OpenRouter, Gemini, local model, Offline Mentor), OPENAI_ONLY,
  OPENROUTER_ONLY, GEMINI_ONLY, LOCAL_ONLY. An invalid value falls back to OFFLINE_ONLY.
* **Failover:** quota, rate limit, outage, timeout, connection and configuration failures move to the next provider,
  with provider, model, latency and error type logged. If every provider fails, the app runs OFFLINE_ONLY for 10
  minutes and then retries on its own. A provider without a key or model is skipped; nothing crashes.
* **Learners never see AI errors.** The "Offline AI mode" caption, API-key notices and Retry buttons are gone.
  The Offline Mentor now uses the roadmap stage, the weakest reasoning habit and the most valuable rubric change, as
  well as the lesson, dataset profile and Decision Journal.
* **Cost protection:** estimated cost per call is stored in `ai_usage` (migration 007, no learner identifiers or
  prompt text). `MONTHLY_AI_BUDGET`: warning at 80%, OFFLINE_ONLY at 100%.
* **Diagnostics:** Provider Health (enabled, reachable, model, last success, average latency; green, yellow, red) and
  an administrator-only AI Configuration section (mode, active provider, priority, provider health, cost status,
  mode switch, Test providers). Ordinary diagnostics never contact a provider.

**Decisions to review:**
1. The mode switch in AI Configuration applies to this server process until restart. The `AI_PROVIDER_MODE`
   secret is the permanent setting.
2. V1 has no accounts, so AI Configuration is protected by `ADMIN_PASSWORD` (or `ANALYTICS_PASSWORD` if that is the
   only one set). Without either, the section stays locked.
3. The Project Coach, reflection scoring, rubric and Decision Journal coaching never called OpenAI, so they needed no
   change. Journal coaching inside the AI Instructor goes through the gateway with the rest of the instructor.
4. Costs are estimates from `AI_COST_PER_1K_TOKENS` (default 0.002 USD); set it for the model you use.
5. Added beyond the brief: LOCAL_ONLY mode with `LOCAL_MODEL` (an OpenAI-compatible local server needs a model name).
6. Only OpenAI keeps a default model (`gpt-4o-mini`, as before). OpenRouter and Gemini need their model secret.

**Before deploying:** apply migration 007 in System Diagnostics and set `ADMIN_PASSWORD`. Without migration 007 the
budget is tracked in memory only (reset on restart) and diagnostics list it as pending.

---

## Setup messages follow the migration workflow

Found on the deployed app: the "Project Coach is not set up yet" notice still said "Re-run database/schema.sql".
Every message about a missing table, function or bucket now:

1. names the migration that creates the missing object (looked up from `database/migrations/`, so it stays
   correct as migrations are added), for example "table `stage_predictions` ... (created by migration 005
   project_coach)";
2. says "Apply pending migration(s) in System Diagnostics."

This covers the feature notices on every page, the "Database setup required" page (which now lists the pending
migrations and shows their SQL), the database error classifier, and the diagnostics checks (tables, buckets,
health_check, write permission). The feature notices also describe the right effect for each feature; before, they
all used the Dataset Workspace's wording. A test fails the build if any message tells administrators to run
`schema.sql` again.

---

## Pre-pilot validation (feature freeze)

No features were added. Four real public datasets (seaborn-data: titanic, penguins, tips, diamonds) were run through
the full workflow: profile, roadmap, every Project Coach comparison, a complete Decision Journal, notebook built and
run, publish check, rubric and milestones. Titanic was also uploaded and taken to export in a browser, as a learner
would. Defects found and fixed:

| Found on real data | Effect | Fix |
|---|---|---|
| Dropping a column while cleaning (titanic `deck`) crashed the Portfolio build | Learners could not export: the KPI step | EDA findings skip dropped columns; a failed build now shows a message instead of an error page |
| A column that is the outcome recorded twice (titanic `alive` = `survived`) was reported as a finding | 100% accuracy presented as a result | Leakage is detected and shown as a warning with the fix; a near-perfect score is flagged as a warning sign |
| `x`, `y`, `z` measurement columns suggested as targets (diamonds) | Roadmap said "Predict y" | Coordinates are no longer suggested; diamonds now suggests `price` |

A second sweep covered file shapes learners bring: semicolon and comma-decimal CSV, latin-1 encoding, Excel,
Parquet, a 25-row file, an 81-column file, messy data (IDs, dates, free text, numbers stored as text, inconsistent
labels, a target with missing values), all-numeric data with a constant column, a single-class target and a
40-class target. All ten complete the workflow. Two more defects were fixed:

| Found | Effect | Fix |
|---|---|---|
| Latin-1 files load in the app but not in the exported notebook | The exported notebook failed at its first cell | The loading code states the encoding (and separator) the app used, in the notebook and in the Workspace |
| Only the first 80 columns are profiled | In wide files the target (usually last) was never suggested | The last column and outcome-named columns are always profiled |

Left for pilot evidence (behaviour, not defects):
- Target suggestions on real data can be debatable: penguins suggests `sex` rather than `species`, and tips
  suggests party `size` rather than `tip`. The roadmap marks them "suggested", and the learner confirms or changes them.
- For targets with more than two classes, group findings describe the rarest class.
- The full workflow on diamonds (53,940 rows) takes about 20 seconds to build. Watch build times on large uploads.

Still to be done on the live system (needs Supabase access): apply migrations 004 to 006, run release verification,
confirm diagnostics are green, and run one project on a real dataset in the deployed app.

---

## Project Completion Analytics (stability and analytics cycle)

No learner-facing features were added. This release measures where learners stop, as the primary product KPI.

**Deploy:** push, then apply pending migration **006 project_events** from System Diagnostics (and 004/005 if not
yet applied). Set `ANALYTICS_PASSWORD` in the secrets. Run **Run release verification**: it now also checks the
analytics table. The pilot procedure is in [PILOT_TESTING.md](PILOT_TESTING.md).

**What it does:** each project (one dataset of one learner) records seven milestones the first time it reaches them:
dataset uploaded, roadmap generated, cleaning completed, EDA completed, feature engineering completed, model trained,
portfolio exported. **Settings, Project Analytics** shows the funnel, the completion rate, where projects stopped,
the biggest drop, and the median time from upload to each milestone. Filters: start period, dataset source, and
projects from before tracking.

**Stability:** recording a milestone can never interrupt a learner. Failures are logged and retried the next time
the project is opened. Each milestone is written at most once per session and stored once per project. Reads page
through PostgREST's 1,000-row limit. Migration 006 is additive and was tested upgrading from every earlier release
with learner data on PostgreSQL 16.

### Definitions for your review

1. **A project is one dataset of one learner**, identified by learner, file name and shape (rows by columns).
   Re-uploading the same file continues the same project; a cleaned version with a different shape is a new one.
2. **"Dataset uploaded" counts when the dataset is opened in the Workspace**, before it is saved, so learners who
   upload and leave straight away are included. "Roadmap generated" happens on the same screen, so these two steps
   are nearly identical by design.
3. **"Model trained"** means the platform saw a trained model: the Portfolio Builder's notebook run trained it,
   or the learner recorded the model's result with a number. Choosing a model alone does not count.
4. **"Portfolio exported"** means the repository zip or the notebook was downloaded. The platform cannot see
   whether the learner then published it on GitHub.
5. **Access:** V1 has no authentication, so the page shows aggregate counts only (no names or Student IDs, also in
   the CSV), and can be locked with `ANALYTICS_PASSWORD`. Set it before the pilot.
6. **Projects from before tracking** can be reconstructed, but they are excluded by default and never used for
   timings. Portfolio exports before this release were not recorded, so those projects can never count as exported.
7. **Skipped stages** (for example exporting before finishing cleaning) are counted as they happen: each milestone
   is counted when reached, and "stopped" uses the furthest milestone reached. The page reports how many were skipped.

---

## Previous release: Project Coach

This release turns the Dataset Workspace into a machine learning project coach. No machine learning
algorithms were added; the recommended models come from the existing curriculum.

### Before using this release: verify the deployment

The repository's last commit predates the migration framework, so the deployed app is running an older version.

1. Commit and push this version to GitHub; Streamlit Cloud redeploys and installs `scikit-learn` and
   `matplotlib` from `requirements.txt`.
2. Open **Settings, System Diagnostics**. Under **Migrations**, copy the SQL for each pending migration
   (004 portfolio_projects if not yet applied, and 005 project_coach) into the Supabase SQL Editor and run it.
3. Click **Run diagnostics**: every check should pass.
4. Click **Run release verification**. It checks, without writing to the database: migrations applied,
   database health, the Portfolio Builder tables readable, a sample notebook built and run on the server, and
   its project ZIP passing all nine publish checks. All five steps must pass.
5. Walk the flow once by hand: Dataset Workspace, **Use a sample dataset**, make a prediction in the Project
   Coach, record decisions, then Portfolio Builder: Rubric, Export, **Build**, and download the ZIP.

### What changed

| Priority | Where | What |
|---|---|---|
| 1. Project roadmap | Dataset Workspace, top | Title, target, difficulty (with reasons), estimated time, 7 stages with progress and tasks for this dataset, 2 recommended models, learning outcomes |
| 2. Project rubric | Portfolio Builder, Rubric tab (before Export) | 6 weighted categories from evidence, self-assessment first, comparison, 3 areas for improvement, rubric report |
| 3. Reasoning analytics | My Progress, Reasoning growth | Is reasoning improving, weakest category, most revised decisions, journal quality, prediction accuracy |
| 4. Predict, then compare | Dataset Workspace, Project Coach | 9 challenges over 6 stages; learner commits to a choice, an expectation and a reason, then compares with the mentor and the data |
| 5. Portfolio quality | Portfolio Builder, Export | Project report added; 9 automatic publish checks; titles like "Predict monthly income (KES)"; rubric report optional |
| Governance | `database/migrations/migration_005_project_coach.sql` | One new table and one new column with a default; tested upgrading from every earlier release with data |

Also fixed while doing this:
- The mentor recommended MinMaxScaler when the data has outliers; it now marks it "worth revisiting" and
  prefers RobustScaler.
- "Not set up yet" messages told people to re-run `schema.sql`; they now point to pending migrations.
- Error messages from supabase 2.33 are recovered.

### Points for your review (where the brief and the system differ)

1. **Migration file names.** The brief writes `migration005.sql`. The existing framework, its linter and four
   released files use `migration_005_short_name.sql`. I kept the existing convention: renaming released
   migrations would break the record of which migrations each database has applied. If you prefer
   `migration005.sql`, it should apply to future files only, with a linter change.
2. **Verification steps 1 to 5 could not be run from here.** This workspace has no Supabase credentials and no
   network route to Supabase or Streamlit Cloud, so I could not apply migration 004 or test the deployed app
   myself. Instead, the release verification in System Diagnostics runs those checks inside the deployed app.
   Locally, everything was verified in demo mode and on a real PostgreSQL 16 database.
3. **"Rubric before export" and "publishable without manual editing".** A self-assessed grade in a public
   repository is unusual, so the rubric is shown before export but the rubric report is not in the ZIP unless
   the learner ticks "Include the rubric report".
4. **"Reasoning Growth Dashboard" and "no more pages".** The dashboard replaces the earlier Reasoning quality
   section of My Progress instead of adding a page. The roadmap, the Project Coach and the rubric also sit on
   existing pages.
5. **Evaluation predictions need a run.** The "Will your model beat the baseline?" prediction can only be
   checked by running the notebook, so it resolves when the learner builds the project in the Portfolio
   Builder. The rubric and readiness checklist still ask the learner to write the result into the model
   decision's note, because writing it down is part of the learning.
6. **Roadmap estimates are heuristics.** Difficulty and time come from the data's size and messiness. They have
   not been calibrated against real learner timings; once learners use it, `stage_predictions.created_at` and
   `decision_journal.created_at` contain the data to calibrate them.
