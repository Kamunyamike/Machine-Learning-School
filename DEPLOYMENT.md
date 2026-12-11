# Deployment Guide: VS Code → GitHub → Supabase → Streamlit Cloud

This takes about 20 minutes. You need a GitHub account, a Supabase account (the free tier works) and an OpenAI API key. There is no Docker or backend server.

---

## 1. Create the Supabase project

1. Sign in at **https://supabase.com/dashboard** → **New project**.
2. Enter a name (e.g. `ml-mentor-ai`), a strong database password, and a region close to your learners. For East Africa, a European region such as Frankfurt is usually lowest-latency.
3. Wait until the project shows **Healthy**.

## 2. Run `schema.sql`

1. In the project, open **SQL Editor** → **New query**.
2. Open [`database/schema.sql`](database/schema.sql) in VS Code, copy **all** of it, paste it in, and click **Run**.
3. You should see "Success. No rows returned". Check **Table Editor**, which should now list:

| Table | Purpose |
|---|---|
| `users_profile` | One row per learner, keyed by `student_id` (`MLA-2026-0001`, …) |
| `progress` | Lesson status, confidence score and reflection per learner |
| `notebook_reviews` | Review score, full feedback JSON and links to stored files |
| `generated_datasets` | Dataset Lab history with links to stored CSVs |
| `uploaded_datasets` | Dataset Workspace uploads: profile (JSON), Dataset Journey step and file link |
| `decision_journal` | Decision Journal: each learner decision with choice, reason, outcome and assessment |
| `portfolio_projects` | Portfolio Builder: the learner's problem statement, findings, reflection and rubric self-assessment per project |
| `stage_predictions` | Project Coach: what the learner predicted at each stage, the mentor's choice and the actual result |
| `project_events` | Project Analytics: the first time each project reached each milestone (the completion funnel) |
| `schema_migrations` | Which migrations the database has applied |
| `student_id_counters` | One row per year; the database uses it to hand out sequential IDs |

The script also creates the function `allocate_student_id()`, turns on Row Level Security, and creates the storage buckets in step 3. It is safe to run again.

> **Upgrading an existing project?** Do not re-run `schema.sql`. Open **Settings, System Diagnostics** in the app: under **Migrations** it lists what is pending (for this release, `006 project_events`, plus `004` and `005` if you have not applied them yet) and shows the SQL. Paste it into the SQL Editor and click **Run**. Migrations only add; every learner, decision and file is kept. See [docs/MIGRATIONS.md](docs/MIGRATIONS.md).

## 3. Create the storage buckets

`schema.sql` creates four **private** buckets for you. Check them under **Storage**:

| Bucket | Contents | Object path |
|---|---|---|
| `notebooks` | Uploaded `.ipynb` files | `MLA-2026-0001/<timestamp>_<file>.ipynb` |
| `datasets` | Generated CSVs | `MLA-2026-0001/<timestamp>_<dataset>.csv` |
| `reports` | Notebook review reports (Markdown) | `MLA-2026-0001/<timestamp>_<file>_review.md` |
| `workspace` | Learners' own datasets (CSV, Excel, Parquet) | `MLA-2026-0001/<timestamp>_<file>` |

If any bucket is missing, go to **Storage → New bucket**, enter the exact name above, leave **Public bucket off**, and click **Create**. No policies are needed, because the app uses the server-side secret key.

## 4. Set the secrets

### 4.1 Copy your credentials
- **Project URL**: the project's **Connect** dialog or **Settings → Data API**, e.g. `https://abcdefghijklmnop.supabase.co`.
- **Secret key**: **Settings → API Keys** → **secret** key (`sb_secret_…`). On older projects you can use the legacy `service_role` key instead.
- **OpenAI key**: https://platform.openai.com/api-keys

> Use the **secret** key, never the publishable/anon key. The app calls Supabase only from the Streamlit server, so the key never reaches the browser. RLS is on with no public policies, so the public key can access nothing.

### 4.2 Run locally in VS Code
```bash
git clone https://github.com/<you>/ml-mentor-ai.git      # or open the folder you already have
cd ml-mentor-ai
python -m venv .venv
.venv\Scripts\activate                                    # macOS/Linux: source .venv/bin/activate
pip install -r requirements-dev.txt
copy .streamlit\secrets.toml.example .streamlit\secrets.toml   # macOS/Linux: cp
```
Edit `.streamlit/secrets.toml`:
```toml
OPENAI_API_KEY = "sk-..."
SUPABASE_URL   = "https://abcdefghijklmnop.supabase.co"
SUPABASE_KEY   = "sb_secret_..."
# OPENAI_MODEL = "gpt-4o-mini"
# ANALYTICS_PASSWORD = "choose-one"   # protects Settings, Project Analytics
```
Then run the app with `streamlit run app.py`, or in VS Code use **Run and Debug → "Run ML Mentor AI (Streamlit)"**. Run the tests with `pytest`, or use VS Code's **Testing** panel.

Check that neither the yellow **Demo mode** banner nor the blue **Offline AI** banner appears. If one does, the matching secret is missing.

Optional live check against your project (it creates and then deletes a test learner):
```bash
set RUN_LIVE_SUPABASE_TESTS=1         # macOS/Linux: export RUN_LIVE_SUPABASE_TESTS=1
set SUPABASE_URL=https://...           # and SUPABASE_KEY=...
pytest tests/test_supabase.py -k live
```

## 5. Push to GitHub

```bash
git init
git add .
git status          # .streamlit/secrets.toml must NOT be listed (.gitignore excludes it)
git commit -m "ML Mentor AI V1"
git branch -M main
git remote add origin https://github.com/<you>/ml-mentor-ai.git
git push -u origin main
```

## 6. Deploy on Streamlit Cloud

1. Go to **https://share.streamlit.io** → **Create app** → deploy from GitHub.
2. Choose your repository, branch `main`, and main file path **`app.py`** (or `ml_mentor_ai/app.py` if the project is in a sub-folder).
3. Open **Advanced settings**:
   - **Python version:** 3.12 (3.11 also works).
   - **Secrets:** paste the same lines as your local `secrets.toml`.
4. Click **Deploy**. The first build installs `requirements.txt` and takes a few minutes.
5. **Restrict access (recommended for V1):** under **App → Settings → Sharing**, make the app private and invite your cohort by email. V1 has no login, and sequential Student IDs are easy to guess.

The app reads `.streamlit/config.toml` (the Dark Blue theme, a 25 MB upload limit for datasets and a minimal toolbar) automatically. Notebooks are still limited to 5 MB by the app. You can change secrets later under **App → Settings → Secrets**, and the app restarts.

## 7. Verification checklist

- [ ] Before pushing: `python -m database.schema_consistency` prints "OK" and `pytest` passes.
- [ ] After every code update: open **System Diagnostics**; if **Migrations** shows anything pending, run the SQL it shows in Supabase.
- [ ] The **AI health check** shows Completions "Working". This is the only check that proves the OpenAI account has credit.
- [ ] **Settings, System Diagnostics** shows every check green: credentials, `SELECT 1`, write permission (RLS), all seven tables, all four buckets and OpenAI. If any check is red, follow [docs/TROUBLESHOOTING.md](docs/TROUBLESHOOTING.md) before testing anything else.

- [ ] The app opens on the onboarding page with **no** "Demo mode" notice, in the Dark Blue theme, with no emojis anywhere.
- [ ] Onboarding: name → goal → experience → 12-question readiness check → results with a recommended path → Student ID `MLA-<year>-0001`.
- [ ] Supabase **Table Editor → users_profile** shows that learner with `readiness` filled in, and `student_id_counters` shows the current year.
- [ ] A second learner gets `MLA-<year>-0002`.
- [ ] **AI Instructor:** the lesson focus shows path, module and lesson; the first reply asks you a question before explaining; there is no "Offline AI mode" notice.
- [ ] **Learning Paths:** marking a lesson complete adds a `progress` row.
- [ ] **Dataset Lab:** generating a dataset shows learning objectives, adds a `generated_datasets` row, and adds a CSV under **Storage → datasets → MLA-…/**.
- [ ] **Notebook Review:** uploading `assets/sample_notebook.ipynb` shows the Step 1 static analysis (12/12 workflow steps); **Get feedback** adds a `notebook_reviews` row and files in the `notebooks` and `reports` buckets.
- [ ] **Dataset Workspace:** uploading a CSV or Excel file shows rows, columns, missing values and summary statistics. **Learn using this dataset** adds an `uploaded_datasets` row and a file under **Storage → workspace → MLA-…/**, and the AI Instructor opens with "Let's explore your dataset together." Clicking **Next step** moves the Dataset Journey and updates `journey_stage`.
- [ ] **Decision Journal:** record a decision with a reason. A `decision_journal` row appears, showing what happened and the mentor's assessment. The AI Instructor's "Decision Journal" panel and its replies refer back to it, and the notebook and report downloads work.
- [ ] **Decision Journal tabs:** each decision shows a reasoning score and tip; **Timeline** shows the chart; **Reasoning quality** shows averages.
- [ ] **Release verification:** in **System Diagnostics**, click **Run release verification**. All five steps must pass: migrations applied, database health, Portfolio Builder data, notebook export and project ZIP export. It writes nothing to the database.
- [ ] **Dataset Workspace:** after **Use a sample dataset**, the **project roadmap** shows a title, target, difficulty and estimated time; in the **Project Coach**, a prediction shows the comparison with the mentor and adds a `stage_predictions` row.
- [ ] **Portfolio Builder:** the readiness checklist appears; **Save** adds a `portfolio_projects` row; **Build portfolio project** finishes with "Built: N code cells ran" and the repository zip, notebook and README download.
- [ ] **Portfolio Builder, Rubric tab:** rating yourself saves `portfolio_projects.self_assessment` and shows the rubric. **Export** shows "Ready to publish: 9 of 9 checks pass" after building.
- [ ] **Project Analytics** (Settings): after the walkthrough above, the funnel shows 1 project started and the milestones it reached. Set `ANALYTICS_PASSWORD` in the secrets before the pilot.
- [ ] **My Progress:** charts render, the Reasoning growth dashboard answers its three questions, and badges update.
- [ ] **Settings → Theme:** Light switches every page; **Focus mode** in the sidebar hides it and **Exit focus mode** brings it back.
- [ ] **Settings → Reset Session** → "I have a Student ID" → your ID restores your progress.

---

## Maintenance

| Task | How |
|---|---|
| Rotate keys | Create a new secret key in Supabase → update Streamlit **Secrets** → delete the old key |
| Learner lost their Student ID | Table Editor → `users_profile` → filter by `student_name` → read `student_id` |
| Delete a learner | Learner: **My Progress → Learning goal and data**. Admin: delete their `users_profile` row (the cascade removes the rest) and their `MLA-…` folder in each bucket |
| Back up | **Database → Backups** (paid plans) or `pg_dump` with the connection string |
| Free-tier pausing | Free Supabase projects pause when inactive; resume them from the dashboard |
| OpenAI spend | Set a monthly limit in the OpenAI dashboard |

## Troubleshooting

Run **Settings, System Diagnostics** first. The full guide, with SQL verification queries for every cause, is [docs/TROUBLESHOOTING.md](docs/TROUBLESHOOTING.md). Add `DEBUG_MODE = true` to the secrets to see full stack traces in the app, and remove it again afterwards.

| Symptom | Fix |
|---|---|
| **Demo mode** notice | `SUPABASE_URL`/`SUPABASE_KEY` missing or misspelled in secrets |
| "Database connection failed" with `PGRST205` | A table is missing: apply the pending migrations shown in System Diagnostics (the error names the table) |
| "Database connection failed" with `HTTP 401` / "Invalid API key" | Wrong `SUPABASE_KEY`, or a key from another project |
| "Database connection failed" with `42501` / `HTTP 403` | Publishable or anon key used instead of the secret key |
| "…(ConnectError / ProxyError)" | Project paused or wrong URL |
| `permission denied for function allocate_student_id` | You used the anon key; switch to the secret/service_role key |
| `Invalid JWT` with an `sb_secret_` key | Run `pip install -U supabase`; if it persists, use the legacy `service_role` key |
| **Offline AI mode** notice | `OPENAI_API_KEY` missing or invalid |
| "AI temporarily unavailable: Quota exhausted" (`insufficient_quota`) | Add credit or raise the monthly budget at platform.openai.com, Settings, Billing and Limits. Learners keep working with local guidance meanwhile |
| "AI temporarily unavailable: Rate limit exceeded" | Requests or tokens per minute exceeded: wait and click **Retry**, or raise the usage tier for classes |
| `ModuleNotFoundError` on Streamlit Cloud | `requirements.txt` must be next to `app.py` |
| The Dataset Workspace, Decision Journal or Portfolio Builder says "not set up yet" | Apply the pending migrations shown in System Diagnostics (002, 003 or 004). The rest of the app keeps working meanwhile |
| **Database setup required** page | New project: run `schema.sql`. Existing project: apply the pending migrations. Then click **Check again** |
| Portfolio build says it ran without scikit-learn, or matplotlib is missing | Check that `requirements.txt` (with `matplotlib` and `scikit-learn`) is next to `app.py`, then reboot the app |
| Excel or Parquet upload fails to read | Check that `openpyxl` and `pyarrow` are in `requirements.txt` |
