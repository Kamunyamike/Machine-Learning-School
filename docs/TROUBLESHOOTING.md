# Deployment Troubleshooting Guide

Use this guide when the app shows **"Database connection failed"** or any Supabase error. Work through it in order. Each section names the symptom, how to verify the cause, and the fix.

## Start here: System Diagnostics

Open **Settings, System Diagnostics** in the app (it also works before onboarding, at `/diagnostics`). Click **Run diagnostics**. It checks:

| Check | What it proves |
|---|---|
| Credentials | `SUPABASE_URL` and `SUPABASE_KEY` exist in `st.secrets`, the URL has no extra path, and the key is the right type for the right project |
| Supabase client | The SDK can be created from those values |
| Connection test (SELECT 1) | Supabase answers and `health_check()` returns 1 |
| Write permission (RLS) | The key can write past Row Level Security. It inserts a row that the `student_id` CHECK rejects, so nothing is saved |
| Tables | All seven tables exist: `student_id_counters`, `users_profile`, `progress`, `notebook_reviews`, `generated_datasets`, `uploaded_datasets`, `decision_journal` |
| Storage buckets | All four buckets exist and can be listed: `notebooks`, `datasets`, `reports`, `workspace` |
| OpenAI | The key works and the configured model is available |

Every failed check shows the cause and the fix. The **Report** block at the bottom has no secret values, so you can paste it into a support request.

To see full stack traces in the app, add `DEBUG_MODE = true` to the secrets and reboot the app. Remove it again for learners. Every database error is also written to the server log with its traceback: on Streamlit Cloud, open **Manage app** at the bottom right of the app.

### Reading the error message

Every database error now shows the operation, the exception type, the error code and the HTTP status, for example:

```text
Database connection failed
Operation: get_uploads()
Error: APIError [PGRST205 HTTP 404 Not Found]: Could not find the table 'public.uploaded_datasets' in the schema cache
Table 'uploaded_datasets' does not exist in the database.
```

| You see | Go to |
|---|---|
| `PGRST205`, "Could not find the table" | [4. Missing tables](#4-missing-tables) |
| `PGRST202`, "Could not find the function" | [3. Schema not set up](#3-schema-not-set-up-or-migrations-pending) |
| `HTTP 401`, "Invalid API key", `PGRST301` | [2. Incorrect SUPABASE_KEY](#2-incorrect-supabase_key) |
| `42501`, "row-level security", "permission denied", `HTTP 403` | [6. RLS issue](#6-rls-issue) and [7. Wrong key type](#7-wrong-key-type) |
| "Bucket not found" | [5. Missing storage buckets](#5-missing-storage-buckets) |
| `ConnectError`, "Name or service not known", timeouts | [1. Incorrect SUPABASE_URL](#1-incorrect-supabase_url) |
| "AI temporarily unavailable", `RateLimitError`, `insufficient_quota` | [8. AI provider errors](#8-ai-provider-errors-openai) |
| "Supabase credentials missing." | [0. Secrets not loaded](#0-secrets-not-loaded) |

> **An `APIError` means Supabase was reached and refused the request.** The URL is almost certainly right. The cause is the key, the schema, or permissions (sections 2 to 7). A `ConnectError` or timeout means the URL or the project itself (section 1).

> **Upgraded the app recently?** The Dataset Workspace release added the `uploaded_datasets` table, the `workspace` bucket and the `health_check()` function. These are intentional: `uploaded_datasets` stores learners' own files, their profiles and their Dataset Journey step. It is not a misspelling of `generated_datasets`, which holds the Dataset Lab's synthetic datasets and has different columns. If the new code runs against an older database:
> - the app still starts;
> - the Dataset Workspace shows "not set up yet" and can't save datasets;
> - System Diagnostics lists the missing table and bucket.
>
> Fix: apply the pending migrations shown in System Diagnostics (section 3).

### Startup schema check

Every time the app starts (re-checked every 60 seconds), it confirms the live database has the tables the code needs:

| Missing | What happens |
|---|---|
| A **required** table: `student_id_counters`, `users_profile`, `progress`, `notebook_reviews` or `generated_datasets` | The app shows a **Database setup required** page naming the missing tables, with **Check again**. Nothing fails mid-page. |
| A **feature** table: `uploaded_datasets`, `decision_journal`, `portfolio_projects`, `stage_predictions` or `project_events` | The app runs normally. Only that feature (Dataset Workspace, Decision Journal, Portfolio Builder, Project Coach or Project Analytics) is disabled, with a notice. |
| The database cannot be reached | A warning at the top links to System Diagnostics. |

### Schema Consistency Check (for developers)

Before deploying a code change, run:

```bash
python -m database.schema_consistency
```

It compares the migrations with the data layer (`core.py`, `models.py`, `workspace_store.py`, `diagnostics.py`, `memory_client.py`): every table, every column the code reads or writes, every `rpc()` function, and every storage bucket. It exits with code 1 and lists each drift, for example:

```text
DRIFT: Code uses column 'uploaded_datasets.journey_stage' (models.py:372) but schema.sql does not define it.
```

The same check runs in `pytest` (`tests/test_schema_consistency.py`), so drift fails the test suite. It verifies the repository. The startup check and System Diagnostics verify the live database.

---

## 0. Secrets not loaded

**Symptom:** "Supabase credentials missing." on the welcome page, or the Credentials check fails with "SUPABASE_URL is missing from st.secrets".

**Verify:**
1. Streamlit Cloud: **Manage app, Settings, Secrets**. The content must be TOML at the top level, exactly like this:
   ```toml
   OPENAI_API_KEY = "sk-..."
   SUPABASE_URL = "https://abcdefghijklmnop.supabase.co"
   SUPABASE_KEY = "sb_secret_..."
   ```
2. Check for common mistakes:
   - Names misspelled or in lower case (`supabase_url` will not work).
   - Values without quotes.
   - Keys nested under a section such as `[supabase]`. The app reads top-level keys only.
3. Locally, the file must be `.streamlit/secrets.toml` next to `app.py`, not `secrets.toml.example`.

**Fix:** correct the secrets, click **Save**, then **Reboot app**.

## 1. Incorrect SUPABASE_URL

**Symptoms:**
- `ConnectError`, `Name or service not known` or `ConnectTimeout`.
- `PGRST125 Invalid path`.
- The Credentials check says "must not include a path".

**Verify:**
1. In Supabase, open the project and click **Connect** (or **Settings, Data API**). Copy the **Project URL**.
2. It must be exactly `https://<20-character-ref>.supabase.co`:
   - No `/rest/v1`.
   - No `/` followed by anything.
   - No `postgres://` database connection string.
3. Check the project isn't paused: the dashboard shows **Paused** with a **Resume** button on free plans after a week of inactivity.
4. From your computer (PowerShell), replacing the values:
   ```powershell
   $url = "https://abcdefghijklmnop.supabase.co"; $key = "sb_secret_..."
   Invoke-WebRequest "$url/rest/v1/" -Headers @{ apikey = $key } | Select-Object StatusCode
   ```
   Or with bash:
   ```bash
   curl -s -o /dev/null -w "%{http_code}\n" "$URL/rest/v1/" -H "apikey: $KEY"
   ```
   What the result means:
   - **200:** the URL and key are fine.
   - **401:** the key is wrong (section 2).
   - A DNS or connection error: the URL is wrong or the project is paused.

**Fix:** paste the Project URL into `SUPABASE_URL`, resume the project if it's paused, then reboot the app.

## 2. Incorrect SUPABASE_KEY

**Symptoms:** `HTTP 401 Unauthorized: Invalid API key`, `PGRST301`, `JWT` errors; the Connection test fails with "Supabase rejected SUPABASE_KEY".

**Verify:**
1. In Supabase: **Settings, API Keys**. Under **Secret keys**, reveal the key and copy all of it (`sb_secret_...`). On older projects, use **Legacy API keys, service_role**.
2. The key must come from the **same project** as `SUPABASE_URL`. If you have several projects, check the project name at the top of the dashboard. For legacy keys, diagnostics detects a project mismatch.
3. The key must be on a single line with no spaces. Diagnostics flags line breaks and spaces.
4. If the key was rotated or deleted in Supabase, the old one no longer works.

**Fix:** paste the correct secret key, save, reboot. With an `sb_secret_` key and old SDK versions, `Invalid JWT` can appear. In that case run `pip install -U supabase`, or use the legacy `service_role` key.

## 3. Schema not set up, or migrations pending

**Symptoms:**
- `PGRST202` "Could not find the function public.health_check" (or `allocate_student_id`).
- The Connection test shows a **warning**: "Connected... health_check() is missing".
- Many tables are reported missing.

**Verify** in **SQL Editor, New query**:
```sql
select public.health_check();                       -- expect: 1
select proname from pg_proc
where proname in ('allocate_student_id', 'health_check');   -- expect: both rows
```

- The **Migrations** check in System Diagnostics is red: "N pending" or "predates migrations".

**Verify** which migrations the database has:
```sql
select version, name, applied_at from public.schema_migrations order by version;
```
An error saying the table does not exist means the database was set up before migrations were introduced.

**Fix:**
- **Apply pending migration(s) in System Diagnostics:** open the pending migrations under **Migrations** and copy the SQL shown, then run it in the SQL Editor. The **Database setup required** page shows the same SQL. Every missing-table message names the migration that creates the table (for example "created by migration 005 project_coach").
- **First install of a brand-new project:** the pending list is every migration; `database/schema.sql` contains the same SQL in one file.
- Every migration runs in a transaction, only adds what is missing, and records itself in `schema_migrations`. Re-running one is harmless.
- Migrations never delete learner data. Details: [MIGRATIONS.md](MIGRATIONS.md).

## 4. Missing tables

**Symptoms:** `PGRST205 Could not find the table 'public.<name>'`; the Tables checks list the exact missing names.

**Verify** in **SQL Editor**. This lists only the missing tables:
```sql
select t as missing_table
from unnest(array['student_id_counters', 'users_profile', 'progress', 'notebook_reviews',
                  'generated_datasets', 'uploaded_datasets', 'decision_journal',
                  'portfolio_projects', 'stage_predictions', 'project_events', 'schema_migrations']) as t
where to_regclass('public.' || t) is null;
```
Expect **no rows**.

If tables exist but PostgREST still says it can't find them, its schema cache is stale. Run:
```sql
notify pgrst, 'reload schema';
```

**Fix:** apply the pending migrations (section 3), then rerun diagnostics.

## 5. Missing storage buckets

**Symptoms:** "Bucket not found" when uploading or downloading; the Storage checks list the missing bucket.

**Verify** in **SQL Editor**:
```sql
select b as missing_bucket
from unnest(array['notebooks', 'datasets', 'reports', 'workspace']) as b
where not exists (select 1 from storage.buckets where id = b);
```
Expect **no rows**. Also check that all buckets are private:
```sql
select id, public from storage.buckets order by id;   -- public = false for all four
```

**Fix:** apply the pending migrations (section 3), or go to **Storage, New bucket**, enter the exact name, leave **Public bucket** off and click **Create**. No storage policies are needed with the secret key.

## 6. RLS issue

ML Mentor AI enables Row Level Security on every table **with no policies**. The secret/service_role key bypasses RLS; any other key can read nothing and write nothing.

**Symptoms:**
- `42501 new row violates row-level security policy`.
- Profiles that "disappear": reads return nothing, with no error.
- The Write permission (RLS) check fails.

**Verify** in **SQL Editor**:
```sql
select relname, relrowsecurity from pg_class
where relname in ('users_profile', 'progress', 'notebook_reviews', 'generated_datasets',
                  'uploaded_datasets', 'decision_journal', 'student_id_counters');   -- relrowsecurity = true
select tablename, policyname from pg_policies where schemaname = 'public';   -- expect no rows
```

**Fix:**
- Use the secret key (section 7). Don't disable RLS or add permissive policies to make a publishable key work. That would expose every learner's data to anyone with the public key.
- If someone added policies, drop them: `drop policy "<name>" on public.<table>;`.

## 7. Wrong key type

| Key | Looks like | Works for ML Mentor AI? |
|---|---|---|
| Secret key | `sb_secret_...` | **Yes** (recommended) |
| Legacy service_role | JWT starting `eyJ...`, role `service_role` | **Yes** |
| Publishable key | `sb_publishable_...` | No: blocked by RLS |
| Legacy anon | JWT starting `eyJ...`, role `anon` | No: blocked by RLS |

**Symptoms:**
- The Credentials check says "SUPABASE_KEY is the publishable key" or "the anon key".
- `42501`, `HTTP 403`, or `permission denied for function allocate_student_id`.

**Verify:** System Diagnostics shows **Key type** at the top. Don't paste keys into third-party websites to decode them.

**Fix:** replace `SUPABASE_KEY` with the secret key from **Settings, API Keys, Secret keys**, save, reboot.

---

## 8. AI provider errors (OpenAI)

When the AI provider fails, learners are not blocked:
- **AI Instructor:** answers from the fallback mentor. With an active dataset, that means column explanations, a prioritised cleaning plan and the current Dataset Journey step. Without one, it teaches the lesson.
- **Notebook Review:** grades with the static analysis.
- **Dataset Workspace:** profiling, missing-value analysis, the column guide and the cleaning plan are all computed locally, so the Workspace never needs AI.

A notice names the provider, model, error and likely causes, and has a **Retry** button that works without reloading the page.

**Verify:** run **Settings, System Diagnostics**. The **AI health check** shows Provider, Model, API reachable, Model reachable and Completions. The completion test sends a 1-token request. It is the only check that detects quota and rate-limit problems, because looking up a model works even with no credit.

| Shown | Meaning | Fix | Retry helps? |
|---|---|---|---|
| **Quota exhausted** (`RateLimitError`, HTTP 429, `insufficient_quota`) | Credits used up, monthly budget reached, or billing not set up | platform.openai.com: **Settings, Billing** (add credit) and **Limits** (raise the budget). New credit can take a few minutes to apply | No, not until billing is fixed |
| **Rate limit exceeded** (HTTP 429, `rate_limit_exceeded`) | Requests or tokens per minute exceeded, e.g. a whole class at once | Wait the shown seconds; for classes, raise the usage tier | Yes, after the wait. The SDK also retries once automatically |
| **Invalid API key** (HTTP 401) | Key wrong, revoked or from another organisation | Create a new key and update `OPENAI_API_KEY` | No |
| **Model not available** (HTTP 404) | `OPENAI_MODEL` misspelled or not enabled for the project | Use `gpt-4o-mini` or a model the project can use | No |
| **Access denied** (HTTP 403) | Project model permissions or unsupported region | Check the project's model access | No |
| **Request timed out / Provider unreachable / Provider error** | Network problem or a provider outage | Check status.openai.com, then retry | Yes |

With `DEBUG_MODE = true`, each AI failure is logged with the exception type, model, HTTP status and code, request id, rate-limit headers, estimated prompt tokens, `max_tokens`, and the provider's message (API keys redacted). Successful calls log their exact token usage and latency.

## 9. Portfolio Builder

| Symptom | Cause | Fix |
|---|---|---|
| "Portfolio Builder is not set up yet" | Migration 004 not applied | Apply it from System Diagnostics (section 3) |
| "Project Coach is not set up yet", or saving rubric ratings fails | Migration 005 not applied | Apply it from System Diagnostics (section 3) |
| Project Analytics shows no projects | Migration 006 not applied, or no learner has opened a dataset since | Apply pending migrations; milestones are recorded from then on. Use "Reconstruct earlier projects" for older saved work |
| A milestone seems missing for a project | Tracking is best-effort and never interrupts learners; a failed write is only logged | Check the server log for "Could not record project events". The milestone is recorded again the next time the learner opens the project |
| Release verification step 4 or 5 fails | The server cannot build or package the sample project | The detail names the cause; most often `scikit-learn` or `matplotlib` is missing from the installed packages |
| Publish check fails in the Export tab | The repository would need manual editing | Each failing check says what is wrong (for example an empty section); fix it in the Write tab and build again |
| "Exported without sklearn on this server" | `scikit-learn` not installed | Check `requirements.txt` sits next to `app.py` and lists `scikit-learn`, then reboot the app. The export still works; modeling results appear when the learner runs the notebook |
| `ModuleNotFoundError: matplotlib` | `matplotlib` not installed | Same as above: it is in `requirements.txt` |
| "The notebook stopped with an error: ..." | A cell failed on this dataset | The export includes outputs up to that cell. The message names the error; revising the related decision (for example a different missing-value strategy) usually fixes it |
| "The dataset file is not available" | The upload's file is missing from the `workspace` bucket | Re-upload the dataset in the Dataset Workspace |

Reasoning scores are computed locally from a rubric (no AI call), so they work even when the AI provider is unavailable.

## When every check passes

1. In the app: onboard a test learner and check that you get `MLA-<year>-0001`.
2. In Supabase: open **Table Editor, users_profile** and check the row exists.
3. In the app: open **Dataset Workspace**, upload a small CSV and click **Learn using this dataset**.
4. In Supabase: check that a row appears in `uploaded_datasets` and a file appears in **Storage, workspace**.

Then remove `DEBUG_MODE` from the secrets if you added it.
