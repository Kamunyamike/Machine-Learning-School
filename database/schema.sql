-- =============================================================================
-- ML Mentor AI: complete database schema (GENERATED FILE, do not edit)
--
-- Built from database/migrations/ by `python -m database.migrator build`.
-- To change the schema, add a new migration file instead (see docs/MIGRATIONS.md).
--
-- New project: paste this whole file into Supabase > SQL Editor > New query > Run.
-- Existing project: run only the migrations that Settings > System Diagnostics
-- lists as pending (or `python -m database.migrator pending --applied ...`).
-- Every migration is idempotent and preserves learner data, so re-running this
-- file is also safe.
--
-- Migrations included: 001 initial_schema, 002 dataset_workspace, 003 decision_journal, 004 portfolio_projects, 005 project_coach, 006 project_events, 007 ai_usage
-- =============================================================================

-- >>> migration_001_initial_schema.sql
-- =============================================================================
-- Migration 001: initial schema (V1 core)
--   Student ID allocation, users_profile, progress, notebook_reviews,
--   generated_datasets, Row Level Security, private buckets notebooks,
--   datasets, reports, and the schema_migrations tracking table.
-- Idempotent and data-preserving: safe on an empty project and on a project
-- created from an earlier schema.sql.
-- =============================================================================
begin;

-- Which migrations have been applied (read by Settings > System Diagnostics).
create table if not exists public.schema_migrations (
    version     integer     primary key,
    name        text        not null,
    applied_at  timestamptz not null default now()
);
alter table public.schema_migrations enable row level security;

-- Student ID allocation: one counter row per year, incremented atomically.
-- allocate_student_id() -> 'MLA-2026-0001', 'MLA-2026-0002', ...
-- (numbers grow past 9999 as 'MLA-2026-10000' rather than wrapping).
create table if not exists public.student_id_counters (
    year        integer primary key,
    last_value  integer not null default 0
);

create or replace function public.allocate_student_id()
returns text
language plpgsql
security definer
set search_path = public
as $$
declare
    yr integer := extract(year from (now() at time zone 'utc'))::integer;
    n  integer;
begin
    insert into public.student_id_counters as c (year, last_value)
    values (yr, 1)
    on conflict (year) do update set last_value = c.last_value + 1
    returning c.last_value into n;
    return format('MLA-%s-%s', yr, lpad(n::text, greatest(4, length(n::text)), '0'));
end;
$$;

revoke all on function public.allocate_student_id() from public;
do $$
begin
    if exists (select 1 from pg_roles where rolname = 'service_role') then
        grant execute on function public.allocate_student_id() to service_role;
    end if;
end;
$$;

-- Learner profiles. student_id is the key for all references; the name is display only.
create table if not exists public.users_profile (
    id                bigint generated always as identity primary key,
    student_id        text        not null unique
                      default public.allocate_student_id()
                      check (student_id ~ '^MLA-[0-9]{4}-[0-9]{4,}$'),
    student_name      text        not null
                      check (char_length(student_name) between 2 and 60),
    goal              text        not null,
    level             text        not null default 'Beginner'
                      check (level in ('Beginner', 'Intermediate', 'Advanced')),
    learning_path     text,
    recommended_path  text,
    readiness         jsonb,
    created_at        timestamptz not null default now(),
    updated_at        timestamptz not null default now()
);

-- Lesson progress: one row per (student, lesson).
create table if not exists public.progress (
    id          bigint generated always as identity primary key,
    student_id  text        not null
                references public.users_profile (student_id) on delete cascade,
    path        text        not null,
    lesson      text        not null,
    status      text        not null default 'in_progress'
                check (status in ('in_progress', 'completed')),
    score       integer     check (score between 0 and 100),
    reflection  text,
    updated_at  timestamptz not null default now(),
    unique (student_id, lesson)
);

-- Notebook reviews: feedback holds the full JSON report including static analysis.
create table if not exists public.notebook_reviews (
    id             bigint generated always as identity primary key,
    student_id     text        not null
                   references public.users_profile (student_id) on delete cascade,
    filename       text        not null,
    score          integer     not null check (score between 0 and 100),
    feedback       jsonb       not null,
    notebook_path  text,
    report_path    text,
    created_at     timestamptz not null default now()
);

-- Generated practice datasets (Dataset Lab).
create table if not exists public.generated_datasets (
    id            bigint generated always as identity primary key,
    student_id    text        not null
                  references public.users_profile (student_id) on delete cascade,
    domain        text        not null,
    difficulty    text        not null,
    rows          integer     not null check (rows > 0),
    dataset_name  text        not null,
    storage_path  text,
    created_at    timestamptz not null default now()
);

create index if not exists progress_student_idx on public.progress (student_id);
create index if not exists reviews_student_idx  on public.notebook_reviews (student_id, created_at desc);
create index if not exists datasets_student_idx on public.generated_datasets (student_id, created_at desc);

-- Row Level Security with no policies: the server-side secret key bypasses RLS,
-- the public (anon/publishable) key can read and write nothing.
alter table public.student_id_counters enable row level security;
alter table public.users_profile      enable row level security;
alter table public.progress           enable row level security;
alter table public.notebook_reviews   enable row level security;
alter table public.generated_datasets enable row level security;

-- Private storage buckets. Object keys: <student_id>/<timestamp>_<file>
insert into storage.buckets (id, name, public)
values ('notebooks', 'notebooks', false),
       ('datasets',  'datasets',  false),
       ('reports',   'reports',   false)
on conflict (id) do nothing;

insert into public.schema_migrations (version, name) values (1, 'initial_schema')
on conflict (version) do nothing;

commit;

-- >>> migration_002_dataset_workspace.sql
-- =============================================================================
-- Migration 002: Dataset Workspace
--   uploaded_datasets (learners' own files, profile, Dataset Journey step),
--   the private 'workspace' bucket, and health_check() for diagnostics.
-- Idempotent and data-preserving.
-- =============================================================================
begin;

create table if not exists public.uploaded_datasets (
    id            bigint generated always as identity primary key,
    student_id    text        not null
                  references public.users_profile (student_id) on delete cascade,
    filename      text        not null,
    file_format   text        not null check (file_format in ('csv', 'excel', 'parquet')),
    rows          integer     not null check (rows > 0),
    columns       integer     not null check (columns > 0),
    profile       jsonb       not null,
    journey_stage integer     not null default 0 check (journey_stage between 0 and 7),
    storage_path  text,
    created_at    timestamptz not null default now(),
    updated_at    timestamptz not null default now()
);
create index if not exists uploads_student_idx on public.uploaded_datasets (student_id, updated_at desc);
alter table public.uploaded_datasets enable row level security;

insert into storage.buckets (id, name, public)
values ('workspace', 'workspace', false)
on conflict (id) do nothing;

-- Connection test used by Settings > System Diagnostics: rpc('health_check') runs SELECT 1.
create or replace function public.health_check()
returns integer
language sql
stable
as $$ select 1 $$;

revoke all on function public.health_check() from public;
do $$
begin
    if exists (select 1 from pg_roles where rolname = 'service_role') then
        grant execute on function public.health_check() to service_role;
    end if;
end $$;

insert into public.schema_migrations (version, name) values (2, 'dataset_workspace')
on conflict (version) do nothing;

commit;

-- >>> migration_003_decision_journal.sql
-- =============================================================================
-- Migration 003: Decision Journal
--   One row per learner decision on an uploaded dataset (target, missing
--   values, duplicates, encoding, scaling, model) with the learner's reason and
--   what happened after. Append-only: a revision is a new row.
-- Idempotent and data-preserving.
-- =============================================================================
begin;

create table if not exists public.decision_journal (
    id             bigint generated always as identity primary key,
    student_id     text        not null
                   references public.users_profile (student_id) on delete cascade,
    upload_id      bigint      not null
                   references public.uploaded_datasets (id) on delete cascade,
    decision_type  text        not null check (decision_type in
                   ('target', 'missing_values', 'duplicates', 'encoding', 'scaling', 'model')),
    subject        text        not null default '',
    choice         text        not null,
    reason         text        not null,
    outcome        text        not null default '',
    details        jsonb       not null default '{}'::jsonb,
    created_at     timestamptz not null default now(),
    updated_at     timestamptz not null default now()
);
create index if not exists decisions_upload_idx  on public.decision_journal (upload_id, created_at);
create index if not exists decisions_student_idx on public.decision_journal (student_id, created_at desc);
alter table public.decision_journal enable row level security;

insert into public.schema_migrations (version, name) values (3, 'decision_journal')
on conflict (version) do nothing;

commit;

-- >>> migration_004_portfolio_projects.sql
-- =============================================================================
-- Migration 004: Portfolio Project Builder
--   The learner-written parts of a portfolio project, one per uploaded
--   dataset: title, problem statement, audience, key findings, limitations,
--   next steps and what they learned. Everything else in the portfolio is
--   generated from the dataset, the Decision Journal and the analysis.
-- Idempotent and data-preserving.
-- =============================================================================
begin;

create table if not exists public.portfolio_projects (
    id                 bigint generated always as identity primary key,
    student_id         text        not null
                       references public.users_profile (student_id) on delete cascade,
    upload_id          bigint      not null unique
                       references public.uploaded_datasets (id) on delete cascade,
    title              text        not null default '',
    problem_statement  text        not null default '',
    audience           text        not null default '',
    key_findings       text        not null default '',
    limitations        text        not null default '',
    next_steps         text        not null default '',
    what_i_learned     text        not null default '',
    created_at         timestamptz not null default now(),
    updated_at         timestamptz not null default now()
);
create index if not exists portfolio_student_idx on public.portfolio_projects (student_id, updated_at desc);
alter table public.portfolio_projects enable row level security;

insert into public.schema_migrations (version, name) values (4, 'portfolio_projects')
on conflict (version) do nothing;

commit;

-- >>> migration_005_project_coach.sql
-- =============================================================================
-- Migration 005: Project Coach
--   stage_predictions: before the mentor's recommendation at each stage of the
--   Dataset Workspace, the learner predicts which option they would choose,
--   what will happen and why. The mentor's choice and the actual result are
--   stored next to it, so learning happens through comparison.
--   portfolio_projects.self_assessment: the learner's rating of their own
--   project against the project rubric, compared with the evidence.
-- Idempotent and data-preserving: one new table and one new column with a
-- default, so existing rows stay valid.
-- =============================================================================
begin;

create table if not exists public.stage_predictions (
    id                bigint generated always as identity primary key,
    student_id        text        not null
                      references public.users_profile (student_id) on delete cascade,
    upload_id         bigint      not null
                      references public.uploaded_datasets (id) on delete cascade,
    stage             text        not null,
    challenge         text        not null,
    subject           text        not null default '',
    predicted_choice  text        not null default '',
    expectation       text        not null default '',
    reason            text        not null default '',
    mentor_choice     text        not null default '',
    actual            text        not null default '',
    matched           boolean,
    details           jsonb       not null default '{}'::jsonb,
    created_at        timestamptz not null default now(),
    updated_at        timestamptz not null default now()
);
create index if not exists predictions_upload_idx on public.stage_predictions (upload_id, created_at);
create index if not exists predictions_student_idx on public.stage_predictions (student_id, created_at);
alter table public.stage_predictions enable row level security;

alter table public.portfolio_projects
    add column if not exists self_assessment jsonb not null default '{}'::jsonb;

insert into public.schema_migrations (version, name) values (5, 'project_coach')
on conflict (version) do nothing;

commit;

-- >>> migration_006_project_events.sql
-- =============================================================================
-- Migration 006: Project Completion Analytics
--   project_events records the first time each project reaches a milestone:
--   dataset_uploaded, roadmap_generated, cleaning_completed, eda_completed,
--   features_completed, model_trained, portfolio_exported. The funnel of these
--   milestones is the primary product KPI: where do learners stop?
--   A project is one dataset of one learner (project_key); upload_id is set once
--   the dataset is saved. Each milestone is recorded once per project.
-- Idempotent and data-preserving: one new table.
-- =============================================================================
begin;

create table if not exists public.project_events (
    id           bigint generated always as identity primary key,
    student_id   text        not null
                 references public.users_profile (student_id) on delete cascade,
    project_key  text        not null,
    upload_id    bigint      references public.uploaded_datasets (id) on delete set null,
    event        text        not null,
    details      jsonb       not null default '{}'::jsonb,
    created_at   timestamptz not null default now(),
    unique (project_key, event)
);
create index if not exists project_events_created_idx on public.project_events (created_at);
create index if not exists project_events_student_idx on public.project_events (student_id, created_at);
alter table public.project_events enable row level security;

insert into public.schema_migrations (version, name) values (6, 'project_events')
on conflict (version) do nothing;

commit;

-- >>> migration_007_ai_usage.sql
-- =============================================================================
-- Migration 007: AI usage and cost tracking
--   One row per external AI call made through the AI gateway: provider, model,
--   operation, tokens, estimated cost, latency, and the failure category when
--   it failed. The monthly sum of estimated_cost drives MONTHLY_AI_BUDGET (warn
--   at 80%, switch to OFFLINE_ONLY at 100%). No learner identifiers or prompt
--   text are stored.
-- Idempotent and data-preserving: one new table.
-- =============================================================================
begin;

create table if not exists public.ai_usage (
    id                 bigint generated always as identity primary key,
    provider           text           not null,
    model              text           not null default '',
    operation          text           not null default '',
    prompt_tokens      integer        not null default 0,
    completion_tokens  integer        not null default 0,
    estimated_cost     numeric(12, 6) not null default 0,
    latency_ms         integer        not null default 0,
    ok                 boolean        not null default true,
    error_category     text           not null default '',
    created_at         timestamptz    not null default now()
);
create index if not exists ai_usage_created_idx on public.ai_usage (created_at);
alter table public.ai_usage enable row level security;

insert into public.schema_migrations (version, name) values (7, 'ai_usage')
on conflict (version) do nothing;

commit;
