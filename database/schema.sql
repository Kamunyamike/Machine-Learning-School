-- =============================================================================
-- ML Mentor AI · V1 Supabase schema
-- Run once in Supabase → SQL Editor → New query → paste → Run.
-- Safe to re-run: every statement is idempotent.
--
-- Identity: every learner gets a sequential student_id, MLA-YYYY-NNNN
-- (e.g. MLA-2026-0001), generated atomically by the database at onboarding.
-- student_id is the key for ALL internal references; student_name is for
-- display only and need not be unique.
--
-- If you ran an EARLIER DRAFT of this schema, reset first (V1 is not live yet):
--   drop table if exists public.progress, public.notebook_reviews,
--     public.generated_datasets, public.uploaded_datasets, public.users_profile,
--     public.student_id_counters cascade;
--
-- Upgrading from the first V1 release: just re-run this file. It adds the
-- uploaded_datasets table, the 'workspace' bucket and health_check() (used by
-- Settings > System Diagnostics) and leaves your data alone.
-- =============================================================================

-- -----------------------------------------------------------------------------
-- 0. Student ID allocation: one counter row per year, incremented atomically.
--    allocate_student_id() → 'MLA-2026-0001', 'MLA-2026-0002', ...
--    (numbers grow past 9999 as 'MLA-2026-10000' rather than wrapping).
-- -----------------------------------------------------------------------------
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

-- -----------------------------------------------------------------------------
-- 1. Learner profiles
-- -----------------------------------------------------------------------------
create table if not exists public.users_profile (
    id                bigint generated always as identity primary key,
    student_id        text        not null unique
                      default public.allocate_student_id()
                      check (student_id ~ '^MLA-[0-9]{4}-[0-9]{4,}$'),
    student_name      text        not null
                      check (char_length(student_name) between 2 and 60),   -- display only
    goal              text        not null,
    level             text        not null default 'Beginner'
                      check (level in ('Beginner', 'Intermediate', 'Advanced')),
    learning_path     text,                      -- active path id, e.g. 'machine_learning'
    recommended_path  text,                      -- from the readiness assessment
    readiness         jsonb,                     -- assessment scores, answers summary, reasons
    created_at        timestamptz not null default now(),
    updated_at        timestamptz not null default now()
);

-- -----------------------------------------------------------------------------
-- 2. Lesson progress: one row per (student, lesson)
-- -----------------------------------------------------------------------------
create table if not exists public.progress (
    id          bigint generated always as identity primary key,
    student_id  text        not null
                references public.users_profile (student_id) on delete cascade,
    path        text        not null,
    lesson      text        not null,
    status      text        not null default 'in_progress'
                check (status in ('in_progress', 'completed')),
    score       integer     check (score between 0 and 100),   -- self-rated confidence × 20
    reflection  text,
    updated_at  timestamptz not null default now(),
    unique (student_id, lesson)
);

-- -----------------------------------------------------------------------------
-- 3. Notebook reviews: feedback holds the full JSON report incl. static analysis
-- -----------------------------------------------------------------------------
create table if not exists public.notebook_reviews (
    id             bigint generated always as identity primary key,
    student_id     text        not null
                   references public.users_profile (student_id) on delete cascade,
    filename       text        not null,
    score          integer     not null check (score between 0 and 100),
    feedback       jsonb       not null,
    notebook_path  text,        -- object key in the 'notebooks' bucket
    report_path    text,        -- object key in the 'reports' bucket
    created_at     timestamptz not null default now()
);

-- -----------------------------------------------------------------------------
-- 4. Generated practice datasets
-- -----------------------------------------------------------------------------
create table if not exists public.generated_datasets (
    id            bigint generated always as identity primary key,
    student_id    text        not null
                  references public.users_profile (student_id) on delete cascade,
    domain        text        not null,
    difficulty    text        not null,
    rows          integer     not null check (rows > 0),
    dataset_name  text        not null,
    storage_path  text,         -- object key in the 'datasets' bucket
    created_at    timestamptz not null default now()
);

-- Learner's own datasets (Dataset Workspace). profile = dataset_profiler output;
-- journey_stage = 0..7 position in the 8-step guided Dataset Journey.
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
    storage_path  text,         -- object key in the 'workspace' bucket
    created_at    timestamptz not null default now(),
    updated_at    timestamptz not null default now()
);

create index if not exists progress_student_idx on public.progress (student_id);
create index if not exists reviews_student_idx  on public.notebook_reviews (student_id, created_at desc);
create index if not exists datasets_student_idx on public.generated_datasets (student_id, created_at desc);
create index if not exists uploads_student_idx  on public.uploaded_datasets (student_id, updated_at desc);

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

-- -----------------------------------------------------------------------------
-- 5. Row Level Security
-- The app uses the server-side SECRET key, which bypasses RLS. RLS with NO
-- policies means the public (anon/publishable) key can read/write nothing.
-- Supabase Auth policies are added in a later release (docs/ARCHITECTURE.md §8).
-- -----------------------------------------------------------------------------
alter table public.student_id_counters enable row level security;
alter table public.users_profile      enable row level security;
alter table public.progress           enable row level security;
alter table public.notebook_reviews   enable row level security;
alter table public.generated_datasets enable row level security;
alter table public.uploaded_datasets  enable row level security;

-- -----------------------------------------------------------------------------
-- 6. Storage buckets (private). Object keys: <student_id>/<timestamp>_<file>
-- -----------------------------------------------------------------------------
insert into storage.buckets (id, name, public)
values ('notebooks', 'notebooks', false),
       ('datasets',  'datasets',  false),
       ('reports',   'reports',   false),
       ('workspace', 'workspace', false)
on conflict (id) do nothing;
