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
