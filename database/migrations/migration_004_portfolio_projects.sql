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
