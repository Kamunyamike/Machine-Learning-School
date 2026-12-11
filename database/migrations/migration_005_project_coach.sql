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
