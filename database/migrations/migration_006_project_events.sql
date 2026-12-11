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
