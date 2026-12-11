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
