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
