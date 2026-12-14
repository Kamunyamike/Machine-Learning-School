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
