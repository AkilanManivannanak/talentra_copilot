create extension if not exists btree_gist;

create table if not exists users (
  id integer generated always as identity primary key,
  email text not null unique,
  name text not null,
  role text not null check (role in ('viewer', 'coordinator', 'admin')),
  password_hash text
);
create table if not exists sessions (
  token_hash text primary key,
  user_id integer not null references users(id) on delete cascade,
  expires_at timestamptz not null
);
create table if not exists candidates (
  id integer generated always as identity primary key,
  name text not null,
  email text not null unique,
  timezone text not null default 'America/New_York',
  role_title text not null,
  stage text not null default 'Screening',
  talentra_id text,
  airtable_id text
);
create table if not exists interviewers (
  id integer generated always as identity primary key,
  name text not null,
  email text not null unique,
  timezone text not null default 'America/New_York',
  start_hour integer not null default 9,
  end_hour integer not null default 17
);
create table if not exists busy (
  interviewer_id integer not null references interviewers(id) on delete cascade,
  starts_at timestamptz not null,
  ends_at timestamptz not null,
  check (ends_at > starts_at)
);
create table if not exists interviews (
  id integer generated always as identity primary key,
  candidate_id integer not null references candidates(id),
  interviewer_id integer not null references interviewers(id),
  starts_at timestamptz not null,
  ends_at timestamptz not null,
  status text not null default 'booked' check (status in ('booked', 'cancelled')),
  -- The database refuses a double booking even if two people approve at the same moment.
  constraint no_double_booking exclude using gist (
    interviewer_id with =, tstzrange(starts_at, ends_at) with &&
  ) where (status = 'booked')
);
create table if not exists offers (
  id integer generated always as identity primary key,
  candidate_id integer not null references candidates(id),
  interviewer_id integer not null references interviewers(id),
  slots jsonb not null,
  status text not null default 'open' check (status in ('open', 'closed'))
);
create unique index if not exists one_open_offer on offers (candidate_id) where status = 'open';
create table if not exists messages (
  id integer generated always as identity primary key,
  external_id text unique,
  candidate_id integer not null references candidates(id),
  body text not null,
  received_at timestamptz not null default now()
);
create table if not exists proposals (
  id integer generated always as identity primary key,
  message_id integer references messages(id),
  candidate_id integer not null references candidates(id),
  intent text not null,
  action jsonb not null,
  draft text not null,
  quote text not null default '',
  reason text not null default '',
  source text not null default 'rules',
  needs_care boolean not null default false,
  version integer not null default 1,
  status text not null default 'pending' check (status in ('pending', 'approved', 'dismissed')),
  corrected boolean not null default false,
  created_at timestamptz not null default now(),
  decided_at timestamptz,
  decided_by integer references users(id),
  handling_seconds integer
);
create table if not exists corrections (
  id integer generated always as identity primary key,
  proposal_id integer not null references proposals(id),
  from_intent text not null,
  to_intent text not null,
  phrase text,
  created_by integer not null references users(id),
  created_at timestamptz not null default now()
);
create table if not exists learned_phrases (
  phrase text primary key,
  intent text not null,
  created_by integer not null references users(id)
);
create table if not exists outbox (
  id integer generated always as identity primary key,
  proposal_id integer not null references proposals(id),
  channel text not null,
  payload jsonb not null,
  status text not null default 'queued' check (status in ('queued', 'done', 'failed', 'not_connected')),
  attempts integer not null default 0,
  error text,
  unique (proposal_id, channel)
);
create table if not exists ai_calls (
  id integer generated always as identity primary key,
  at timestamptz not null default now(),
  model text not null,
  input_tokens integer not null default 0,
  output_tokens integer not null default 0,
  cost_usd double precision not null default 0,
  latency_ms integer not null default 0,
  outcome text not null
);
create table if not exists settings (key text primary key, value jsonb not null);
create table if not exists audit (
  id integer generated always as identity primary key,
  at timestamptz not null,
  actor text not null,
  action text not null,
  entity text not null,
  detail text not null,
  prev_hash text not null,
  hash text not null
);

-- Added after the first release, so existing databases pick these up on start.
alter table messages add column if not exists thread_id text;
alter table messages add column if not exists rfc_id text;
alter table messages add column if not exists subject text;
alter table busy add column if not exists source text not null default 'manual';
alter table interviewers add column if not exists calendar_note text;

create table if not exists google_connection (
  id integer primary key default 1 check (id = 1),
  mailbox text not null,
  refresh_token text not null, -- encrypted, see google.ts
  connected_by integer not null references users(id),
  last_sync timestamptz,
  problem text
);
create table if not exists oauth_states (
  state_hash text primary key,
  user_id integer not null references users(id) on delete cascade,
  expires_at timestamptz not null
);
create table if not exists accounts (
  id integer generated always as identity primary key,
  name text not null unique,
  ticker text
);
create table if not exists account_notes (
  id integer generated always as identity primary key,
  account_id integer not null references accounts(id) on delete cascade,
  happened_on date not null,
  body text not null
);
create table if not exists briefs (
  id integer generated always as identity primary key,
  account_id integer not null references accounts(id) on delete cascade,
  created_at timestamptz not null default now(),
  created_by integer not null references users(id),
  written_by text not null,
  lines jsonb not null,
  sources jsonb not null,
  dropped integer not null default 0,
  gaps jsonb not null default '[]',
  useful boolean
);

-- Notes read from HubSpot. The id stops the same note being added twice.
alter table account_notes add column if not exists hubspot_id text unique;

-- Sales: deals come from HubSpot, follow-ups are proposals, and crm_writes is the queue of approved work.
create table if not exists deals (
  id integer generated always as identity primary key,
  hubspot_id text unique,
  name text not null,
  company text,
  stage text not null default '',
  amount double precision,
  next_step text not null default '',
  contact_name text,
  contact_email text,
  open boolean not null default true,
  synced_at timestamptz
);
create table if not exists follow_ups (
  id integer generated always as identity primary key,
  deal_id integer not null references deals(id),
  call_date date not null,
  notes text not null,
  items jsonb not null,
  subject text not null,
  email text not null,
  source text not null,
  needs_care boolean not null default false,
  dropped integer not null default 0,
  version integer not null default 1,
  status text not null default 'pending' check (status in ('pending', 'approved', 'dismissed')),
  created_by text not null,
  created_at timestamptz not null default now(),
  decided_at timestamptz,
  decided_by integer references users(id),
  handling_seconds integer,
  edited boolean not null default false
);
create unique index if not exists one_pending_follow_up on follow_ups (deal_id) where status = 'pending';
create index if not exists follow_ups_by_deal on follow_ups (deal_id, id);
create index if not exists open_deals on deals (name) where open;
create table if not exists crm_writes (
  id integer generated always as identity primary key,
  follow_up_id integer not null references follow_ups(id),
  kind text not null check (kind in ('note', 'task', 'next_step', 'gmail_draft')),
  payload jsonb not null,
  -- unsure: the request was sent but no answer came back, so repeating it could create a second copy.
  status text not null default 'queued' check (status in ('queued', 'working', 'done', 'failed', 'unsure', 'not_connected')),
  attempts integer not null default 0,
  next_at timestamptz not null default now(),
  lease_until timestamptz,
  external_id text,
  error text
);
create index if not exists crm_writes_by_follow_up on crm_writes (follow_up_id);
create index if not exists crm_writes_due on crm_writes (next_at) where status in ('queued', 'working');

-- Other AI agents that may use this app, each with its own identity and permissions.
create table if not exists agents (
  id integer generated always as identity primary key,
  name text not null unique,
  client_id text not null unique,
  secret_hash text not null,
  scopes jsonb not null,
  created_by integer not null references users(id),
  created_at timestamptz not null default now(),
  revoked_at timestamptz,
  last_used timestamptz
);
create table if not exists agent_tokens (
  token_hash text primary key,
  agent_id integer not null references agents(id) on delete cascade,
  scopes jsonb not null,
  expires_at timestamptz not null
);

alter table interviews add column if not exists calendar_event text;

-- Reviews: invoices, support tickets and screening alerts. Each is checked against records, then a person decides.
create table if not exists vendors (
  id integer generated always as identity primary key,
  name text not null unique,
  bank_last4 text not null check (bank_last4 ~ '^[0-9]{4}$')
);
create table if not exists purchase_orders (
  number text primary key,
  vendor_id integer not null references vendors(id),
  cents bigint not null check (cents > 0),
  received boolean not null default false
);
create table if not exists help_articles (
  id integer generated always as identity primary key,
  title text not null unique,
  body text not null
);
create table if not exists watchlist (
  id integer generated always as identity primary key,
  name text not null,
  aliases jsonb not null default '[]',
  born text, -- YYYY or YYYY-MM-DD, as the list gives it
  country text,
  source text not null
);
create table if not exists reviews (
  id integer generated always as identity primary key,
  kind text not null check (kind in ('invoice', 'ticket', 'alert')),
  title text not null,
  input text not null,
  facts jsonb not null,
  checks jsonb not null,
  advice text not null,
  why text not null,
  draft text not null default '',
  source text not null,
  status text not null default 'pending' check (status in ('pending', 'decided')),
  decision text,
  note text not null default '',
  created_by text not null,
  created_at timestamptz not null default now(),
  decided_by integer references users(id),
  decided_at timestamptz,
  handling_seconds integer
);
create index if not exists open_reviews on reviews (created_at) where status = 'pending';
create table if not exists payables (
  review_id integer primary key references reviews(id),
  vendor_id integer not null references vendors(id),
  number text not null,
  po text references purchase_orders(number),
  cents bigint not null,
  approved_at timestamptz not null,
  -- The database refuses to approve the same invoice twice, even if two people press approve together.
  unique (vendor_id, number)
);
