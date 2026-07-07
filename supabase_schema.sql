-- ═══════════════════════════════════════════════════════════════════════════
-- EnergyGuard India — Supabase Schema
-- Run this in your Supabase SQL Editor:
--   https://supabase.com/dashboard/project/mbvwzlaupfpgafprcvzl/sql/new
-- ═══════════════════════════════════════════════════════════════════════════

-- News articles table
CREATE TABLE IF NOT EXISTS news_articles (
  id              UUID          DEFAULT gen_random_uuid() PRIMARY KEY,
  title           TEXT          NOT NULL,
  description     TEXT,
  url             TEXT          UNIQUE NOT NULL,
  source          TEXT,
  published_at    TIMESTAMPTZ,
  energy_type     TEXT,
  sentiment_tag   TEXT,
  state_mentioned TEXT,
  relevance_score INTEGER       DEFAULT 0,
  created_at      TIMESTAMPTZ   DEFAULT NOW()
);

-- Indexes for fast filtering queries
CREATE INDEX IF NOT EXISTS idx_news_published_at    ON news_articles (published_at DESC);
CREATE INDEX IF NOT EXISTS idx_news_energy_type     ON news_articles (energy_type);
CREATE INDEX IF NOT EXISTS idx_news_sentiment_tag   ON news_articles (sentiment_tag);
CREATE INDEX IF NOT EXISTS idx_news_state_mentioned ON news_articles (state_mentioned);
CREATE INDEX IF NOT EXISTS idx_news_created_at      ON news_articles (created_at DESC);

-- Enable Row Level Security (RLS) — anon key gets read-only access
ALTER TABLE news_articles ENABLE ROW LEVEL SECURITY;

-- Policy: anyone with the anon key can read articles
CREATE POLICY "Public read access"
  ON news_articles
  FOR SELECT
  USING (true);

-- Policy: only service_role can insert / update / delete
CREATE POLICY "Service role write access"
  ON news_articles
  FOR ALL
  USING (auth.role() = 'service_role');

-- ═══════════════════════════════════════════════════════════════════════════
-- Plant Registry (Step 2)
-- ═══════════════════════════════════════════════════════════════════════════

CREATE TABLE IF NOT EXISTS plant_registry (
  plant_id           TEXT          PRIMARY KEY,
  plant_name         TEXT          NOT NULL,
  fuel_type          TEXT,
  capacity_mw        FLOAT,
  latitude           FLOAT,
  longitude          FLOAT,
  state              TEXT,
  district           TEXT,
  city               TEXT,
  owner              TEXT,
  operator           TEXT,
  commissioning_year INTEGER,
  status             TEXT,
  location_accuracy  TEXT,
  wiki_url           TEXT,
  data_source        TEXT,
  fraud_label        TEXT,
  fraud_score        FLOAT,
  last_updated       TIMESTAMPTZ   DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_registry_state      ON plant_registry (state);
CREATE INDEX IF NOT EXISTS idx_registry_fuel_type  ON plant_registry (fuel_type);
CREATE INDEX IF NOT EXISTS idx_registry_fraud_score ON plant_registry (fraud_score DESC NULLS LAST);
CREATE INDEX IF NOT EXISTS idx_registry_plant_name ON plant_registry (plant_name);
CREATE INDEX IF NOT EXISTS idx_registry_owner      ON plant_registry (owner);

ALTER TABLE plant_registry ENABLE ROW LEVEL SECURITY;
CREATE POLICY "Public read access"       ON plant_registry FOR SELECT USING (true);
CREATE POLICY "Service role write access" ON plant_registry FOR ALL    USING (auth.role() = 'service_role');

-- ═══════════════════════════════════════════════════════════════════════════
-- Fraud Cases (Step 2)
-- ═══════════════════════════════════════════════════════════════════════════

CREATE TABLE IF NOT EXISTS fraud_cases (
  case_id              TEXT    PRIMARY KEY,
  company_name         TEXT,
  plant_name           TEXT,
  state                TEXT,
  technology           TEXT,
  fraud_type           TEXT,
  penalty_amount_inr   BIGINT,
  penalty_desc         TEXT,
  year                 INTEGER,
  regulatory_body      TEXT,
  source               TEXT,
  description          TEXT,
  confidence           TEXT,
  data_source          TEXT
);

CREATE INDEX IF NOT EXISTS idx_cases_company ON fraud_cases (company_name);
CREATE INDEX IF NOT EXISTS idx_cases_state   ON fraud_cases (state);
CREATE INDEX IF NOT EXISTS idx_cases_year    ON fraud_cases (year DESC);

ALTER TABLE fraud_cases ENABLE ROW LEVEL SECURITY;
CREATE POLICY "Public read access"        ON fraud_cases FOR SELECT USING (true);
CREATE POLICY "Service role write access"  ON fraud_cases FOR ALL    USING (auth.role() = 'service_role');

-- ═══════════════════════════════════════════════════════════════════════════
-- Generation Timeseries (Step 4 — create now, populate later)
-- ═══════════════════════════════════════════════════════════════════════════

CREATE TABLE IF NOT EXISTS generation_timeseries (
  id           BIGSERIAL   PRIMARY KEY,
  plant_id     TEXT        REFERENCES plant_registry(plant_id) ON DELETE SET NULL,
  plant_name   TEXT        NOT NULL,
  state        TEXT,
  year         INTEGER     NOT NULL,
  month        INTEGER,
  actual_mwh   FLOAT,
  programmed_mwh FLOAT,
  source       TEXT,
  created_at   TIMESTAMPTZ DEFAULT NOW(),
  UNIQUE (plant_name, year, month, source)
);

CREATE INDEX IF NOT EXISTS idx_ts_plant_id  ON generation_timeseries (plant_id);
CREATE INDEX IF NOT EXISTS idx_ts_year_month ON generation_timeseries (year DESC, month DESC);

ALTER TABLE generation_timeseries ENABLE ROW LEVEL SECURITY;
CREATE POLICY "Public read access"        ON generation_timeseries FOR SELECT USING (true);
CREATE POLICY "Service role write access"  ON generation_timeseries FOR ALL    USING (auth.role() = 'service_role');

-- ═══════════════════════════════════════════════════════════════════════════
-- Plant Alerts (Step 6)
-- ═══════════════════════════════════════════════════════════════════════════

CREATE TABLE IF NOT EXISTS plant_alerts (
  id           SERIAL      PRIMARY KEY,
  plant_id     TEXT        REFERENCES plant_registry(plant_id) ON DELETE CASCADE,
  alert_type   TEXT        NOT NULL,
  alert_data   JSONB,
  severity     TEXT        NOT NULL DEFAULT 'medium',
  resolved     BOOLEAN     NOT NULL DEFAULT FALSE,
  created_at   TIMESTAMPTZ DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_alerts_plant    ON plant_alerts (plant_id);
CREATE INDEX IF NOT EXISTS idx_alerts_created  ON plant_alerts (created_at DESC);
CREATE INDEX IF NOT EXISTS idx_alerts_severity ON plant_alerts (severity) WHERE resolved = FALSE;
