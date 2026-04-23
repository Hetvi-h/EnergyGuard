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
