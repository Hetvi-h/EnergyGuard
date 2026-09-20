-- EnergyGuard India — Supabase Row-Level Security (RLS) Policy Definitions
-- ─────────────────────────────────────────────────────────────────────────────

-- 1. Enable RLS on core forensic and plant tables
ALTER TABLE IF EXISTS plant_registry ENABLE ROW LEVEL SECURITY;
ALTER TABLE IF EXISTS investigation_results ENABLE ROW LEVEL SECURITY;
ALTER TABLE IF EXISTS fraud_cases ENABLE ROW LEVEL SECURITY;
ALTER TABLE IF EXISTS news_articles ENABLE ROW LEVEL SECURITY;
ALTER TABLE IF EXISTS audit_logs ENABLE ROW LEVEL SECURITY;

-- 2. Public Read Policies (Allow anonymous/authenticated web users to read active forensic data)
CREATE POLICY "Public Read Access on Plant Registry"
ON plant_registry FOR SELECT
USING (true);

CREATE POLICY "Public Read Access on Investigation Results"
ON investigation_results FOR SELECT
USING (true);

CREATE POLICY "Public Read Access on Fraud Cases"
ON fraud_cases FOR SELECT
USING (true);

CREATE POLICY "Public Read Access on News Articles"
ON news_articles FOR SELECT
USING (true);

-- 3. Restricted Service Role Insert/Update Policies (Only backend API can mutate records)
CREATE POLICY "Service Role Full Access on Investigation Results"
ON investigation_results FOR ALL
USING (auth.role() = 'service_role');

CREATE POLICY "Service Role Full Access on Fraud Cases"
ON fraud_cases FOR ALL
USING (auth.role() = 'service_role');

CREATE POLICY "Service Role Full Access on Audit Logs"
ON audit_logs FOR ALL
USING (auth.role() = 'service_role');
