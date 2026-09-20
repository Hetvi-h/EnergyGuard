# EnergyGuard India — Data Engineering & Pipeline Architecture

## Executive Overview
EnergyGuard India processes heterogeneous data streams (SCADA power generation logs, satellite weather irradiance, RSS news media feeds, and central regulatory penal lists) to detect renewable energy tariff fraud, subsidy over-reporting, and phantom asset claims.

---

## 1. End-to-End Data Pipeline Architecture

```mermaid
graph TD
    A[CEA / DISCOM Daily Generation CSVs] -->|ETL Ingestion| B[Raw Data Lake / Storage]
    C[NASA POWER Satellite Irradiance API] -->|Coordinates & Date Query| D[Physics Engine (P_max Calculation)]
    E[Google News & Indian Media RSS Feeds] -->|Scheduled APScheduler 30m| F[NLP Sentiment & Entity Extractor]
    G[Enforcement Registries & CAG Reports] -->|Sanctions Ingestion| H[Regulatory Blacklist Engine]

    B --> I[Feature Preprocessing & Scaler]
    I --> J1[Statistical XGBoost & Isolation Forest Model]
    I --> J2[PyTorch LSTM Autoencoder Model]

    D --> K[Supabase Postgres Database]
    F --> K
    H --> K
    J1 --> K
    J2 --> K

    K --> L[REST API / Fast-Scoring Cache]
    L --> M[Next.js Frontend & Legal Investigation Dossier]
```

---

## 2. Multi-Layer Technical Forensic Engine

| Layer | Forensic Engine | Primary Inputs | Output Metric & Threshold |
| :--- | :--- | :--- | :--- |
| **Layer 1** | **Statistical Fraud Scoring** | Plant capacity, commissioning year, state, owner, peer group density | XGBoost Fraud Score (0-1), Isolation Forest Anomaly Score |
| **Layer 2** | **Satellite Physics Verification** | NASA POWER All-Sky Solar Irradiance ($kWh/m^2/day$), Temperature | $P_{max} = \text{Capacity} \times \text{Irradiance} \times \text{Efficiency} \times \text{TempAdj}$, Fraud Ratio |
| **Layer 3** | **Generation Anomaly Detection** | 30-day sliding window daily kWh CUF time series | PyTorch LSTM Reconstruction Loss $|y_{true} - y_{pred}|$, P95 Window Threshold |
| **Layer 4** | **News & Media Correlation** | Owner name, facility title, RSS media text | NLP Sentiment Score (-1 to +1), Regulatory Flag Tags |
| **Layer 5** | **Sanctions & Blacklist Check** | Plant ID, Owner name, Penal history | Match Confidence (%), Ground Truth Fraud Category |

---

## 3. Row-Count Reconciliation Audit (`fraud_cases`)

### Documented Finding
A discrepancy was identified between local static CSV seed files and live cloud Supabase database tables:
- **`data/fraud_labels.csv`**: Contains **39 rows** of manually verified seed fraud cases.
- **`fraud_cases` (Supabase Postgres)**: Contains **94 rows** (100% overlap with 39 seed rows + 55 additional cases).

### Root Cause Analysis
During Phase 2 automated expansion, background ingestion workers executed:
1. Automated extraction from **CAG Report 13 of 2025** (Comptroller & Auditor General of India).
2. Deep research runs via Perplexity AI (`Perplexity_Run2`, `Perplexity_Run3`, `Perplexity_Run4`, `Perplexity_DeepResearch`).

These additional 55 cases were written to the Supabase Postgres database. All 39 static seed cases remain intact.

---

## 4. Data Quality Criteria

- **Completeness**: All required fields (`plant_id`, `capacity_mw`, `fuel_type`, `state`) must be non-null.
- **Schema Conformity**: Fuel types strictly categorized into `Solar`, `Wind`, `Hydro`, or `Biomass`.
- **Latency Budget**: Fast vectorized scoring response time $<0.15\text{s}$ across 4,500+ plants.
