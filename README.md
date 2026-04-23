# EnergyGuard India 🛡️

> **Phase 1 MVP** — AI-powered renewable energy fraud detection platform  
> Real-time India energy fraud news feed with NLP tagging.

---

## Project Structure

```
energyguard-india/
├── backend/                 ← FastAPI (Python)
│   ├── main.py
│   ├── routers/news.py
│   ├── services/news_service.py
│   ├── models/schemas.py
│   ├── db/supabase_client.py
│   ├── requirements.txt
│   └── .env
├── frontend/                ← Next.js 14 (App Router)
│   ├── app/
│   │   ├── layout.tsx
│   │   ├── page.tsx         (redirects → /news)
│   │   └── news/page.tsx
│   ├── components/
│   │   ├── Sidebar.tsx
│   │   ├── Header.tsx
│   │   ├── NewsCard.tsx
│   │   ├── StatsBar.tsx
│   │   ├── FilterBar.tsx
│   │   └── SkeletonCard.tsx
│   ├── lib/
│   │   ├── api.ts
│   │   └── utils.ts
│   └── .env.local
└── supabase_schema.sql      ← Run this in Supabase SQL Editor
```

---

## Step 1 — Supabase Setup

1. Go to: https://supabase.com/dashboard/project/mbvwzlaupfpgafprcvzl/sql/new
2. Paste the contents of **`supabase_schema.sql`** and click **Run**
3. The `news_articles` table will be created with indexes and RLS policies

> ⚠️ **Important:** The backend uses the **anon key** for reads and writes via the  
> Python `supabase` client which uses service-level access. If you want to restrict  
> writes to service_role only, swap `SUPABASE_KEY` in `.env` for your  
> **service role key** (found in Supabase → Settings → API).

---

## Step 2 — Backend Setup

### 2a. Create and activate virtual environment

```powershell
cd backend
python -m venv venv
.\venv\Scripts\Activate.ps1
```

### 2b. Install Python dependencies

```powershell
pip install -r requirements.txt
```

### 2c. Install spaCy language model

```powershell
python -m spacy download en_core_web_sm
```

### 2d. Install Playwright Chromium (optional — for JS-rendered pages)

```powershell
playwright install chromium
```

### 2e. Configure `.env`

```
SUPABASE_URL=https://mbvwzlaupfpgafprcvzl.supabase.co
SUPABASE_KEY=<your_anon_or_service_role_key>
ALLOWED_ORIGINS=http://localhost:3000,https://your-vercel-domain.vercel.app
```

> The `SUPABASE_URL` and `SUPABASE_KEY` are already pre-filled from your project.

### 2f. Start the backend

```powershell
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

Backend will be live at: **http://localhost:8000**  
API docs (Swagger UI): **http://localhost:8000/docs**

On startup the backend will:
- Immediately fetch all 5 RSS feeds
- Tag articles with spaCy NLP
- Store them in Supabase
- Schedule an auto-refresh every 30 minutes

---

## Step 3 — Frontend Setup

### 3a. Install dependencies

```powershell
cd frontend
npm install
```

### 3b. Configure `.env.local`

```
NEXT_PUBLIC_API_URL=http://localhost:8000
NEXT_PUBLIC_SUPABASE_URL=https://mbvwzlaupfpgafprcvzl.supabase.co
NEXT_PUBLIC_SUPABASE_ANON_KEY=<your_anon_key>
```

> Already pre-filled.

### 3c. Start the frontend

```powershell
npm run dev
```

Frontend will be live at: **http://localhost:3000**

---

## API Endpoints

| Method | Endpoint           | Description                              |
|--------|--------------------|------------------------------------------|
| GET    | `/health`          | Health check                             |
| GET    | `/api/news`        | Get all articles (triggers live fetch if DB empty) |
| POST   | `/api/news/refresh`| Manually trigger RSS re-fetch            |
| GET    | `/api/news/stats`  | Counts by energy type, sentiment, state  |

---

## Tech Stack

| Layer     | Technology                        |
|-----------|-----------------------------------|
| Frontend  | Next.js 14 (App Router), Tailwind CSS v4, shadcn/ui |
| Backend   | FastAPI, Python 3.11+             |
| NLP       | spaCy `en_core_web_sm`            |
| Scheduler | APScheduler (AsyncIOScheduler)    |
| Database  | Supabase (PostgreSQL)             |
| Deployment| Vercel (frontend), Render (backend) |

---

## Deployment

### Frontend → Vercel

```powershell
cd frontend
npx vercel --prod
```

Set environment variables in Vercel dashboard:
- `NEXT_PUBLIC_API_URL` = your Render backend URL
- `NEXT_PUBLIC_SUPABASE_URL` = https://mbvwzlaupfpgafprcvzl.supabase.co
- `NEXT_PUBLIC_SUPABASE_ANON_KEY` = your anon key

### Backend → Render

1. Push the `backend/` folder to a GitHub repo
2. Create a new **Web Service** on Render
3. Build command: `pip install -r requirements.txt && python -m spacy download en_core_web_sm`
4. Start command: `uvicorn main:app --host 0.0.0.0 --port $PORT`
5. Add environment variables: `SUPABASE_URL`, `SUPABASE_KEY`, `ALLOWED_ORIGINS`

---

## Phase Roadmap

- [x] **Phase 1** — India Energy Fraud News Feed (current)
- [ ] **Phase 2** — Solar Forensics (NASA POWER + Sentinel-2)
- [ ] **Phase 3** — Corporate Graph (MCA21 cross-referencing)
- [ ] **Phase 4** — Fraud Heatmap (interactive India map)
- [ ] **Phase 5** — Case Database & XGBoost scoring
