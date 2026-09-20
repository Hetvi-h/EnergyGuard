# Investigation Layer Page Pattern

> This document defines the standard pattern every forensic layer page MUST follow
> so that results persist correctly when users navigate between pages.

## Architecture

The state flow looks like this:

```
CurrentPlantContext (in root layout)
    ↓ currentPlantId
    ↓ refreshKey (increments on plant switch)
    ↓ setPlant() / switchPlant()

PlantSelector (component dropped into every page)
    ↓ calls setPlant / switchPlant from context
    ↓ shows "Currently Investigating" banner

Layer Page (pmax, xgboost, lstm, vlm, graph, nlp)
    ↓ on mount: fetches saved result from Supabase
    ↓ on run:   posts result to Supabase
    ↓ on back:  fetches again → shows saved result, not blank form

Dossier Page (/dossier)
    ↓ calls GET /api/investigation/{plant_id}/dossier
    ↓ shows all 6 layer results + plant metadata
```

## Pattern for Each Layer Page

### 1. Add PlantSelector at the top

```tsx
import { PlantSelector } from "@/components/PlantSelector";
import { useCurrentPlant } from "@/context/CurrentPlantContext";

const { currentPlantId, refreshKey } = useCurrentPlant();
```

### 2. On page mount: restore saved result

```tsx
useEffect(() => {
  if (!currentPlantId) return;

  getPlantInvestigations(currentPlantId).then((rows) => {
    const thisLayer = rows.find((r) => r.layer === "pmax"); // or "xgboost", etc.
    if (thisLayer) {
      // Populate the page UI from thisLayer.output_payload
      setResult(thisLayer.output_payload);
      setVerdict(thisLayer.verdict);
    } else {
      // Show the blank input form
      setResult(null);
    }
  });
}, [currentPlantId, refreshKey]);
```

### 3. After running a check: save result

```tsx
import { saveLayerResult } from "@/lib/investigationApi";

const handleRun = async () => {
  // ... run the actual ML/physics check via API ...
  const apiResult = await callYourLayerEndpoint(inputs);

  // Save to Supabase
  await saveLayerResult(currentPlantId, "pmax", {
    verdict: apiResult.verdict,
    fraud_score: null, // or a number
    input_payload: inputs,
    output_payload: apiResult,
    weather_source: apiResult.weather_source ?? null,
  });
};
```

### 4. Navigating away and back

- Step 2 repeats automatically (because `useEffect` depends on `currentPlantId` + `refreshKey`).
- The saved result is displayed instead of a blank form.
- **No local React state survives navigation** — all persistence lives in Supabase.

## API Quick Reference

| Action | Call |
|--------|------|
| Save/overwrite a layer result | `saveLayerResult(plantId, layer, payload)` |
| Get all layers for a plant | `getPlantInvestigations(plantId)` |
| Get dossier view | `getPlantDossier(plantId)` |
| Delete all (on plant switch) | `deleteAllInvestigations(plantId)` — called automatically by `switchPlant()` |
| Search plants | `searchPlants(query)` — used inside PlantSelector |

All helpers are in `frontend/lib/investigationApi.ts`.

## Layer Names (valid values for `layer` field)

| Value | Page |
|-------|------|
| `pmax` | P_max Physics Engine |
| `xgboost` | XGBoost Risk Scoring |
| `lstm` | LSTM Timeseries Anomaly |
| `vlm` | VLM Visual Analysis |
| `graph` | Graph Analytics |
| `nlp` | NLP / News Sentiment |

## Adding Auth Later

When a `user_id` column is added to `investigation_results`:
1. Add `userId` to `CurrentPlantContext`.
2. Pass it through `saveLayerResult` (already accepts arbitrary `input_payload`).
3. No restructuring of the context, API helpers, or page pattern needed.
