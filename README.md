# DisasterSense AI

Full-stack disaster-management decision-support prototype for disaster authorities, district administrations, emergency teams, police/fire departments, and rescue agencies.

It includes a PostgreSQL-backed dashboard, image/video reports, a media converter, events, alerts, emergency requests, hotspots, and a knowledge graph. A Kaggle dataset training/inference pipeline is available under `ml/`.

> **Safety:** Seed data is simulated. DisasterSense is decision support only; it does not autonomously dispatch responders or confirm disasters. Every report and model output needs qualified human review and independent official verification.

## What changed for the Kaggle dataset

The dataset owner documents six image classes: **Fire, Smoke (Only), Flood, Landslide, Earthquake, Normal**. The app preserves these categories as `fire`, `smoke`, `flood`, `landslide`, `earthquake`, and `non_disaster`.

This repository now contains:

- `ml/download_dataset.py` — downloads `sarthaktandulje/disaster-damage-5class` with KaggleHub and prints recognized class counts.
- `ml/dataset_index.py` — recognizes labeled folders, validates all six classes, and creates stratified splits.
- `ml/train.py` — trains EfficientNet-B0 and writes a real held-out `evaluation.json` and `best.pt` checkpoint after it is run on actual data.
- `ml/inference_api.py` — optional private FastAPI service that serves only a real trained checkpoint.
- `src/lib/vision.ts` and `/api/vision/status` — server-side connector and health status for Next.js.
- The report-upload API calls the trained image model if its service is configured. If no trained checkpoint/service is connected, it clearly falls back to report-text/filename keyword hints and does not claim image-pixel inference.

**This environment has not downloaded the Kaggle dataset or trained a checkpoint. No model performance results are claimed.** The Kaggle dataset supplies disaster type only; it has no severity, location, emergency, bounding-box, segmentation, or source-reliability labels. Its softmax values are uncalibrated scores, not calibrated probabilities.

See [`ml/README.md`](ml/README.md) for the complete training and model-service instructions.

## Quick start: web app

### Requirements

- Node.js and npm
- PostgreSQL

### Setup

```bash
npm install
cp .env.example .env
# Update DATABASE_URL and set a private JWT_SECRET
npx drizzle-kit push
npx tsx src/db/seed.ts
npm run dev
```

The seed script creates simulated data and demo accounts. It clears existing application data before re-seeding; do not run it against records you need to keep.

Demo login for all seeded accounts: password `demo123`.

| Role | Email |
|---|---|
| System administrator | `admin@disastersense.ai` |
| DMA authority | `dma.mumbai@gov.in` |
| NDRF | `ndrf.north@nic.in` |
| Police | `police.shimla@hp.gov.in` |
| Fire department | `fire.delhi@nic.in` |
| District administration | `collector.kochi@kerala.gov.in` |
| Emergency responder | `emergency.rescue@ndrf.in` |
| Analyst | `analyst@disastersense.ai` |

## Connect a trained Kaggle image model

1. Follow [`ml/README.md`](ml/README.md) to set up Python dependencies and your own Kaggle credentials.
2. Download the dataset:

   ```bash
   python ml/download_dataset.py --output-dir data/kaggle/disaster-damage-5class
   ```

3. Train and evaluate (optional `--pretrained` downloads ImageNet initialization weights):

   ```bash
   python ml/train.py \
     --data-dir data/kaggle/disaster-damage-5class \
     --output-dir models/disaster-damage-5class \
     --epochs 12 --batch-size 32 --pretrained
   ```

4. Start the trained inference service from the repository root:

   ```bash
   export DISASTERSENSE_MODEL_PATH="$PWD/models/disaster-damage-5class/best.pt"
   export DISASTERSENSE_VISION_API_KEY="use-a-long-random-private-secret"
   python -m uvicorn ml.inference_api:app --host 127.0.0.1 --port 8001
   ```

5. Configure the **server-side** Next.js runtime with the same URL and key, then restart Next.js:

   ```env
   DISASTERSENSE_VISION_URL=http://127.0.0.1:8001
   DISASTERSENSE_VISION_API_KEY=use-the-same-private-secret
   ```

   If Next.js and FastAPI are in different containers, use their private service DNS name in `DISASTERSENSE_VISION_URL`. Do not expose these settings as `NEXT_PUBLIC_*` variables. Do not expose the inference service to the public internet without proper authentication and network controls.

The **Submit Report** page checks `/api/vision/status`. It shows whether a checkpoint is loaded. When connected, an uploaded image—or a browser-extracted poster from an uploaded video—is classified. The report and model metadata are stored in PostgreSQL. The service does not generate a severity prediction from this dataset.

## Submit reports

1. Sign in and open **Submit Report**.
2. Upload a JPG, PNG, WEBP image or an MP4, WEBM, MOV video.
3. Add a description and location. Coordinates enable mapping and event matching.
4. If marking an emergency, provide valid coordinates so it can be added to the response queue.
5. Submit and review the returned classifier status and notes.

The server saves report media under `public/uploads/` in this prototype. This is local public storage—not private durable object storage. Production must use access-controlled object storage, upload content validation, retention limits, malware scanning, and appropriate privacy controls.

The **Media Converter** lets users locally extract stills from video and create a WebM slideshow from images. Conversion runs in the browser and does not automatically submit converted media as an incident report.

## Working operations modules for presentation

The following modules are persistent, database-backed workflows in this prototype. Seeded records are clearly fictional/demo data and must not be presented as real government or emergency observations.

Seed the operation-module demo records with:

```bash
npx tsx src/db/seed-operations-modules.ts
```

It creates fictional rescue teams, dispatches, missing-person cases, weather/gauge readings, and broadcast workflow records. It clears only these operation-module demo tables.

### Rescue Dispatch (`/rescue-dispatch`)

- Displays rescue team status: available, assigned, deployed, unavailable.
- Creates and updates dispatch assignments linked to events and destinations.
- Supports team assignment and status changes: unassigned, assigned, en route, on scene, completed, cancelled.
- Stores every dispatch change in `audit_logs`.
- **Presentation output:** team availability totals, priority dispatch board, assignment status, destination, capabilities, and dispatch history.
- **Production requirements:** verified AVL/GPS location feed, radio/check-in integration, trained dispatcher approval, vehicle clearance, field communications, and real team availability API.

### Missing Persons (`/missing-persons`)

- Creates and updates case records, priority, last-known location, liaison notes, and status updates.
- Stores case updates as a timestamped ledger.
- Seeded entries are fictional display cases only.
- **Presentation output:** open cases, priority cases, located-safe count, case cards, and liaison/update timeline.
- **Production requirements:** legal/privacy approval, consent or statutory basis, minimum data collection, restricted roles, encryption, field verification, retention/deletion policy, and family liaison procedures.

### Weather & Flood Monitor (`/weather-flood-monitor`)

- Displays persisted rainfall, river level, wind, temperature, and forecast observations.
- Includes a **working explainable rule-based flood risk score** built from rainfall, river level versus danger threshold, and forecast rainfall.
- The page shows risk score, risk level, confidence, and contributing factors.
- **Presentation output:** station cards, danger-level bar, risk score, risk category, and factor breakdown.
- **Production requirements:** authorised IMD/CWC/API/gauge data, timestamps, station metadata, verified danger levels, missing-data handling, quality flags, and official validation.

### Broadcast Center (`/broadcast-center`)

- Creates drafts, records approval, and simulates delivery to SMS/app/email/public-alert channels.
- Stores delivery ledger rows per channel, recipient estimate, and audit records.
- It does **not** send external communications in this prototype.
- **Presentation output:** draft → approved → simulated sent lifecycle, channel list, target area, recipient estimate, delivery records, and approval trace.
- **Production requirements:** approved provider credentials, consent/legal policies, message templates, approval workflow, rate limits, delivery receipts, opt-out handling, and incident audit retention.

### Nepal historical flood/landslide model integration

The project also includes a separate optional tabular model workflow for the Kaggle dataset `anittharu/nepal-landslide-and-flood-historical-data`.

- It is **not** an image dataset and is not combined with the disaster-image classifier.
- It supports historical **flood-vs-landslide/hazard-type classification** using available meteorological/numeric columns.
- Run `python ml/download_nepal_historical_dataset.py` to download and inspect real columns.
- Run `python ml/train_nepal_hazard_model.py --data-dir data/kaggle/nepal-landslide-flood-historical --target YOUR_TARGET_COLUMN` to train.
- The trainer exports an actual held-out `evaluation.json`; use only those generated metrics in your presentation.
- Run `ml/nepal_hazard_inference_api.py` and configure `DISASTERSENSE_HAZARD_MODEL_URL` / `DISASTERSENSE_HAZARD_API_KEY` to activate the model panel in Weather & Flood Monitor.

See `ml/README.md` for the full workflow and the important limitation: incident-only historical records cannot establish general no-hazard probability without verified control/non-event data.

### Training a real flood prediction model

The current Weather & Flood Monitor score is intentionally rule-based because no labelled historical flood dataset is configured. To train a real model, collect:

| Data needed | Examples |
|---|---|
| Weather features | hourly/24h rainfall, wind, temperature, forecast rainfall |
| Hydrology | river/gauge level, danger level, discharge, reservoir release |
| Ground truth labels | flood/no-flood, inundation extent, flood depth, road closure records |
| Spatial features | DEM elevation, slope, drainage, land use, distance to river, population density |
| Time and location | station ID, timestamp, ward/district/geocoordinates |

Recommended workflow:
1. Clean and time-align weather, gauge, flood, and closure observations.
2. Use time-based train/validation/test splits; never randomly mix the same flood episode across splits.
3. Begin with logistic regression or XGBoost baseline; compare with temporal models only if they improve held-out recall/calibration.
4. Evaluate flood alerts with precision, recall, F1, PR-AUC, false-alarm rate, detection latency, calibration, MAE/RMSE for depth if available.
5. Present only actual held-out evaluation metrics from the training run—never invented accuracy.
6. Deploy behind human review and retain the factor explanation, confidence, input quality, and model version for every output.

## Resource Management and Donations / Relief Tracking

### Resource Management (`/resources`)

The Resource Management module persists inventory and operational movements in PostgreSQL:

- Track **food, drinking water, medicine, medical kits, hygiene kits, blankets, fuel, boats, vehicles, and other resources**.
- Store stock on hand, reserved stock, reorder threshold, warehouse/location, city, and operational status.
- Deploy stock to an active event, a shelter, or a named field destination with a vehicle/convoy reference.
- Keep an append-only movement history with timestamp, destination, event/shelter linkage, and operator audit entry.
- Auto-create a warning/critical alert when inventory crosses its reorder/depleted threshold.
- Operators can add inventory, restock, deploy, reserve, and return resources. View-only users can see current stock and the movement ledger.

### Donations & Relief Tracking (`/donations`)

This module is a transparent **recording and allocation ledger**, not a payment processor:

- Record externally verified fund pledges/receipts in INR paise and supply donations with explicit quantities/units.
- Use a visible reference code per donation.
- Track donation status: `pledged → received → allocated → delivered`.
- Allocate funds or supplies to an event, shelter, or resource inventory.
- Optional inventory credit creates a linked `donation_receipt` resource movement, preserving the supply-to-stock trail.
- Display donor/organization, anonymous donation status, purpose, city, allocation progress, and allocation history.

### Permissions

- All signed-in roles can view resources and donation tracking.
- `admin`, `dispatcher`, `dma_authority`, `district_admin`, `emergency_responder`, and `ndrf` roles can create/update inventory, deploy resources, record donations, and allocate donations.
- Every manager mutation is recorded in `audit_logs`.

### Development seed

```bash
npx tsx src/db/seed-resources-donations.ts
```

This clears only resource/donation demo tables and recreates 14 inventory records, operational deployments, 8 donation records, and transparent allocations. The values are realistic demo data, not real humanitarian funds or physical stock.

## Application routes

| Route | Function |
|---|---|
| `/login` | Demo and role-based sign-in |
| `/` | Operations dashboard |
| `/submit-report` | Submit an image/video report |
| `/media-tools` | Browser video-to-images and images-to-video tools |
| `/events` and `/events/:id` | Events, risk fields, reports, emergency requests, and explanations |
| `/hotspots` | Hotspot and event map |
| `/shelters` | Shelter and relief-camp finder |
| `/safety-planner` | Flood safety and access planning estimates |
| `/evacuation-routes` | Safety-aware evacuation routes, closure checks, and safe shelter ranking |
| `/rescue-dispatch` | Rescue teams, dispatch assignments, and field status workflow |
| `/missing-persons` | Privacy-aware missing-person case and liaison update workflow |
| `/weather-flood-monitor` | Persisted weather/gauge data with explainable rule-based flood score |
| `/broadcast-center` | Draft, approval, and simulated broadcast delivery ledger |
| `/resources` | Resource inventory, deployments, stock status, and movement ledger |
| `/donations` | Donation receipts and transparent relief allocations |
| `/emergency` | Emergency response queue |
| `/posts` | Saved and seeded reports |
| `/alerts` | Verification alerts and acknowledgement |
| `/analytics` | Demo analytics records; not a verified evaluation report |
| `/knowledge-graph` | PostgreSQL-backed entity relationships |
| `/team`, `/settings` | Team list and prototype settings |

The dashboard's **DB LIVE** indicator checks PostgreSQL for changes every 10 seconds and refreshes saved app records. It does not mean the system subscribes to live social-media, weather, government, or sensor feeds.

## API endpoints

- `POST /api/auth/login` and `POST /api/auth/logout`
- `POST /api/upload-report` — authenticated multipart report upload
- `POST /api/evacuation-routes` — authenticated safer-route plan from an event/origin, impact zones, closures, and shelter availability
- `GET/POST /api/rescue-dispatch`, `PATCH /api/rescue-dispatch/:id` — team dispatch board and controlled assignment updates
- `GET/POST /api/missing-persons`, `PATCH /api/missing-persons/:id` — privacy-aware case records and update ledger
- `GET/POST /api/weather-flood` — persisted station observations and operator-entry workflow
- `GET /api/hazard-model/status`, `POST /api/hazard-model/predict` — optional private Nepal tabular hazard model connector
- `GET/POST /api/broadcasts`,  `PATCH /api/broadcasts/:id` — broadcast draft, approval, and simulated-delivery ledger
- `GET /api/resources`,   `POST /api/resources`, `PATCH /api/resources/:id` — inventory, deployment, and stock movement operations
- `GET /api/donations`, `POST /api/donations`, `PATCH /api/donations/:id` — donation recording and transparent allocation operations
- `GET /api/vision/status` — authenticated model service status
- `GET /api/monitoring/snapshot` — authenticated PostgreSQL revision for polling
- `POST /api/alerts/:id/acknowledge`
- `PATCH /api/emergency/:id`
- `GET /api/health`

## Data and model limitations

- Seeded reports/events are synthetic. They are not real posts, observations, or official alerts.
- The uploaded-image classifier is **not trained or connected until you download the dataset, run training, start FastAPI, and configure the Next.js server**.
- Without that setup, only text/filename keyword hints are available. Those hints do not inspect image pixels.
- The six-class image dataset does not predict severity, casualties, location, evacuation status, or emergency/resource needs.
- Softmax output is an uncalibrated model score. Calibration and independent evaluation are required.
- Random stratified splitting does not guarantee geographic/source independence or duplicate-image separation. Review the actual evaluation report and test on independently collected local data.
- `ml_experiments` entries in demo data are examples, not verified results from the Kaggle dataset training run.
- Current event clustering is a simple coordinate bounding-box/type check, not validated semantic clustering.
- Database polling is near-live for data saved in this app only; external feeds and streaming are not connected.

## Tests and validation

```bash
python -m unittest ml.tests.test_dataset_index
npx next typegen
npm exec tsc -- --noEmit --pretty false
npm run build
```

## Technology

- Next.js App Router, React, TypeScript, Tailwind CSS
- PostgreSQL + Drizzle ORM
- PyTorch + torchvision EfficientNet-B0 (optional trained image model)
- FastAPI + Uvicorn (optional private model-serving process)
- KaggleHub for dataset retrieval
- Leaflet / OpenStreetMap for map visualization

## Production considerations

Before real-world use, independently validate the model and calibration; add secure/durable media storage; enforce RBAC and rate limiting on every resource; use authenticated private service networking; implement data retention and PII controls; add operational audit logs and monitoring; and verify alerts with official responders. Technology supports human decisions; it does not replace disaster authorities.

## Evacuation routes

The **Evacuation Routes** module is now a working, explainable planning tool rather than a placeholder.

### What it does

- Lets an operator select an active event and use the event staging point, browser location, or a manual latitude/longitude origin.
- Ranks only open shelters with available beds, a `safe` shelter flag, and a non-avoid score from the Flood Safety Planner.
- Samples each candidate route against estimated `CORE`, `AFFECTED`, and `WATCH` impact polygons.
- Checks route samples against persisted `road_closures` records and bridge/raised-road warnings from the Flood Safety Planner.
- Creates a local waypoint detour around estimated blocking impact polygons when a direct route is unsafe.
- Shows route status: **Recommended**, **Caution**, or **Avoid**, with reasons, closure warnings, bridge warnings, estimated travel time, OpenStreetMap directions link, and WhatsApp share link.
- Stores road closures with source and verification status; seeded entries are explicitly `demo_estimate`.

### Optional OSRM routing

The local fallback works with no external service. To use road-following geometry, configure an approved/private OSRM instance server-side:

```env
OSRM_BASE_URL=https://your-approved-osrm-server.example
```

The app requests `route/v1/driving` with `overview=full` and `geometries=geojson`, then validates the returned geometry against local impact zones, road closures, and access warnings. If the OSRM geometry crosses a CORE/AFFECTED area or closed-road record, the app retains the local safety fallback instead.

> OSRM does not automatically know your local flood depths, bridge clearance, field closures, or emergency vehicle restrictions. Feed verified road-closure/PWD/police data into `road_closures`, and always field-confirm access before dispatch.

### Road-closure demo data

```bash
npx tsx src/db/seed-impact-shelters.ts
```

This creates four clearly labeled demo closure/restriction points for Mumbai and Kochi. Replace them with verified field, police, PWD, traffic, and emergency-control-room closure feeds in production.

## Flood safety, safer-area, and bridge planning

The **Safety Planner** page and each flood-related event detail page include a rule-based planning estimate for safer shelters, possible temporary-camp sites, and bridge/road access. It does **not** certify structures or issue an evacuation order.

### What the prototype calculates

- Estimated local flood water depth from event severity, DRIS, report velocity, and available rainfall input.
- Shelter safety from the impact-zone band, a configured relative elevation above the local floodplain, configured water tolerance, free beds, supplies, and facilities.
- Bridge/road status from estimated approach-water depth versus configured deck clearance and approach-water tolerance.
- Temporary-camp candidates from open-space assets outside impact zones with higher configured floodplain-relative elevation.

Seeded bridge/elevation figures are explicitly marked `demo_estimate`. They are not real bridge construction drawings, survey measurements, or authority-approved values.

### How authorities/engineers would make it reliable

Replace demo planning values with:

1. **Flood gauges / river telemetry** — measured water level and forecast hydrograph from water resources authorities.
2. **Terrain elevation** — a vetted DEM (SRTM is a coarse starting point; LiDAR/survey data is better for urban flood planning), tied to a known vertical datum.
3. **Bridge asset register** — surveyed deck level, soffit/clearance, approach-road levels, design flood level, structural inspection status, and route restrictions. OpenStreetMap can help discover bridge features but tags such as `maxheight` describe vehicle restrictions and are not enough to establish flood clearance.
4. **Road-closure and route graph data** — a vetted road network plus current closures; integrate OSRM/Google Directions only after applying these restrictions.
5. **Verified shelter data** — ground/floor elevation, floodproofing tolerance, capacity, accessibility, supplies, and field-status updates.
6. **Population exposure** — ward-level Census/WorldPop data intersected with a validated inundation polygon.

The planner surfaces verification status beside bridge/shelter values. Only assets marked `field_verified` or `official_asset` should be treated as candidates for operational decision support; even then, final clearance must come from the responsible engineering/authority team.

### Related APIs

- `GET /api/events/:id/flood-safety` — authenticated explainable safer-area and bridge-access plan.
- `POST /api/events/:id/impact-zone` — recomputes impact zones and reflags shelters inside core/affected bands.

The seed command `npx tsx src/db/seed-impact-shelters.ts` creates **demo** wards, shelters, and flood-safety assets for development only.
