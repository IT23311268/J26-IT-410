# Hallucination Detection & Citation Verification

Claim-Level Hallucination Detection and Citation Verification System.

## Project Structure

```
├── api/          → FastAPI backend (models, routes, services)
├── data/         → Datasets (raw and processed)
├── docs/         → Documentation and logs
├── schema/       → Data schemas and sample outputs
├── scripts/      → Utility and maintenance scripts
├── tests/        → Test files
└── web/          → React frontend source
```

## Quick Start

### Backend
```bash
cd api
venv\Scripts\activate   # Windows
python main.py
```

### Frontend (Development)
```bash
cd web
npm install
npm start
```

The API serves on `http://localhost:8000` and the frontend dev server on `http://localhost:3000`.
