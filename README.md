# Hallucination Detection & Citation Verification

**Claim-level evidence checking for the AI Research Agent Pipeline**

This branch focuses on checking whether statements in a research draft are supported by the original academic sources and whether their citations match the evidence. Its purpose is to flag unsupported or questionable claims before a manuscript is finalized.

## Overview

Academic research drafts can include claims that are not fully supported by their cited papers. This component provides a separate **verification step** rather than generating new research content.

The intended verification workflow is to:

1. Review claims from a research draft.
2. Compare each claim with evidence from the source documents.
3. Check whether the associated citation supports the claim.
4. Flag unsupported or conflicting claims for correction and rechecking.

> **Scope:** This is the hallucination-detection and citation-verification component of the wider research pipeline. The workflow above describes its purpose; individual checks and capabilities depend on the current implementation.

## Project Structure

```text
.
├── api/               # FastAPI backend: models, routes and services
├── data/              # Raw and processed datasets
├── docs/              # Documentation and logs
├── schema/            # Data schemas and sample outputs
├── scripts/           # Utility and maintenance scripts
├── tests/             # Test files
├── web/               # React frontend source
├── .gitignore         # Git ignore rules
├── README.md          # Project documentation
└── requirements.txt   # Root-level Python dependencies
```

## Getting Started

### Prerequisites

- Python and pip
- Node.js and npm
- Git

### 1. Clone the Repository

Clone the repository from GitHub and select the hallucination-detection and citation-verification feature branch.

### 2. Backend Setup

Open a terminal in the project folder:

```bash
cd api
python -m venv venv
```

Activate the virtual environment on Windows:

```bash
venv\Scripts\activate
```

On macOS/Linux:

```bash
source venv/bin/activate
```

Install dependencies and start:

```bash
pip install -r requirements.txt
python main.py
```

### 3. Frontend Setup

Open a separate terminal from the project root:

```bash
cd web
npm install
npm start
```

### Development URLs

- Backend API: http://localhost:8000
- Frontend: http://localhost:3000

Actual ports may vary with configuration.

## Development Notes

- Work on the feature branch instead of main.
- Use meaningful commit messages.
- Do not commit venv/, __pycache__/, .env files or secrets.
- Verify flagged claims against original academic sources.

## Project Context

This component is part of a larger AI Research Agent Pipeline that includes document ingestion, knowledge graph analysis, claim verification and IEEE manuscript generation.

**Main responsibility:** Detect unsupported research claims and verify citations using original source evidence.
