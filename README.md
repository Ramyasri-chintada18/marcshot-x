# NeuroAssist-AI

Multi-hospital brain MRI classification, explainability (Grad-CAM), uncertainty flagging, AI-assisted clinical summary generation, and role-based user management platform.

> **Disclaimer:** Research prototype only. Demo hospitals are fictional (`is_demo=true`). All AI outputs require certified radiologist verification and are not definitive medical diagnoses.

## Project Structure

- `frontend/` - React + Vite + Tailwind CSS interface (auth, Doctor/Patient/Admin dashboards)
- `backend/` - FastAPI backend API, SQLAlchemy ORM, JWT/Argon2id auth, RBAC, hospital isolation
- `dataset/` - Raw, processed, and split brain MRI datasets
- `data_pipeline/` - Extraction, cleaning, preprocessing, and validation pipeline
- `ml_model/` - CNN & ResNet18 training, inference, flagging, and Grad-CAM
- `generative_ai/` - Clinical summary generation, factual checks, and LLM judge (Groq / Gemini)
- `evaluation/` - Model, flagging, and summary evaluation suite
- `configs/` - Shared JSON configuration files
- `reports/` - Dataset, model, summary, limitation, and authentication completion reports
- `outputs/` - Generated predictions, heatmaps, and summaries
- `documentation/` - Project overview, architecture, API, and setup guides

## Multi-Hospital Authentication Setup

1. **Configure environment variables** (never commit real secrets or `.env`):
   - Copy `backend/.env.example` to `backend/.env` and set `JWT_SECRET_KEY`, `ADMIN_EMAIL`, `ADMIN_PASSWORD`, and any LLM API keys (`GROQ_API_KEY`, `GROQ_MODEL`).
   - Optionally copy `.env.example` for shared configuration.

2. **Install Python dependencies:**
   ```powershell
   .\.venv\Scripts\python.exe -m pip install -r backend\requirements.txt "pwdlib[argon2]" PyJWT email-validator
   ```

3. **Initialize database tables, 5 fictional demo hospitals, and initial Super Admin:**
   ```powershell
   .\.venv\Scripts\python.exe -m backend.scripts.init_auth
   ```

4. **Install frontend dependencies:**
   ```powershell
   npm install --prefix frontend
   ```

5. **Run the platform:**
   ```powershell
   # Terminal 1 — FastAPI Backend (http://127.0.0.1:8000, Swagger at /docs)
   .\.venv\Scripts\uvicorn.exe backend.main:app --host 127.0.0.1 --port 8000 --reload

   # Terminal 2 — React + Vite Frontend (http://localhost:5173)
   npm run dev --prefix frontend
   ```

## Multi-Hospital Workflow

- **Public Signup (`/signup`):** Register as a **Doctor** (starts `pending` verification; unique `NA-DOC-XXXXXX` ID) or **Patient** (auto-generated `NA-PAT-XXXXXX` ID; optional preferred hospital). Super Admin signup is blocked publicly.
- **Unified Login (`/login`):** Select **Doctor**, **Patient**, or **Super Admin** and enter registered credentials. Doctors are verified against their authorized hospital affiliation(s).
- **Hospital Registration (`/hospital/register`):** Submit a new hospital request (`pending` until approved by Super Admin).
- **Super Admin Verification (`/admin/dashboard`):** Approve/reject pending hospitals and doctors, manage user status, view aggregate AI metrics, and inspect audit logs (private patient MRI images/reports remain restricted).
- **Doctor Workspace (`/doctor/dashboard`):** Verified doctors switch between authorized hospitals, run MRI analyses, inspect Grad-CAM heatmaps, review AI summaries, and approve patient reports.
- **Patient Portal (`/patient/dashboard`):** Patients view only their own doctor-approved reports across participating hospitals, download approved reports, and manage cross-hospital consent.

## Running Tests

```powershell
.\.venv\Scripts\python.exe -m pytest backend\tests -v
npm run build --prefix frontend
```

See [reports/authentication_completion_report.md](reports/authentication_completion_report.md) for full details on tables, endpoints, security checks, and test results.
