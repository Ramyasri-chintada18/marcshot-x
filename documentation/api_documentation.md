# NeuroAssist AI — API Documentation

Base prefix: **`/api/v1`** (interactive OpenAPI docs at `http://127.0.0.1:8000/docs`).

## Health & Diagnostics
- `GET /api/v1/health` — live readiness of database, dataset, model checkpoint, model loaded, inference, Grad-CAM, Groq Summary Generator, Independent LLM Judge, and `mock_mode`.

## Authentication & Multi-Hospital
- `POST /api/v1/auth/signup` — public registration for `doctor` and `patient` only (`super_admin` rejected).
- `POST /api/v1/auth/login` — role-checked login (Argon2id + JWT access token + rotating HttpOnly refresh cookie + CSRF token).
- `POST /api/v1/auth/refresh`, `POST /api/v1/auth/logout`, `GET /api/v1/auth/me`
- `POST /api/v1/auth/forgot-password`, `POST /api/v1/auth/reset-password`, `POST /api/v1/auth/switch-hospital`
- `GET /api/v1/hospitals`, `GET /api/v1/hospitals/{id}`, `POST /api/v1/hospitals/register`, `GET /api/v1/hospitals/my-affiliations`

## Examination AI Orchestration (Verified Doctor Only, Hospital-Isolated)
- `GET /api/v1/examinations/{id}` — 4-section doctor review workspace payload.
- `POST /api/v1/examinations/{id}/analyze` — runs real model inference → Grad-CAM → Groq Summary Generator → Independent LLM Judge → factual checks → max 2 auto-revisions.
- `POST /api/v1/examinations/{id}/generate-summary` — invokes `openai/gpt-oss-120b` via Groq.
- `POST /api/v1/examinations/{id}/evaluate-summary` — invokes `openai/gpt-oss-20b` via Groq + deterministic Python factual/hallucination checks.
- `POST /api/v1/examinations/{id}/revise-summary` — bounded max-2 revision loop.
- `GET /api/v1/examinations/{id}/summary`, `GET /api/v1/examinations/{id}/evaluation`
- `POST /api/v1/examinations/{id}/review` — save draft, reject summary, or request revision.
- `POST /api/v1/examinations/{id}/approve` — radiologist approval (blocks mock/`RE_REVIEW_REQUIRED` records).
- `POST /api/v1/examinations/{id}/publish` — creates immutable `published_reports` record visible to patient.

## Patient Portal (Strict Ownership Scoped)
- `GET /api/v1/patients/me`, `PUT /api/v1/patients/me`
- `GET /api/v1/patients/reports`, `GET /api/v1/patients/reports/{id}/download` (`403` for unapproved or `RE_REVIEW_REQUIRED` mock reports)
- `GET /api/v1/patients/uploads`, `POST /api/v1/patients/uploads`, `POST /api/v1/patients/uploads/{id}/send-for-review`
- `GET /api/v1/patients/consents`, `POST /api/v1/patients/consents`, `DELETE /api/v1/patients/consents/{id}`

## Super Admin (No Unrestricted Private Clinical Image Access)
- `GET /api/v1/admin/users`, `GET /api/v1/admin/doctors`, `GET /api/v1/admin/patients`, `GET /api/v1/admin/hospitals`
- `PATCH /api/v1/admin/doctors/{id}/verify`, `PATCH /api/v1/admin/hospitals/{id}/approve`, `PATCH /api/v1/admin/users/{id}/status`
- `GET /api/v1/admin/statistics` — includes live 8-service status matrix & aggregate pipeline counts.
- `GET /api/v1/admin/audit-logs`
