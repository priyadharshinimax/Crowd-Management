# Crowd Pulse Frontend

This React app lives in `frontend/` and connects to the FastAPI backend.

## 1. Run backend

From project root:

```powershell
c:/Users/klpra/OneDrive/crowd_management/.venv/Scripts/python.exe -m uvicorn api:app --host 127.0.0.1 --port 8000
```

## 2. Run frontend

```powershell
cd frontend
npm install
npm run dev
```

Open:

- Frontend: http://127.0.0.1:5173
- API Docs: http://127.0.0.1:8000/docs

## API endpoints used by UI

- GET `/health`
- GET `/records`
- GET `/records/latest`
- POST `/analyze-image`

## Optional environment override

Create `.env` in `frontend/`:

```env
VITE_API_BASE=http://127.0.0.1:8000
```
