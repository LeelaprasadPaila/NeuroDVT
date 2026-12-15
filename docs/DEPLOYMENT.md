# Deployment Guide — GitHub Pages (Frontend) & Render (Backend)

This guide covers deploying **NeuroDVT** so anyone can access the dashboard via a public URL and run live PyTorch inference against the FastAPI API.

---

## 1. Deploy the FastAPI Backend on Render

The repository includes both `render.yaml` (Blueprint) and `Dockerfile` configured for CPU PyTorch inference.

### Option A: Using Render Blueprint (`render.yaml`)
1. Push your updated repository to GitHub (`LeelaprasadPaila/NeuroDVT`).
2. Sign in to [Render](https://render.com) and click **New + -> Blueprint**.
3. Connect the `NeuroDVT` repository. Render detects `render.yaml` automatically.
4. Review the service settings (`neurodvt-api`, Python runtime, `rootDir: project`) and click **Apply**.
5. Once deployed, verify the health endpoint:
   ```
   https://<your-render-service>.onrender.com/health
   ```

### Option B: Manual Web Service / Docker
- **Root Directory:** `.` (if using `Dockerfile`) or `project` (if using native Python).
- **Build Command (Native Python):**
  ```bash
  pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt
  ```
- **Start Command:**
  ```bash
  uvicorn backend:app --host 0.0.0.0 --port $PORT
  ```
- **Environment Variables:**
  - `ALLOWED_ORIGINS`: `https://leelaprasadpaila.github.io,http://localhost:5173`
  - `MAX_UPLOAD_MB`: `5`
  - `RELOAD_TOKEN`: *(strong random secret)*

> **Note on Pre-Trained Weights:** Because GitHub repositories avoid large binary checkpoints by default, if `project/checkpoints/best_model.pth` is not mounted/included, `/health` explicitly reports `weights_loaded: false` (`untrained_architecture_demo` mode) while running real PyTorch forward passes. To serve trained CIFAR-10 weights on Render, upload `best_model.pth` to a persistent disk or object store and set `MODEL_WEIGHTS_PATH`.

---

## 2. Deploy the React Dashboard on GitHub Pages

The workflow in `.github/workflows/deploy.yml` builds `web-dashboard/` and publishes it to GitHub Pages.

1. In your GitHub repository, open **Settings -> Pages** and set **Source** to **GitHub Actions**.
2. Open **Settings -> Secrets and variables -> Actions -> Variables** and create a repository variable:
   - **Name:** `VITE_API_URL`
   - **Value:** `https://<your-render-service>.onrender.com` *(no trailing slash)*
3. Push to `main` (or trigger **Actions -> Deploy NeuroDVT Dashboard to GitHub Pages -> Run workflow**).
4. Your live dashboard will be available at:
   ```
   https://leelaprasadpaila.github.io/NeuroDVT/
   ```

---

## 3. Local Development Verification

### Backend
```bash
cd project
python -m venv .venv
# Windows: .venv\Scripts\activate | Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
pytest tests/
python backend.py
```

### Frontend
```bash
cd web-dashboard
cp .env.example .env
npm install
npm run dev
```
Open `http://localhost:5173`.
