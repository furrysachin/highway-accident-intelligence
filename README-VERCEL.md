# Deploy the Next.js dashboard + FastAPI ML service

The original Streamlit app remains available as `app.py`. The new Next.js dashboard lives in `app/` and is deployed on Vercel. The FastAPI service is deployed separately on Render because Vercel is not a persistent Streamlit/Python web-server host.

## 1. Deploy the ML API on Render

1. Open https://dashboard.render.com/ and create a **New Blueprint**.
2. Select this repository and the `feat/vercel-nextjs-frontend` branch (or merge the branch into `main` first).
3. Render reads `render.yaml`, installs dependencies, downloads the Zenodo dataset, trains the classifiers and starts FastAPI.
4. Wait for the build to finish. Check `https://YOUR-RENDER-SERVICE.onrender.com/health`; `model_ready` should be `true`.

The free Render instance may sleep when idle, so the first request can take time.

## 2. Deploy the Next.js frontend on Vercel

1. Open https://vercel.com/new and import `furrysachin/highway-accident-intelligence`.
2. Select branch `feat/vercel-nextjs-frontend`.
3. Framework preset: **Next.js**; Root Directory: repository root.
4. Add environment variable `NEXT_PUBLIC_API_URL` with the Render service URL (without a trailing slash).
5. Deploy. The dashboard fetches health, evaluation metrics and prediction results from the API.

## 3. Verify

- Frontend: open the Vercel deployment URL.
- API health: `GET /health`.
- Model metadata: `GET /metadata`.
- Interactive inference: fill the form and submit; the response includes the predicted source class and class probabilities.

## Scientific limitation

The source is a retrospective accident-record dataset, not pre-crash traffic telemetry. This model is not a real-time crash predictor or operational safety system. The severity classes are source labels and should not be given semantic names without the official codebook.
