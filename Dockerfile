# ── Base image ────────────────────────────────
FROM python:3.12-slim

# ── System dependencies ───────────────────────
RUN apt-get update && apt-get install -y --no-install-recommends \
        curl \
    && rm -rf /var/lib/apt/lists/*

# ── Working directory ─────────────────────────
WORKDIR /app

# ── Python dependencies ───────────────────────
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# ── Application source ────────────────────────
COPY . .

# ── Default command: run the data pipeline ────
CMD ["python", "preprocess/fetch_fda_data.py"]
