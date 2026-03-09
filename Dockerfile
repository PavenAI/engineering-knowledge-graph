FROM python:3.11-slim

# System dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code, tests, and data
COPY src/ ./src/
COPY tests/ ./tests/
COPY data/ ./data/
COPY pytest.ini .

# Cloud Run expects port 8080
ENV PORT=3005
EXPOSE 3005

# Run FastAPI with uvicorn
CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "3005"]
