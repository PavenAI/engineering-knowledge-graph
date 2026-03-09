#!/bin/bash
# Deploy the Engineering Knowledge Graph API to Google Cloud Run
#
# Prerequisites:
#   - gcloud CLI installed and authenticated
#   - A GCP project with Cloud Run and Artifact Registry enabled
#   - A Neo4j Aura instance or self-hosted Neo4j accessible from Cloud Run
#
# Usage:
#   chmod +x cloudrun-deploy.sh
#   ./cloudrun-deploy.sh

set -euo pipefail

# --- Configuration ---
PROJECT_ID="${GCP_PROJECT_ID:?Set GCP_PROJECT_ID environment variable}"
REGION="${GCP_REGION:-europe-west1}"
SERVICE_NAME="engineering-knowledge-graph"
IMAGE="gcr.io/${PROJECT_ID}/${SERVICE_NAME}"

# Neo4j connection (set these for your Cloud-accessible Neo4j instance)
NEO4J_URI="${NEO4J_URI:-bolt://your-neo4j-host:7687}"
NEO4J_USER="${NEO4J_USER:-neo4j}"
NEO4J_PASSWORD="${NEO4J_PASSWORD:-password}"

echo "=== Building and deploying ${SERVICE_NAME} ==="
echo "Project:  ${PROJECT_ID}"
echo "Region:   ${REGION}"
echo "Image:    ${IMAGE}"
echo ""

# Step 1: Build the container image using Cloud Build
echo ">>> Submitting build..."
gcloud builds submit \
    --project="${PROJECT_ID}" \
    --tag="${IMAGE}" \
    --timeout=600

# Step 2: Deploy to Cloud Run
echo ">>> Deploying to Cloud Run..."
gcloud run deploy "${SERVICE_NAME}" \
    --project="${PROJECT_ID}" \
    --image="${IMAGE}" \
    --platform=managed \
    --region="${REGION}" \
    --allow-unauthenticated \
    --memory=2Gi \
    --cpu=2 \
    --timeout=300 \
    --set-env-vars="USE_VERTEX_AI=true,GCP_PROJECT_ID=${PROJECT_ID},GCP_REGION=${REGION},NEO4J_URI=${NEO4J_URI},NEO4J_USER=${NEO4J_USER},NEO4J_PASSWORD=${NEO4J_PASSWORD}"

# Step 3: Get the service URL
SERVICE_URL=$(gcloud run services describe "${SERVICE_NAME}" \
    --project="${PROJECT_ID}" \
    --region="${REGION}" \
    --format="value(status.url)")

echo ""
echo "=== Deployment complete ==="
echo "Service URL: ${SERVICE_URL}"
echo ""
echo "Test the deployment:"
echo "  curl ${SERVICE_URL}/health"
echo "  curl '${SERVICE_URL}/ingest' -X POST"
echo "  curl '${SERVICE_URL}/query?q=What+is+plasma+confinement'"
