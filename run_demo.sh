#!/usr/bin/env bash
# ==============================================================================
# AlphaFlow — A-Z Indestructible Live-Demo Launcher (CS351 AI Semester Project)
# ==============================================================================
# Usage:
#   ./run_demo.sh                # Stop old project containers & run from pre-built image (builds on first run)
#   ./run_demo.sh --rebuild      # Rebuild Docker image after project updates, then launch Dashboard
#   ./run_demo.sh --full         # Run in full PSX mode (mounts data/processed if present)
#   ./run_demo.sh --port 8080    # Run API + Dashboard on a custom port (default: 8000)
#   ./run_demo.sh --local        # Run locally in .venv instead of Docker
#   ./run_demo.sh --skip-tests   # Skip Ruff/Pytest in --local mode (fast restart)
# ==============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

MODE="sample"
SKIP_TESTS=false
USE_DOCKER=true
REBUILD=false
PORT="8000"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --full) MODE="full"; shift ;;
    --sample) MODE="sample"; shift ;;
    --skip-tests) SKIP_TESTS=true; shift ;;
    --docker) USE_DOCKER=true; shift ;;
    --local) USE_DOCKER=false; shift ;;
    --rebuild|--build) REBUILD=true; shift ;;
    --port) PORT="${2:-8000}"; shift 2 ;;
    -h|--help)
      sed -n '2,12p' "$0"
      exit 0
      ;;
    *)
      echo "Unknown option: $1"
      exit 1
      ;;
  esac
done

CYAN='\033[0;36m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
NC='\033[0m'

step() { echo -e "\n${CYAN}===> $1${NC}"; }
ok()   { echo -e "${GREEN}[OK]${NC} $1"; }
warn() { echo -e "${YELLOW}[WARN]${NC} $1"; }
fail() { echo -e "${RED}[ERROR]${NC} $1"; exit 1; }

echo -e "${CYAN}"
echo "======================================================================"
echo "  AlphaFlow — PSX KSE-100 End-to-End ML & MLOps Live Demo Launcher"
echo "  Mode: $MODE | Port: $PORT | Docker: $USE_DOCKER"
echo "======================================================================"
echo -e "${NC}"

# ------------------------------------------------------------------------------
# Default: Docker Path (stops old project containers, rebuilds & launches)
# ------------------------------------------------------------------------------
if [[ "$USE_DOCKER" == true ]]; then
  command -v docker >/dev/null 2>&1 || fail "Docker is not installed."
  docker info >/dev/null 2>&1 || fail "Docker daemon is not running. Start Docker (e.g. 'sudo systemctl start docker' or Docker Desktop) and retry."

  step "Step 1/4: Checking and stopping any old AlphaFlow / port-${PORT} containers..."
  if docker compose version >/dev/null 2>&1 && [[ -f "docker-compose.yml" ]]; then
    docker compose down --remove-orphans >/dev/null 2>&1 || true
  fi

  OLD_ALPHAFLOW=$(docker ps -a --filter "name=alphaflow" -q || true)
  if [[ -n "$OLD_ALPHAFLOW" ]]; then
    warn "Removing existing AlphaFlow container(s)..."
    docker rm -f $OLD_ALPHAFLOW >/dev/null 2>&1 || true
  fi

  PORT_CONTAINERS=$(docker ps --filter "publish=${PORT}" -q || true)
  if [[ -n "$PORT_CONTAINERS" ]]; then
    warn "Stopping container(s) currently using port ${PORT}..."
    docker rm -f $PORT_CONTAINERS >/dev/null 2>&1 || true
  fi
  ok "Old project containers cleared."

  if [[ "$REBUILD" == true ]]; then
    step "Step 2/4: Rebuilding AlphaFlow Docker image (--rebuild)..."
    docker build -t alphaflow:demo .
    ok "Docker image 'alphaflow:demo' rebuilt cleanly."
  elif ! docker image inspect alphaflow:demo >/dev/null 2>&1; then
    step "Step 2/4: No pre-built 'alphaflow:demo' image found; building initial image..."
    docker build -t alphaflow:demo .
    ok "Initial Docker image 'alphaflow:demo' built cleanly."
  else
    step "Step 2/4: Using pre-built 'alphaflow:demo' image (pass --rebuild after code updates)..."
    ok "Skipped Docker build."
  fi

  step "Step 3/4: Starting fresh AlphaFlow container on port $PORT..."
  DOCKER_ARGS=(-d --name alphaflow-demo -p "${PORT}:8000" -e "ALPHAFLOW_DATA_MODE=${MODE}")
  if [[ "$MODE" == "full" ]] && [[ -d "$SCRIPT_DIR/data/processed" ]]; then
    DOCKER_ARGS+=(-v "$SCRIPT_DIR/data/processed:/app/data/processed:ro")
  elif [[ "$MODE" == "full" ]]; then
    warn "data/processed not found locally; container will fall back to sample mode."
  fi
  docker run "${DOCKER_ARGS[@]}" alphaflow:demo

  step "Step 4/4: Waiting for container /health check..."
  READY=false
  for _ in $(seq 1 60); do
    if command -v curl >/dev/null 2>&1; then
      if curl -fsS "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then
        READY=true
        break
      fi
    else
      if python3 -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:${PORT}/health', timeout=2)" >/dev/null 2>&1; then
        READY=true
        break
      fi
    fi
    sleep 1
  done

  if [[ "$READY" != true ]]; then
    echo "Container logs:"
    docker logs alphaflow-demo || true
    fail "AlphaFlow container failed health check on port ${PORT}."
  fi
  ok "Container is healthy!"

  echo ""
  echo -e "${GREEN}======================================================================${NC}"
  echo -e "${GREEN}  ALPHAFLOW DOCKER LIVE DEMO IS READY!${NC}"
  echo -e "  Dashboard UI:     ${CYAN}http://127.0.0.1:${PORT}/${NC}"
  echo -e "  Swagger API Docs: ${CYAN}http://127.0.0.1:${PORT}/docs${NC}"
  echo -e "  Health Check:     ${CYAN}http://127.0.0.1:${PORT}/health${NC}"
  echo -e "  Stop container:   ${YELLOW}docker rm -f alphaflow-demo${NC}"
  echo -e "  View logs:        ${YELLOW}docker logs -f alphaflow-demo${NC}"
  echo -e "${GREEN}======================================================================${NC}"
  echo ""

  if command -v xdg-open >/dev/null 2>&1; then
    xdg-open "http://127.0.0.1:${PORT}/" >/dev/null 2>&1 &
  elif command -v open >/dev/null 2>&1; then
    open "http://127.0.0.1:${PORT}/" >/dev/null 2>&1 &
  fi
  exit 0
fi

# ------------------------------------------------------------------------------
# Local .venv Path (--local)
# ------------------------------------------------------------------------------
step "Step 1/6: Checking Python virtual environment (.venv)..."
VENV_PY="$SCRIPT_DIR/.venv/bin/python"

if [[ ! -x "$VENV_PY" ]]; then
  if python3 -m venv .venv 2>/dev/null; then
    ok "Created .venv with python3 -m venv"
  else
    warn "ensurepip unavailable; creating .venv with --without-pip"
    rm -rf .venv
    python3 -m venv --without-pip .venv
  fi
fi

if ! "$VENV_PY" -c "import fastapi, uvicorn, evidently, prefect, sklearn" >/dev/null 2>&1; then
  step "Installing pinned dependencies from requirements.txt into .venv..."
  if [[ -x "$SCRIPT_DIR/.venv/bin/pip" ]]; then
    "$SCRIPT_DIR/.venv/bin/pip" install --upgrade pip
    "$SCRIPT_DIR/.venv/bin/pip" install -r requirements.txt
  elif command -v pip3 >/dev/null 2>&1; then
    pip3 --python "$VENV_PY" install -r requirements.txt
  else
    fail "Neither .venv/bin/pip nor system pip3 is available."
  fi
  ok "Dependencies installed."
else
  ok "All required Python packages are already installed in .venv."
fi

if [[ "$MODE" == "full" ]] && [[ ! -f "data/processed/kse100_stocks.parquet" ]]; then
  step "Step 2/6: Running full PSX data ingestion (data/processed/ not found)..."
  "$VENV_PY" -m src.ingestion.pipeline --workers 4
  ok "Full dataset ingested."
else
  step "Step 2/6: Dataset ready (mode=$MODE)."
  ok "Using $( [[ "$MODE" == "full" ]] && echo "data/processed/" || echo "frozen offline data/sample/" )."
fi

if [[ "$SKIP_TESTS" == false ]]; then
  step "Step 3/6: Running Ruff code quality checks..."
  "$SCRIPT_DIR/.venv/bin/ruff" check src tests flows
  ok "Ruff lint passed with 0 issues."

  step "Step 4/6: Running offline Pytest suite (Ingestion, Models, API, Prefect, Evidently ML Gates)..."
  PREFECT_HOME="${PREFECT_HOME:-/tmp/prefect}" ALPHAFLOW_DATA_MODE=sample "$SCRIPT_DIR/.venv/bin/pytest" -v
  ok "All automated tests & Evidently ML quality gates passed!"
else
  warn "Skipping Ruff and Pytest (--skip-tests enabled)."
fi

if [[ ! -f "models/classification/latest.json" ]] || [[ "$SKIP_TESTS" == false ]]; then
  step "Step 5/6: Running Prefect orchestrated ML pipeline (mode=$MODE)..."
  PREFECT_HOME="${PREFECT_HOME:-/tmp/prefect}" ALPHAFLOW_DATA_MODE="$MODE" "$VENV_PY" -m flows.alphaflow_pipeline --mode "$MODE"
  ok "All 7 ML task models + Walk-Forward Backtest trained, gated & promoted under models/."
else
  step "Step 5/6: Existing promoted models found under models/; skipping retrain."
  ok "Ready to serve existing models."
fi

step "Step 6/6: Starting AlphaFlow FastAPI Server & Live-Demo Dashboard on port $PORT..."
echo ""
echo -e "${GREEN}======================================================================${NC}"
echo -e "${GREEN}  ALPHAFLOW LIVE DEMO IS READY!${NC}"
echo -e "  Dashboard UI:     ${CYAN}http://127.0.0.1:${PORT}/${NC}"
echo -e "  Swagger API Docs: ${CYAN}http://127.0.0.1:${PORT}/docs${NC}"
echo -e "  Health Check:     ${CYAN}http://127.0.0.1:${PORT}/health${NC}"
echo -e "  Press ${YELLOW}Ctrl+C${NC} to stop the server."
echo -e "${GREEN}======================================================================${NC}"
echo ""

export ALPHAFLOW_DATA_MODE="$MODE"

(
  for _ in $(seq 1 30); do
    if "$VENV_PY" -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:${PORT}/health', timeout=1)" >/dev/null 2>&1; then
      if command -v xdg-open >/dev/null 2>&1; then
        xdg-open "http://127.0.0.1:${PORT}/" >/dev/null 2>&1 || true
      elif command -v open >/dev/null 2>&1; then
        open "http://127.0.0.1:${PORT}/" >/dev/null 2>&1 || true
      fi
      break
    fi
    sleep 1
  done
) &

exec "$SCRIPT_DIR/.venv/bin/uvicorn" src.api.main:app --host 127.0.0.1 --port "$PORT"
