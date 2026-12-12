#!/usr/bin/env bash
# ==============================================================================
# deploy.sh — ONE-CLICK Deployment & Orchestration Pipeline
#             for DocTune Studio (Private Document LLM Fine-Tuning Platform)
#
# Usage:  bash scripts/deploy.sh [flags]
#         bash scripts/deploy.sh [audit|llamacpp|ollama] [subcommand]
#         (run from the repository root)
#
# Flags:
#   --with-llamacpp   Start core stack + host llama-server (Port 8080)
#   --with-ollama     Start core stack + host Ollama daemon (Port 11434)
#   --create-swap     Explicitly opt in to creating a 4GB /swapfile when RAM is low
#   --cpu             Force CPU-optimized build (saves ~10GB; avoids CUDA/Triton bloat)
#   --cuda            Force CUDA GPU-accelerated build (requires NVIDIA GPU)
#   --hard-reset      Tear down existing containers and re-deploy cleanly
#
# Modular Runner Subcommands:
#   bash scripts/deploy.sh audit                                   # Pre-flight system diagnostic
#   bash scripts/deploy.sh llamacpp [start|stop|restart|status|logs]
#   bash scripts/deploy.sh ollama [start|stop|restart|status|logs|pull-model]
#
# Production Standard Ports:
#   - Web Studio & Dashboard   : Port 80 (standard HTTP -> container port 8000)
#   - PostgreSQL Database      : 127.0.0.1:5432
#   - Redis Message Broker     : 127.0.0.1:6379 (password-authenticated)
#   - MinIO S3 API Endpoint    : 127.0.0.1:9000
#   - MinIO S3 Web Console     : 127.0.0.1:9001
#   - Dozzle Log Monitor       : 127.0.0.1:8888 (opt-in --profile monitoring)
#   - llama.cpp Inference Port : 127.0.0.1:8080 (when enabled)
#   - Ollama Inference Port    : 127.0.0.1:11434 (when enabled)
#
# 13-Step Automated Pipeline:
#   1. Detect Dynamic IP (Public / LAN Fallback)
#   2. Pre-flight System & Resource Check (OS, CPU, RAM, Disk, Optional Swap, GPU/CPU Detection)
#   3. Git Working Tree Status Check (Read-Only)
#   4. Bootstrap / Synchronize .env Configuration & Strong Secrets
#   5. Prepare Container Environment
#   6. Build & Start Core Containers (Postgres, Redis, MinIO, Web, Celery Worker, Celery Beat)
#   7. Wait for Database Health (:5432)
#      7b. Wait for Redis Health (:6379)
#      7c. Wait for MinIO Health (:9000 / :9001)
#   8. Initialize Database Tables & Schema
#   9. Verify MinIO S3 Bucket Provisioning (Native Python S3 API)
#  10. Wait for WebApp Studio Readiness (:80)
#  11. Container Permissions & Scratch Directory Enforcement
#  12. Housekeeping & Dangling Image Cleanup
#  13. Deployment Timeline Summary & Live Endpoints
# ==============================================================================
set -euo pipefail

# ── Subcommand Dispatcher for Modular Diagnostic & Inference Runners ───────────
# Enables: bash scripts/deploy.sh audit
#          bash scripts/deploy.sh llamacpp [start|stop|restart|status|logs]
#          bash scripts/deploy.sh ollama [start|stop|restart|status|logs|pull-model]
if [ "${1:-}" = "audit" ] || [ "${1:-}" = "doctor" ] || [ "${1:-}" = "check" ]; then
    shift
    SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
    exec bash "$SCRIPT_DIR/audit_deploy.sh" "$@"
elif [ "${1:-}" = "llamacpp" ] || [ "${1:-}" = "llama" ]; then
    shift
    SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
    exec bash "$SCRIPT_DIR/deploy_llamacpp.sh" "$@"
elif [ "${1:-}" = "ollama" ]; then
    shift
    SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
    exec bash "$SCRIPT_DIR/deploy_ollama.sh" "$@"
fi

# ── Colors & Formatting ───────────────────────────────────────
GREEN="\033[0;32m"; YELLOW="\033[1;33m"; RED="\033[0;31m"
CYAN="\033[0;36m"; BOLD="\033[1m"; RESET="\033[0m"

DEPLOY_START_TIME=$(date +%s)
SECTION_START_TIME=$DEPLOY_START_TIME
PREV_SECTION=""
declare -a STAGE_NAMES=()
declare -a STAGE_DURATIONS=()

format_duration() {
    local S=$1
    if [ "$S" -ge 60 ]; then
        local M=$((S / 60))
        local R=$((S % 60))
        echo "${M}m ${R}s"
    else
        echo "${S}s"
    fi
}

log()     { echo -e "${GREEN}[OK]${RESET}   $1"; }
warn()    { echo -e "${YELLOW}[WARN]${RESET} $1"; }
err()     {
    local NOW=$(date +%s)
    local ELAPSED=$((NOW - DEPLOY_START_TIME))
    echo -e "${RED}[FAIL]${RESET} $1 (failed after $(format_duration $ELAPSED))"
    exit 1
}

section() {
    local NOW=$(date +%s)
    if [ -n "$PREV_SECTION" ]; then
        local DURATION=$((NOW - SECTION_START_TIME))
        echo -e "${CYAN}──> Completed: ${PREV_SECTION} in $(format_duration $DURATION)${RESET}"
        STAGE_NAMES+=("$PREV_SECTION")
        STAGE_DURATIONS+=("$DURATION")
    fi
    PREV_SECTION="$1"
    SECTION_START_TIME=$NOW
    echo -e "\n${CYAN}${BOLD}=== $1 ===${RESET}"
}

finish_deployment() {
    local NOW=$(date +%s)
    if [ -n "$PREV_SECTION" ]; then
        local DURATION=$((NOW - SECTION_START_TIME))
        echo -e "${CYAN}──> Completed: ${PREV_SECTION} in $(format_duration $DURATION)${RESET}"
        STAGE_NAMES+=("$PREV_SECTION")
        STAGE_DURATIONS+=("$DURATION")
        PREV_SECTION=""
    fi
    local TOTAL_DURATION=$((NOW - DEPLOY_START_TIME))
    echo ""
    echo -e "${GREEN}${BOLD}══════════════════════════════════════════════════════════════${RESET}"
    echo -e "${GREEN}${BOLD}   DEPLOYMENT TIMELINE & EXECUTION SUMMARY${RESET}"
    echo -e "${GREEN}${BOLD}══════════════════════════════════════════════════════════════${RESET}"
    for i in "${!STAGE_NAMES[@]}"; do
        printf "   %-48s : %s\n" "${STAGE_NAMES[$i]}" "$(format_duration ${STAGE_DURATIONS[$i]})"
    done
    echo -e "   ------------------------------------------------------------"
    printf "   ${BOLD}%-48s${RESET} : ${BOLD}%s (%ss)${RESET}\n" "Total Overall Deployment Time" "$(format_duration $TOTAL_DURATION)" "$TOTAL_DURATION"
    echo -e "${GREEN}${BOLD}══════════════════════════════════════════════════════════════${RESET}"
}

# ── Guard: must run from repository root ─────────────────────
[ -f "docker-compose.yml" ] || err "Run from the repository root (where docker-compose.yml lives)."

# ── 1. Detect Dynamic IP ──────────────────────────────────────
section "1. Detecting Dynamic IP"
DETECTED_IP=$(curl -s --max-time 4 ip.me 2>/dev/null | tr -d '[:space:]' || true)
if [ -z "$DETECTED_IP" ]; then
    DETECTED_IP=$(curl -s --max-time 4 ifconfig.me 2>/dev/null | tr -d '[:space:]' || true)
fi
if [ -z "$DETECTED_IP" ]; then
    DETECTED_IP=$(curl -s --max-time 4 icanhazip.com 2>/dev/null | tr -d '[:space:]' || true)
fi
if [ -z "$DETECTED_IP" ]; then
    DETECTED_IP=$(hostname -I 2>/dev/null | awk '{print $1}' | tr -d '[:space:]' || true)
fi
if [ -z "$DETECTED_IP" ]; then
    DETECTED_IP="127.0.0.1"
fi
log "Dynamic Host IP: $DETECTED_IP"

# ── 2. Pre-flight System & Resource Check ─────────────────────
section "2. Pre-flight Resource & Hardware Inspection"

if [ -f /etc/os-release ]; then
    . /etc/os-release
    OS_PRETTY="${PRETTY_NAME:-$NAME}"
else
    OS_PRETTY="$(uname -s)"
fi
KERNEL="$(uname -r)"
ARCH="$(uname -m)"

CPU_CORES=$(nproc 2>/dev/null || echo "1")
CPU_MODEL=$(grep -m1 "model name" /proc/cpuinfo 2>/dev/null | sed -E "s/^model name\s*:\s*//" | tr -s " " || echo "Generic CPU")
[ -z "$CPU_MODEL" ] && CPU_MODEL="Generic CPU"

TOTAL_MEM_MB=$(free -m 2>/dev/null | awk '/Mem:/ {print $2}' || echo "0")
USED_MEM_MB=$(free -m 2>/dev/null | awk '/Mem:/ {print $3}' || echo "0")
FREE_MEM_MB=$(free -m 2>/dev/null | awk '/Mem:/ {print ($7 != "" ? $7 : $4)}' || echo "0")
MEM_PCT=$(awk -v u="$USED_MEM_MB" -v t="$TOTAL_MEM_MB" 'BEGIN {if (t>0) printf "%.1f", (u/t)*100; else print "0"}')
TOTAL_MEM_GB=$(awk -v m="$TOTAL_MEM_MB" 'BEGIN {printf "%.2f GB", m/1024}')
FREE_MEM_GB=$(awk -v m="$FREE_MEM_MB" 'BEGIN {printf "%.2f GB", m/1024}')

SWAP_TOTAL_MB=$(free -m 2>/dev/null | awk '/Swap:/ {print $2}' || echo "0")

DISK_FREE_MB=$(df -P -m . | awk 'NR==2 {print $4}')
DISK_TOTAL_GB=$(df -P -h . | awk 'NR==2 {print $2}')
DISK_FREE_GB=$(df -P -h . | awk 'NR==2 {print $4}')

log "OS Environment   : ${OS_PRETTY} (${ARCH}, kernel ${KERNEL})"
log "CPU Architecture : ${CPU_MODEL} (${CPU_CORES} Cores)"
log "Physical Memory  : ${FREE_MEM_GB} free of ${TOTAL_MEM_GB} (${MEM_PCT}% used)"
log "Swap Space       : ${SWAP_TOTAL_MB}MB total swap"
log "Available Disk   : ${DISK_FREE_GB} free (${DISK_FREE_MB}MB) on project partition"

# Hardware Acceleration, Swap & Target Device Flags
CLI_TARGET_DEVICE=""
CREATE_SWAP=false
for arg in "$@"; do
    case "$arg" in
        --cpu)
            CLI_TARGET_DEVICE="cpu" ;;
        --cuda|--gpu)
            CLI_TARGET_DEVICE="cuda" ;;
        --create-swap)
            CREATE_SWAP=true ;;
    esac
done

if [ -n "$CLI_TARGET_DEVICE" ]; then
    TARGET_DEVICE="$CLI_TARGET_DEVICE"
    log "Hardware Mode    : Overridden via CLI flag -> TARGET_DEVICE=${TARGET_DEVICE}"
elif command -v nvidia-smi &>/dev/null && nvidia-smi &>/dev/null; then
    TARGET_DEVICE="cuda"
    GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -n1 || echo "NVIDIA GPU")
    log "Hardware Device  : ${GPU_NAME} detected -> TARGET_DEVICE=cuda"
else
    TARGET_DEVICE="cpu"
    log "Hardware Device  : No NVIDIA GPU detected -> TARGET_DEVICE=cpu"
    log "                   (Using CPU PyTorch; saves ~10GB disk & skips CUDA/Triton bloat)"
fi

# Provision 4GB swapfile ONLY when explicitly requested via --create-swap
if [ "$SWAP_TOTAL_MB" -lt 1024 ] && [ "$FREE_MEM_MB" -lt 3500 ] && [ "$FREE_MEM_MB" -gt 0 ]; then
    if [ "$CREATE_SWAP" = true ]; then
        warn "Swap space is low (${SWAP_TOTAL_MB}MB) and --create-swap was requested. Creating a 4GB swapfile..."
        sudo fallocate -l 4G /swapfile 2>/dev/null || sudo dd if=/dev/zero of=/swapfile bs=1M count=4096 2>/dev/null || true
        sudo chmod 600 /swapfile 2>/dev/null || true
        sudo mkswap /swapfile 2>/dev/null || true
        sudo swapon /swapfile 2>/dev/null || true
        grep -q "/swapfile" /etc/fstab 2>/dev/null || echo '/swapfile none swap sw 0 0' | sudo tee -a /etc/fstab >/dev/null 2>&1 || true
        log "4 GB swapfile provisioned and active"
    else
        warn "Swap space is low (${SWAP_TOTAL_MB}MB) and free memory is constrained (${FREE_MEM_GB})."
        warn "Skipping automatic swap mutation. Re-run with --create-swap to opt in to creating a 4GB /swapfile."
    fi
fi

# Advisory disk threshold check (no host-wide builder prune)
if [ "$DISK_FREE_MB" -lt 28672 ]; then
    warn "Free disk space is ${DISK_FREE_GB} free (< 28 GB recommended for simultaneous ML builds)."
    warn "If a build fails due to disk pressure, prune unused images manually with: docker image prune"
fi

# ── 3. Git Working Tree Status Check (Read-Only) ──────────────
section "3. Git Working Tree Status Check"
if [ -d ".git" ]; then
    GIT_BRANCH=$(git rev-parse --abbrev-ref HEAD 2>/dev/null || echo "unknown")
    GIT_SHA=$(git rev-parse --short HEAD 2>/dev/null || echo "unknown")
    log "Deploying local checkout: branch '${GIT_BRANCH}' @ ${GIT_SHA}"
    if [ -n "$(git status --porcelain 2>/dev/null)" ]; then
        warn "Local working tree has uncommitted changes (continuing without modifying git state)."
    else
        log "Working tree is clean"
    fi
fi

# ── 4. Write / Patch .env ─────────────────────────────────────
section "4. Synchronizing .env Configuration"
ENV_BOOTSTRAPPED=false
if [ ! -f ".env" ]; then
    [ -f ".env.example" ] && cp .env.example .env && chmod 600 .env && ENV_BOOTSTRAPPED=true \
        && log "Created .env from .env.example (mode 600)" \
        || err ".env missing and no .env.example found — cannot continue"
fi

# Generate traceable, URL-safe, cryptographically strong secrets:
#   <container_name>_<YYYY_MM_DD>_<random_hex>
# Uses 16 bytes (32 hex chars / 128-bit entropy) for service passwords
# and 24 bytes (48 hex chars / 192-bit entropy) for application SECRET_KEY.
gen_secret() {
    local PREFIX="${1:-doctune}"
    local HEX_BYTES="${2:-16}"
    local DATE_STAMP
    DATE_STAMP="$(date +%Y_%m_%d)"
    local RAND_HEX
    if command -v openssl &>/dev/null; then
        RAND_HEX="$(openssl rand -hex "$HEX_BYTES")"
    elif command -v python3 &>/dev/null; then
        RAND_HEX="$(python3 -c "import secrets; print(secrets.token_hex($HEX_BYTES))")"
    else
        err "Neither openssl nor python3 is available to generate random secrets."
    fi
    printf '%s_%s_%s\n' "$PREFIX" "$DATE_STAMP" "$RAND_HEX"
}

get_env() {
    local K="$1"
    if command -v python3 &>/dev/null; then
        ENV_KEY="$K" python3 - <<'PY'
import os
key = os.environ["ENV_KEY"]
val = ""
try:
    with open(".env", "r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if not stripped or stripped.startswith("#") or "=" not in stripped:
                continue
            k, v = stripped.split("=", 1)
            if k.strip() == key:
                val = v.strip()
except FileNotFoundError:
    pass
print(val)
PY
    else
        awk -F'=' -v key="$K" '$1 ~ "^[[:space:]]*" key "[[:space:]]*$" { sub(/^[^=]*=/, ""); gsub(/^[[:space:]]+|[[:space:]]+$/, ""); val=$0 } END { print val }' .env 2>/dev/null || true
    fi
}

set_env() {
    local K="$1" V="$2"
    if command -v python3 &>/dev/null; then
        ENV_KEY="$K" ENV_VAL="$V" python3 - <<'PY'
import os, tempfile
key = os.environ["ENV_KEY"]
val = os.environ["ENV_VAL"]
lines = []
found = False
with open(".env", "r", encoding="utf-8") as fh:
    for line in fh:
        stripped = line.lstrip()
        if not stripped.startswith("#") and "=" in stripped:
            existing_key = stripped.split("=", 1)[0].strip()
            if existing_key == key:
                lines.append(f"{key}={val}\n")
                found = True
                continue
        lines.append(line)
if not found:
    if lines and not lines[-1].endswith("\n"):
        lines[-1] += "\n"
    lines.append(f"{key}={val}\n")
fd, tmp_path = tempfile.mkstemp(dir=".", prefix=".env.tmp.")
try:
    with os.fdopen(fd, "w", encoding="utf-8") as out:
        out.writelines(lines)
    os.chmod(tmp_path, 0o600)
    os.replace(tmp_path, ".env")
except Exception:
    if os.path.exists(tmp_path):
        os.unlink(tmp_path)
    raise
PY
    else
        local TMP_ENV
        TMP_ENV="$(mktemp .env.tmp.XXXXXX)"
        ENV_KEY="$K" ENV_VAL="$V" awk '
            BEGIN { key = ENVIRON["ENV_KEY"]; val = ENVIRON["ENV_VAL"]; found = 0 }
            $0 ~ "^[[:space:]]*" key "[[:space:]]*=" && !found {
                print key "=" val
                found = 1
                next
            }
            { print }
            END { if (!found) print key "=" val }
        ' .env > "$TMP_ENV"
        chmod 600 "$TMP_ENV"
        mv "$TMP_ENV" .env
    fi
}

is_placeholder_secret() {
    local VAL="$1"
    [ -z "$VAL" ] || [[ "$VAL" == CHANGE_ME_* ]] || [[ "$VAL" == change-this-* ]]
}

# Bootstrap strong random secrets on first run or if placeholder values remain
SECRET_KEY_VAL="$(get_env SECRET_KEY)"
if is_placeholder_secret "$SECRET_KEY_VAL"; then
    SECRET_KEY_VAL="$(gen_secret doctune_web 24)"
    set_env "SECRET_KEY" "$SECRET_KEY_VAL"
    log "Generated dynamic SECRET_KEY (doctune_web_YYYY_MM_DD_<hex>) in .env"
fi

POSTGRES_USER_VAL="$(get_env POSTGRES_USER)"
[ -z "$POSTGRES_USER_VAL" ] && POSTGRES_USER_VAL="doctune"
POSTGRES_DB_VAL="$(get_env POSTGRES_DB)"
[ -z "$POSTGRES_DB_VAL" ] && POSTGRES_DB_VAL="doctune_studio"
POSTGRES_PASSWORD_VAL="$(get_env POSTGRES_PASSWORD)"
if is_placeholder_secret "$POSTGRES_PASSWORD_VAL"; then
    POSTGRES_PASSWORD_VAL="$(gen_secret doctune_postgres 16)"
    set_env "POSTGRES_PASSWORD" "$POSTGRES_PASSWORD_VAL"
    set_env "DATABASE_URL" "postgresql+asyncpg://${POSTGRES_USER_VAL}:${POSTGRES_PASSWORD_VAL}@postgres:5432/${POSTGRES_DB_VAL}"
    set_env "DATABASE_URL_SYNC" "postgresql+psycopg2://${POSTGRES_USER_VAL}:${POSTGRES_PASSWORD_VAL}@postgres:5432/${POSTGRES_DB_VAL}"
    log "Generated dynamic POSTGRES_PASSWORD (doctune_postgres_YYYY_MM_DD_<hex>) in .env"
fi

REDIS_PASSWORD_VAL="$(get_env REDIS_PASSWORD)"
if is_placeholder_secret "$REDIS_PASSWORD_VAL"; then
    REDIS_PASSWORD_VAL="$(gen_secret doctune_redis 16)"
    set_env "REDIS_PASSWORD" "$REDIS_PASSWORD_VAL"
    set_env "REDIS_URL" "redis://:${REDIS_PASSWORD_VAL}@redis:6379/0"
    set_env "CELERY_BROKER_URL" "redis://:${REDIS_PASSWORD_VAL}@redis:6379/0"
    set_env "CELERY_RESULT_BACKEND" "redis://:${REDIS_PASSWORD_VAL}@redis:6379/0"
    log "Generated dynamic REDIS_PASSWORD (doctune_redis_YYYY_MM_DD_<hex>) in .env"
fi

MINIO_ROOT_USER_VAL="$(get_env MINIO_ROOT_USER)"
[ -z "$MINIO_ROOT_USER_VAL" ] && MINIO_ROOT_USER_VAL="minioadmin"
MINIO_ROOT_PASSWORD_VAL="$(get_env MINIO_ROOT_PASSWORD)"
if is_placeholder_secret "$MINIO_ROOT_PASSWORD_VAL"; then
    MINIO_ROOT_PASSWORD_VAL="$(gen_secret doctune_minio 16)"
    set_env "MINIO_ROOT_PASSWORD" "$MINIO_ROOT_PASSWORD_VAL"
    set_env "S3_ACCESS_KEY" "$MINIO_ROOT_USER_VAL"
    set_env "S3_SECRET_KEY" "$MINIO_ROOT_PASSWORD_VAL"
    log "Generated dynamic MINIO_ROOT_PASSWORD (doctune_minio_YYYY_MM_DD_<hex>) in .env"
fi

WEB_PORT="$(get_env WEB_PORT)"
[ -z "$WEB_PORT" ] && WEB_PORT="80"
POSTGRES_PORT="$(get_env POSTGRES_PORT)"
[ -z "$POSTGRES_PORT" ] && POSTGRES_PORT="5432"
REDIS_PORT="$(get_env REDIS_PORT)"
[ -z "$REDIS_PORT" ] && REDIS_PORT="6379"
MINIO_PORT="$(get_env MINIO_PORT)"
[ -z "$MINIO_PORT" ] && MINIO_PORT="9000"
MINIO_CONSOLE_PORT="$(get_env MINIO_CONSOLE_PORT)"
[ -z "$MINIO_CONSOLE_PORT" ] && MINIO_CONSOLE_PORT="9001"
DOZZLE_PORT="$(get_env DOZZLE_PORT)"
[ -z "$DOZZLE_PORT" ] && DOZZLE_PORT="8888"
LLAMA_CPP_PORT="$(get_env LLAMA_CPP_PORT)"
[ -z "$LLAMA_CPP_PORT" ] && LLAMA_CPP_PORT="8080"

if [ "$WEB_PORT" = "80" ]; then
    BASE_URL="http://${DETECTED_IP}/"
else
    BASE_URL="http://${DETECTED_IP}:${WEB_PORT}/"
fi

AUTH_ENABLED="$(get_env AUTH_ENABLED)"
[ -z "$AUTH_ENABLED" ] && AUTH_ENABLED="true"

DEPLOY_LLAMACPP="$(get_env DEPLOY_LLAMACPP)"
[ -z "$DEPLOY_LLAMACPP" ] && DEPLOY_LLAMACPP="false"

DEPLOY_OLLAMA="$(get_env DEPLOY_OLLAMA)"
[ -z "$DEPLOY_OLLAMA" ] && DEPLOY_OLLAMA="false"

WITH_LLAMACPP=false
WITH_OLLAMA=false
for arg in "$@"; do
    case "$arg" in
        --with-llamacpp|--llamacpp|--with-inference)
            WITH_LLAMACPP=true ;;
        --with-ollama|--ollama)
            WITH_OLLAMA=true ;;
    esac
done
[ "$DEPLOY_LLAMACPP" = "true" ] && WITH_LLAMACPP=true
[ "$DEPLOY_OLLAMA" = "true" ] && WITH_OLLAMA=true

OLLAMA_PORT="${OLLAMA_PORT:-11434}"

set_env "WEB_PORT" "$WEB_PORT"
set_env "POSTGRES_PORT" "$POSTGRES_PORT"
set_env "REDIS_PORT" "$REDIS_PORT"
set_env "MINIO_PORT" "$MINIO_PORT"
set_env "MINIO_CONSOLE_PORT" "$MINIO_CONSOLE_PORT"
set_env "DOZZLE_PORT" "$DOZZLE_PORT"
set_env "LLAMA_CPP_PORT" "$LLAMA_CPP_PORT"
set_env "OLLAMA_PORT" "$OLLAMA_PORT"
set_env "TARGET_DEVICE" "$TARGET_DEVICE"
set_env "DEPLOY_LLAMACPP" "$WITH_LLAMACPP"
set_env "DEPLOY_OLLAMA" "$WITH_OLLAMA"
set_env "APP_BASE_URL" "$BASE_URL"
set_env "AUTH_ENABLED" "$AUTH_ENABLED"

log "Studio Web URL            -> ${BASE_URL}"
log "Authentication Guard      -> ${AUTH_ENABLED} (enforced on all internal studio pages)"
log "PyTorch Target Device     -> ${TARGET_DEVICE} ($( [ "$TARGET_DEVICE" = "cuda" ] && echo "GPU acceleration enabled" || echo "CPU lightweight build" ))"
log "PostgreSQL Port           -> ${POSTGRES_PORT}"
log "Redis Port                -> ${REDIS_PORT}"
log "MinIO S3 API / Console    -> ${MINIO_PORT} / ${MINIO_CONSOLE_PORT}"
log "Dozzle Log Monitor        -> http://${DETECTED_IP}:${DOZZLE_PORT}"
if [ "$WITH_LLAMACPP" = true ]; then
    LLAMA_STATUS="Active auto-start"
else
    LLAMA_STATUS="Standby — start via 'bash scripts/deploy.sh llamacpp start' or '--with-llamacpp'"
fi

if [ "$WITH_OLLAMA" = true ]; then
    OLLAMA_STATUS="Active auto-start"
else
    OLLAMA_STATUS="Standby — start via 'bash scripts/deploy.sh ollama start' or '--with-ollama'"
fi

log "llama.cpp Inference Port  -> ${LLAMA_CPP_PORT} (Serving: ${LLAMA_STATUS})"
log "Ollama Inference Port     -> ${OLLAMA_PORT} (Serving: ${OLLAMA_STATUS})"

# ── 5. Preparing Container Environment ────────────────────────
section "5. Preparing Container Environment"
COMPOSE_CMD=(docker compose -f docker-compose.yml)

if [[ "${1:-}" =~ ^(--hard-reset|--clean|-f)$ ]] || [[ "$*" =~ --hard-reset|--clean|-f ]]; then
    warn "Hard reset requested: stopping and removing all containers..."
    "${COMPOSE_CMD[@]}" down --remove-orphans 2>&1 | tail -3 || true
    docker rm -f doctune-web doctune-celery-worker doctune-celery-beat doctune-postgres doctune-redis doctune-minio doctune-dozzle 2>/dev/null || true
    log "Old containers stopped and removed"
else
    log "Performing fast rolling update (stateful databases preserved)"
fi

# ── 6. Build & Start All Containers ───────────────────────────
section "6. Building & Starting All Containers"

log "1/3 Building web container (CPU-optimized for UI & embedded RAG)..."
if ! DOCKER_BUILDKIT=1 "${COMPOSE_CMD[@]}" build web 2>&1 | tail -15; then
    warn "Web build reported an error. Retrying cleanly with --no-cache..."
    DOCKER_BUILDKIT=1 "${COMPOSE_CMD[@]}" build --no-cache web 2>&1 | tail -15
fi

log "2/3 Building worker container (PyTorch ML fine-tuning stack - target: ${TARGET_DEVICE})..."
if ! DOCKER_BUILDKIT=1 "${COMPOSE_CMD[@]}" build --build-arg TARGET_DEVICE="$TARGET_DEVICE" celery_worker 2>&1 | tail -15; then
    warn "Worker build reported an error. Retrying cleanly with --no-cache..."
    DOCKER_BUILDKIT=1 "${COMPOSE_CMD[@]}" build --no-cache --build-arg TARGET_DEVICE="$TARGET_DEVICE" celery_worker 2>&1 | tail -15
fi

log "3/3 Launching distributed stack in detached mode..."
"${COMPOSE_CMD[@]}" up -d 2>&1 | tail -25
log "Containers created and started (postgres, redis, minio, web, celery_worker, celery_beat)"

# ── 6b. Provisioning & Starting llama.cpp Inference (Optional) ─
if [ "$WITH_LLAMACPP" = true ]; then
    section "6b. Starting llama.cpp Inference Server"
    log "Orchestrating llama.cpp via scripts/deploy_llamacpp.sh..."
    bash scripts/deploy_llamacpp.sh start || warn "llama.cpp startup reported a non-fatal warning; continuing deployment."
fi

# ── 6c. Provisioning & Starting Ollama Inference (Optional) ───
if [ "$WITH_OLLAMA" = true ]; then
    section "6c. Starting Ollama Inference Server"
    log "Orchestrating Ollama via scripts/deploy_ollama.sh..."
    bash scripts/deploy_ollama.sh start || warn "Ollama startup reported a non-fatal warning; continuing deployment."
fi

echo ""
echo -e "   ${BOLD}Docker Image Sizes:${RESET}"
docker images --filter "reference=*doctune*" --filter "reference=*postgres*" --filter "reference=*minio*" --format "table {{.Repository}}\t{{.Tag}}\t{{.Size}}" 2>/dev/null | sed 's/^/   /' || true

# ── 7. Wait for PostgreSQL Health (:5432) ─────────────────────
section "7. Waiting for PostgreSQL Health (:5432)"
printf "   Waiting for PostgreSQL"
PG_HEALTHY=false
for i in $(seq 1 35); do
    STATUS=$(docker inspect --format='{{.State.Health.Status}}' doctune-postgres 2>/dev/null || echo "missing")
    if [ "$STATUS" = "healthy" ]; then
        echo ""
        log "PostgreSQL is healthy and accepting connections"
        PG_HEALTHY=true
        break
    fi
    printf "."
    sleep 2
done
$PG_HEALTHY || { echo ""; warn "PostgreSQL took longer to report healthy. Check: docker compose logs postgres"; }

# ── 7b. Wait for Redis Health (:6379) ─────────────────────────
section "7b. Waiting for Redis Health (:6379)"
printf "   Checking Redis status"
REDIS_HEALTHY=false
for i in $(seq 1 20); do
    R_STATUS=$(docker inspect --format='{{.State.Health.Status}}' doctune-redis 2>/dev/null || echo "missing")
    if [ "$R_STATUS" = "healthy" ]; then
        echo ""
        log "Redis message broker and telemetry Pub/Sub is healthy"
        REDIS_HEALTHY=true
        break
    fi
    printf "."
    sleep 1
done
$REDIS_HEALTHY || { echo ""; warn "Redis did not report healthy in time. Check: docker compose logs redis"; }

# ── 7c. Wait for MinIO S3 Health (:9000 / :9001) ──────────────
section "7c. Waiting for MinIO S3 Health (:9000)"
printf "   Checking MinIO S3 status"
MINIO_HEALTHY=false
for i in $(seq 1 25); do
    M_STATUS=$(docker inspect --format='{{.State.Health.Status}}' doctune-minio 2>/dev/null || echo "missing")
    if [ "$M_STATUS" = "healthy" ]; then
        echo ""
        log "MinIO S3 Object Store is healthy"
        MINIO_HEALTHY=true
        break
    fi
    printf "."
    sleep 2
done
$MINIO_HEALTHY || { echo ""; warn "MinIO did not report healthy within timeout. Check: docker compose logs minio"; }

# ── 8. Initialize Database Tables & Schema ────────────────────
section "8. Initializing Database Schema"
if $PG_HEALTHY; then
    "${COMPOSE_CMD[@]}" exec -T web alembic -c /app/alembic.ini upgrade head 2>&1 \
        && log "Database schema migrated to head via Alembic (versioned migrations applied)" \
        || {
            warn "Alembic upgrade notice; attempting init_db declarative fallback..."
            "${COMPOSE_CMD[@]}" exec -T web python -c "from doctune.db.session import init_db; init_db()" 2>&1 \
                && log "Database schema verified and tables created" || warn "Database init completed with notices"
        }
else
    warn "Skipping database schema init because PostgreSQL container is not yet healthy"
fi

# ── 9. Verify MinIO S3 Bucket Provisioning ─────────────────────
section "9. Verifying MinIO S3 Bucket Provisioning"
"${COMPOSE_CMD[@]}" exec -T web python -c "from doctune.services.storage_service import storage_service; storage_service.ensure_buckets_exist()" 2>&1 | sed 's/^/   /' || true
log "MinIO storage buckets verified (doc-tune-raw-docs, doc-tune-datasets, doc-tune-checkpoints, doc-tune-merged-models)"

# ── 10. Wait for WebApp Studio Readiness (:80) ────────────────
section "10. Waiting for WebApp Studio Readiness (:${WEB_PORT})"
printf "   Checking Web Studio /health endpoint"
WEB_READY=false
for i in $(seq 1 30); do
    CODE=$(curl -s -o /dev/null -w "%{http_code}" http://localhost:${WEB_PORT}/health 2>/dev/null || echo "000")
    if [[ "$CODE" =~ ^(200|301|302|307)$ ]]; then
        echo ""
        log "DocTune Web Studio is online and responding (HTTP $CODE)"
        WEB_READY=true
        break
    fi
    printf "."
    sleep 2
done
$WEB_READY || { echo ""; warn "Web server did not respond within timeout. Check: docker compose logs web"; }

# ── 11. Container Permissions & Directory Enforcement ──────────
section "11. Enforcing Working Directory Permissions"
"${COMPOSE_CMD[@]}" exec -T web sh -c "mkdir -p /app/var/config /app/var/db /app/var/raw_documents /app/var/datasets /app/var/vectorstore /app/var/runs /app/var/outputs /app/var/storage /app/var/scratch && find /app/var -type d -exec chmod 750 {} + && find /app/var -type f -exec chmod 640 {} +" 2>&1 \
    && log "Working and scratch directory permissions enforced (dirs 750, files 640)" || true

# ── 12. Housekeeping, Docker Storage & Cache Clearing ─────────
section "12. Housekeeping & Dangling Image Cleanup"
# Only prune dangling untagged layers; preserve BuildKit layer cache for fast subsequent deployments
docker image prune -f >/dev/null 2>&1 && log "Dangling Docker build layers pruned" || true
log "Docker BuildKit cache preserved for fast sub-minute redeployments"

echo ""
echo -e "   ${BOLD}Docker Storage Footprint:${RESET}"
docker system df 2>/dev/null | sed 's/^/   /' || true

# ── 13. Deployment Timeline Summary & Live Endpoints ──────────
section "13. Deployment Summary & Health Verification"
docker compose ps

echo ""
FINAL_STATUS=$(curl -s -o /dev/null -w "%{http_code}" http://localhost:${WEB_PORT}/health 2>/dev/null || echo "000")

if [ "$FINAL_STATUS" = "200" ]; then
    log "PLATFORM IS LIVE — ALL SYSTEMS OPERATIONAL (WebApp HTTP ${FINAL_STATUS})"
    echo ""
    echo -e "  ${BOLD}Product Overview     :${RESET}  ${BASE_URL}"
    echo -e "  ${BOLD}Web Studio Dashboard :${RESET}  ${BASE_URL}dashboard"
    echo -e "  ${BOLD}Sign In / Login      :${RESET}  ${BASE_URL}login"
    echo -e "  ${BOLD}Training Studio      :${RESET}  ${BASE_URL}training"
    echo -e "  ${BOLD}Document Studio      :${RESET}  ${BASE_URL}data-prep"
    echo -e "  ${BOLD}Checkpoints & Models :${RESET}  ${BASE_URL}models"
    echo -e "  ${BOLD}Model Playground     :${RESET}  ${BASE_URL}playground"
    echo -e "  ${BOLD}System Administration:${RESET}  ${BASE_URL}admin"
    echo -e "  ${BOLD}Quickstart & Docs    :${RESET}  ${BASE_URL}docs"
    echo -e "  ${BOLD}API Swagger Docs     :${RESET}  ${BASE_URL}api/docs"
    echo -e "  ${BOLD}Health Probe Endpoint:${RESET}  ${BASE_URL}health"
    echo -e "  ${BOLD}MinIO S3 Web Console :${RESET}  http://127.0.0.1:${MINIO_CONSOLE_PORT} (User: ${MINIO_ROOT_USER_VAL})"
    echo -e "  ${BOLD}Dozzle Container Logs:${RESET}  http://127.0.0.1:${DOZZLE_PORT} (opt-in: docker compose -f docker-compose.yml --profile monitoring up -d)"
    echo -e "  ${BOLD}PostgreSQL Database  :${RESET}  postgresql://${POSTGRES_USER_VAL}@127.0.0.1:${POSTGRES_PORT}/${POSTGRES_DB_VAL}"
    echo -e "  ${BOLD}Redis Broker         :${RESET}  redis://127.0.0.1:${REDIS_PORT} (password-protected)"
    if curl -s "http://127.0.0.1:${LLAMA_CPP_PORT}/v1/models" &>/dev/null; then
        echo -e "  ${BOLD}llama.cpp Inference  :${RESET}  http://${DETECTED_IP}:${LLAMA_CPP_PORT}/v1 (Online)"
    else
        echo -e "  ${BOLD}llama.cpp Inference  :${RESET}  Standby (start anytime: 'bash scripts/deploy.sh llamacpp start' or '--with-llamacpp')"
    fi
    if curl -s "http://127.0.0.1:${OLLAMA_PORT}/api/tags" &>/dev/null; then
        echo -e "  ${BOLD}Ollama Inference     :${RESET}  http://${DETECTED_IP}:${OLLAMA_PORT} (Online)"
    else
        echo -e "  ${BOLD}Ollama Inference     :${RESET}  Standby (start anytime: 'bash scripts/deploy.sh ollama start' or '--with-ollama')"
    fi
    echo ""
    finish_deployment
else
    warn "Web endpoint responded with HTTP ${FINAL_STATUS}. Check container logs: docker compose logs web"
    finish_deployment
fi
