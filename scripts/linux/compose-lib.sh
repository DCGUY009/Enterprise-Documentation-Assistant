#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

compose() {
  if docker compose version >/dev/null 2>&1; then
    docker compose "$@"
    return
  fi

  if command -v docker-compose >/dev/null 2>&1; then
    docker-compose "$@"
    return
  fi

  echo "Docker Compose is required. Install Docker with the Compose plugin on the Linux machine."
  exit 1
}

require_docker() {
  if ! command -v docker >/dev/null 2>&1; then
    echo "Docker is required on the Linux machine."
    exit 1
  fi

  if ! docker info >/dev/null 2>&1; then
    echo "Docker is installed but not reachable. Start Docker or check user permissions."
    echo "On many Linux systems, either run with sudo or add your user to the docker group."
    exit 1
  fi
}

