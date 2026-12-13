#!/usr/bin/env bash
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/compose-lib.sh"

require_docker
cd "$ROOT_DIR"

compose down

