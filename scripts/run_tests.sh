#!/usr/bin/env bash
# Run the cachelease test suite with the standard library unittest runner.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
exec python3 -m unittest discover -s tests -v "$@"
