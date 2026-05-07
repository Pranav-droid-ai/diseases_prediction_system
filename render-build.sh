#!/usr/bin/env bash
set -euo pipefail

# Render native Python builds may not allow apt-get.
# If installation isn't permitted, continue and let the app fall back to HTML reports.
if command -v apt-get >/dev/null 2>&1; then
  apt-get update && apt-get install -y wkhtmltopdf || echo "wkhtmltopdf install skipped (no permission)."
else
  echo "apt-get not available; skipping wkhtmltopdf install."
fi