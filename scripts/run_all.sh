#!/usr/bin/env bash
# End-to-end reproduction. Fill in as modules are implemented.
set -euo pipefail
cd "$(dirname "$0")/.."

# 1. Dev split + baselines
# python -m src.data
# 2. Tune on dev
# python -m src.tune --model tfidf
# python -m src.tune --model embedding
# 3. Learning curve (dev while developing; --final for reported numbers)
# python -m src.learning_curve --final
# 4. Final test-set evaluation (run once)
# python -m src.evaluate --final
# 5. Error analysis
# python -m src.error_analysis

echo "Not implemented yet — see README."
