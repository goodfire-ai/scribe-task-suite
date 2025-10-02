#!/usr/bin/env bash
# Script to organize existing scattered output files into a retrospective run directory

set -euo pipefail

# Create a retrospective run directory for existing files
RETRO_RUN_DIR="runs/circuits_existing_$(date +"%Y-%m-%d_%H-%M-%S")"
mkdir -p "$RETRO_RUN_DIR"/{logs,notebooks,results}

echo "▶ Organizing existing scattered files into $RETRO_RUN_DIR/"

# Move scattered JSON files
moved_count=0
for file in circuit_*.json real_circuits_*.json circuit_evaluation_results.json; do
    if [[ -f "$file" ]]; then
        mv "$file" "$RETRO_RUN_DIR/results/"
        echo "  ✔ Moved $file to results/"
        ((moved_count++))
    fi
done

# Move existing notebooks (all the timestamp-prefixed ones)
notebook_count=0
for notebook in notebooks/2025-09-05-*.ipynb; do
    if [[ -f "$notebook" ]]; then
        mv "$notebook" "$RETRO_RUN_DIR/notebooks/"
        echo "  ✔ Moved $(basename "$notebook") to notebooks/"
        ((notebook_count++))
    fi
done

# Move existing logs if any
log_count=0
for log in logs/*.log; do
    if [[ -f "$log" ]]; then
        mv "$log" "$RETRO_RUN_DIR/logs/"
        echo "  ✔ Moved $(basename "$log") to logs/"
        ((log_count++))
    fi
done

echo "✔ Organization complete!"
echo "  📊 Moved $moved_count JSON result files"
echo "  📔 Moved $notebook_count notebook files"
echo "  📁 Moved $log_count log files"
echo "  📁 All files organized in: $RETRO_RUN_DIR/"
echo ""
echo "📝 Note: Scripts have been reorganized into scripts/ directory"
echo "   Use convenience scripts: ./run_circuits.sh, ./run_neurons.sh, etc."