#!/usr/bin/env bash
# Convenience script to run benchmarks across all providers

set -euo pipefail

HELP_MESSAGE="Multi-Provider Benchmark Runner

Usage: $0 BENCHMARK_TYPE [OPTIONS]

Benchmark Types:
  circuits    Run circuit analysis benchmarks
  neurons     Run neuron analysis benchmarks  
  probes      Run probe analysis benchmarks
  all         Run all benchmark types sequentially

Options:
  --providers PROVIDERS    Comma-separated list of providers [default: claude,gemini,codex]
  --concurrent LIMIT       Max concurrent sessions per provider [default: 2]
  --help                   Show this help message

Examples:
  $0 circuits                           # Run circuits with all providers
  $0 all --providers codex              # Run all benchmarks with codex only
  $0 neurons --providers claude,gemini  # Run neurons with claude and gemini
  $0 probes --concurrent 1              # Run probes with 1 concurrent session per provider"

# Check if first argument is provided or if help is requested
if [[ $# -eq 0 ]] || [[ "$1" == "--help" ]] || [[ "$1" == "-h" ]]; then
    echo "$HELP_MESSAGE"
    exit 0
fi

BENCHMARK_TYPE="$1"
shift

# Set default providers to all available
DEFAULT_PROVIDERS="claude,gemini,codex"
SCRIPT_ARGS=""

# Parse remaining arguments and pass them through
while [[ $# -gt 0 ]]; do
    case $1 in
        --help)
            echo "$HELP_MESSAGE"
            exit 0
            ;;
        --providers)
            SCRIPT_ARGS="$SCRIPT_ARGS --providers $2"
            shift 2
            ;;
        --concurrent)
            SCRIPT_ARGS="$SCRIPT_ARGS --concurrent $2"
            shift 2
            ;;
        *)
            echo "Unknown option: $1"
            echo "$HELP_MESSAGE"
            exit 1
            ;;
    esac
done

# Add default providers if not specified
if [[ "$SCRIPT_ARGS" != *"--providers"* ]]; then
    SCRIPT_ARGS="$SCRIPT_ARGS --providers $DEFAULT_PROVIDERS"
fi

# Handle "all" benchmark type
if [[ "$BENCHMARK_TYPE" == "all" ]]; then
    echo "🚀 Running ALL benchmark types sequentially"
    echo "⚙️  Args: $SCRIPT_ARGS"
    echo
    
    BENCHMARK_TYPES=("circuits" "neurons" "probes" "")
    
    for benchmark in "${BENCHMARK_TYPES[@]}"; do
        echo "▶ Starting $benchmark benchmark..."
        case "$benchmark" in
            circuits)
                SCRIPT_PATH="./scripts/runners/run_circuits_copilot.sh"
                ;;
            neurons)
                SCRIPT_PATH="./scripts/runners/run_neurons_copilot.sh"
                ;;
            probes)
                SCRIPT_PATH="./scripts/runners/run_probes_copilot.sh"
                ;;
        esac
        
        echo "📁 Script: $SCRIPT_PATH"
        $SCRIPT_PATH $SCRIPT_ARGS
        
        if [[ $? -eq 0 ]]; then
            echo "✅ $benchmark benchmark completed successfully"
        else
            echo "❌ $benchmark benchmark failed"
            exit 1
        fi
        echo
    done
    
    echo "🎉 All benchmarks completed!"
    exit 0
fi

# Map benchmark type to script (single benchmark mode)
case "$BENCHMARK_TYPE" in
    circuits)
        SCRIPT_PATH="./scripts/runners/run_circuits_copilot.sh"
        ;;
    neurons)
        SCRIPT_PATH="./scripts/runners/run_neurons_copilot.sh"
        ;;
    probes)
        SCRIPT_PATH="./scripts/runners/run_probes_copilot.sh"
        ;;
    *)
        echo "Error: Unknown benchmark type '$BENCHMARK_TYPE'"
        echo "Valid types: circuits, neurons, probes, all"
        exit 1
        ;;
esac

echo "🚀 Running $BENCHMARK_TYPE benchmark with multi-provider support"
echo "📁 Script: $SCRIPT_PATH"
echo "⚙️  Args: $SCRIPT_ARGS"
echo

# Execute the benchmark script
exec $SCRIPT_PATH $SCRIPT_ARGS