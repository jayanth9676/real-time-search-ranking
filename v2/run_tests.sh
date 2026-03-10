#!/bin/bash
# Run all tests

source .venv/bin/activate
export PYTHONPATH=src:$PYTHONPATH

echo "╔════════════════════════════════════════════════════════════╗"
echo "║  Running Tests                                             ║"
echo "╚════════════════════════════════════════════════════════════╝"
echo

echo "1. Quick Test..."
python tests/test_v6_quick.py 2>&1 | tail -20
echo

echo "2. Comprehensive Test..."
python tests/test_v6_comprehensive.py 2>&1 | tail -30
echo

echo "╔════════════════════════════════════════════════════════════╗"
echo "║  Tests Complete                                            ║"
echo "╚════════════════════════════════════════════════════════════╝"
