#!/bin/bash
# Setup script for Real-Time Search Ranking

echo "╔════════════════════════════════════════════════════════════╗"
echo "║  Real-Time Search Ranking - Setup                          ║"
echo "╚════════════════════════════════════════════════════════════╝"
echo

# Check Python
if ! command -v python3 &> /dev/null; then
    echo "❌ Python 3 not found"
    exit 1
fi
echo "✅ Python 3 found"

# Create virtual environment
if [ ! -d ".venv" ]; then
    echo "Creating virtual environment..."
    python3 -m venv .venv || uv venv
fi
echo "✅ Virtual environment ready"

# Activate and install
echo "Installing dependencies..."
source .venv/bin/activate
pip install -q -r requirements.txt || uv pip install -r requirements.txt
echo "✅ Dependencies installed"

echo
echo "╔════════════════════════════════════════════════════════════╗"
echo "║  Setup Complete                                            ║"
echo "╚════════════════════════════════════════════════════════════╝"
echo
echo "Quick Start:"
echo "  1. source .venv/bin/activate"
echo "  2. python tests/test_v6_quick.py"
echo "  3. python tests/test_v6_comprehensive.py"
echo
