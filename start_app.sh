#!/bin/bash
# Get directory of this script
DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
cd "$DIR"

# Check if app.py exists
if [ ! -f "app.py" ]; then
    echo "Error: app.py not found in $DIR"
    exit 1
fi

echo "Starting Streamlit App using python: $(which python)"
python -m streamlit run app.py
