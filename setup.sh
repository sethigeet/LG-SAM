#! /bin/bash

# Create a virtual environment
./bin/uv venv

# Install dependencies
./bin/uv pip install -r requirements.txt

# Install `sam3`
git clone https://github.com/facebookresearch/sam3.git # Clone `sam3`
cd sam3
sed -i 's/numpy==1.24.0/#numpy==1.24.0/' pyproject.toml # Patch `numpy` in pyproject.toml
./bin/uv pip install -e . # Install `sam3`
cd ..

# Extract checkpoints.zip
unzip checkpoints.zip

# Run `app.py`
./bin/uv run uvicorn app:app --host 0.0.0.0 --port 8001