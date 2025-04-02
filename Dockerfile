FROM python:3.10-slim

# Set working directory
WORKDIR /app

# Install system dependencies required for geospatial libraries
RUN apt-get update && apt-get install -y \
    build-essential \
    libgdal-dev \
    gdal-bin \
    python3-gdal \
    libspatialindex-dev \
    git \
    ffmpeg \
    libsm6 \
    libxext6 \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/*

# Set environment variables for GDAL
ENV CPLUS_INCLUDE_PATH=/usr/include/gdal
ENV C_INCLUDE_PATH=/usr/include/gdal

# Copy requirements first to leverage Docker cache
COPY requirements.txt .

# Install Python dependencies
RUN pip install --no-cache-dir -r requirements.txt
RUN pip install git+https://github.com/asomoza/image_gen_aux.git

# Copy the application code
COPY . .

# Create necessary directories
RUN mkdir -p data/images \
    data/geojson_files \
    data/preprocessed_images \
    data/static/save \
    data/augmented_images \
    data/temp_previews

# Expose port 8000 for the FastAPI server
EXPOSE 8000

# Set environment variables for configuration
ENV PYTHONUNBUFFERED=1

# Enable PyTorch to detect MPS (Metal Performance Shaders) on Apple Silicon
ENV PYTORCH_ENABLE_MPS_FALLBACK=1

# Add a script to detect device and configure PyTorch
COPY <<'EOF' /app/start.sh
#!/bin/bash
echo "Checking for available devices..."

# Check if CPU mode is being forced
if [[ "$FORCE_CPU_MODE" == "1" || "$FORCE_CPU_MODE" == "true" || "$FORCE_CPU_MODE" == "yes" ]]; then
    echo "FORCE_CPU_MODE is set. Using CPU regardless of GPU availability."
    echo "Warning: Processing will be significantly slower without GPU acceleration."
else
    python -c '
import torch
if torch.cuda.is_available():
    print("CUDA is available, using GPU acceleration with NVIDIA")
elif hasattr(torch, "mps") and torch.backends.mps.is_available():
    print("MPS is available, using GPU acceleration with Apple Silicon")
    torch.backends.mps.is_built()
else:
    print("No GPU acceleration available, using CPU")
    print("Warning: Processing will be significantly slower in CPU mode")
'
fi

echo "Starting FastAPI server..."
exec uvicorn main:app --host 0.0.0.0 --port 8000
EOF

RUN chmod +x /app/start.sh

# Use the new startup script
CMD ["/app/start.sh"] 