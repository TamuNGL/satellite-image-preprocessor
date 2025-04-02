#!/bin/bash

# Script to run satellite-image-preprocessor in CPU-only mode
echo "Starting Satellite Image Preprocessor in CPU-only mode..."
echo "WARNING: Processing will be significantly slower without GPU acceleration."
echo "         This mode is recommended only when no NVIDIA or Apple Silicon GPU is available."

# Confirm the user wants to proceed with CPU mode
read -p "Continue with CPU-only mode? (y/n) " -n 1 -r
echo
if [[ ! $REPLY =~ ^[Yy]$ ]]; then
    echo "Operation cancelled."
    exit 1
fi

# Check if docker and docker-compose are installed
if ! command -v docker &> /dev/null; then
    echo "Error: Docker is not installed. Please install Docker Desktop."
    exit 1
fi

if ! command -v docker-compose &> /dev/null; then
    echo "Error: docker-compose is not installed."
    exit 1
fi

# Create a temporary docker-compose file for CPU-only mode
cat > docker-compose.cpu.yml << EOF
version: '3.8'

services:
  satellite-preprocessor:
    build:
      context: .
      dockerfile: Dockerfile
    ports:
      - "8000:8000"
    volumes:
      - ./data:/app/data
    restart: unless-stopped
    environment:
      - PYTHONUNBUFFERED=1
      - PYTORCH_ENABLE_MPS_FALLBACK=0
      - PREFER_MPS=0
      - ACCEPT_CPU_FALLBACK=1
      - FORCE_CPU_MODE=1
EOF

echo "Created CPU configuration."
echo "Building and starting the container in CPU-only mode..."

# Turn off GPU capabilities
export NVIDIA_DRIVER_CAPABILITIES=""
export PREFER_MPS=0
export ACCEPT_CPU_FALLBACK=1
export FORCE_CPU_MODE=1

# Build and run the container with docker-compose using the CPU-specific file
docker-compose -f docker-compose.cpu.yml build
docker-compose -f docker-compose.cpu.yml up -d

# Check if the container started successfully
if [ $? -eq 0 ]; then
    echo "Container started successfully in CPU-only mode!"
    echo "The API is available at http://localhost:8000"
    echo "API documentation is at http://localhost:8000/docs"
    echo ""
    echo "NOTE: Processing will be MUCH slower without GPU acceleration."
    echo "      For diffusion models, generation may take 10-20x longer than with GPU."
    echo ""
    echo "To view logs: docker-compose -f docker-compose.cpu.yml logs -f satellite-preprocessor"
    echo "To stop: docker-compose -f docker-compose.cpu.yml down"
else
    echo "Error starting the container. Please check the Docker logs."
fi 