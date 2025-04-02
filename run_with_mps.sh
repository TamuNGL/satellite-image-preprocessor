#!/bin/bash

# Script to run satellite-image-preprocessor with MPS support on Apple Silicon
echo "Starting Satellite Image Preprocessor with MPS support for Apple Silicon..."

# Check if running on Apple Silicon
if [[ $(uname -m) != "arm64" ]]; then
    echo "Warning: This script is designed for Apple Silicon (M1/M2/M3). Your processor is $(uname -m)."
    echo "The container will still run, but will fall back to CPU for processing."
    echo "This may be significantly slower for diffusion operations."
    read -p "Continue with CPU fallback? (y/n) " -n 1 -r
    echo
    if [[ ! $REPLY =~ ^[Yy]$ ]]; then
        echo "Operation cancelled."
        exit 1
    fi
    echo "Continuing with CPU fallback..."
fi

# Check if docker and docker-compose are installed
if ! command -v docker &> /dev/null; then
    echo "Error: Docker is not installed. Please install Docker Desktop for Mac."
    exit 1
fi

if ! command -v docker-compose &> /dev/null; then
    echo "Error: docker-compose is not installed."
    exit 1
fi

# Turn off NVIDIA GPU requirement if it's causing issues
echo "Setting up environment to use MPS instead of NVIDIA CUDA..."
export NVIDIA_DRIVER_CAPABILITIES=""
export PREFER_MPS=1
export ACCEPT_CPU_FALLBACK=1

# Build and run the container with docker-compose using the MPS-specific file
echo "Building and starting the container with MPS support (with CPU fallback if needed)..."
docker-compose -f docker-compose.mps.yml build
docker-compose -f docker-compose.mps.yml up -d

# Check if the container started successfully
if [ $? -eq 0 ]; then
    echo "Container started successfully!"
    echo "The API is available at http://localhost:8000"
    echo "API documentation is at http://localhost:8000/docs"
    echo ""
    echo "Device selection priority:"
    echo "1. MPS (Apple Silicon GPU) - if available"
    echo "2. CPU - fallback if MPS is not available"
    echo ""
    echo "To view logs: docker-compose -f docker-compose.mps.yml logs -f satellite-preprocessor"
    echo "To stop: docker-compose -f docker-compose.mps.yml down"
else
    echo "Error starting the container. Please check the Docker logs."
fi 