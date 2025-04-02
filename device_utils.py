"""
Device detection and selection utilities.
Helps the application choose between CUDA (NVIDIA), MPS (Apple), or CPU.
"""

import torch
import logging
import os

logger = logging.getLogger(__name__)

def get_device():
    """
    Detects and returns the best available device for PyTorch.
    Priority: CUDA (NVIDIA) > MPS (Apple Silicon) > CPU
    
    If PREFER_MPS environment variable is set, MPS will be preferred over CUDA
    If FORCE_CPU_MODE environment variable is set, CPU will be used regardless of GPU availability
    
    Returns:
        torch.device: The detected device
    """
    # First check if CPU mode is being forced
    force_cpu = os.environ.get("FORCE_CPU_MODE", "0").lower() in ("1", "true", "yes")
    if force_cpu:
        logger.info("Forcing CPU mode due to FORCE_CPU_MODE=1 environment setting")
        logger.warning("CPU processing will be significantly slower than GPU acceleration")
        return torch.device("cpu")
    
    device = torch.device("cpu")
    
    # Check if we should prefer MPS over CUDA
    prefer_mps = os.environ.get("PREFER_MPS", "0").lower() in ("1", "true", "yes")
    
    # Check for MPS first if preferred, otherwise check CUDA first
    if prefer_mps:
        if hasattr(torch, "mps") and torch.backends.mps.is_available():
            # Make sure MPS backend is built and initialized
            torch.backends.mps.is_built()
            device = torch.device("mps")
            logger.info("Using MPS device (Apple Silicon) - preferred by environment setting")
        elif torch.cuda.is_available():
            device = torch.device("cuda")
            logger.info(f"Using CUDA device: {torch.cuda.get_device_name(0)}")
            logger.info(f"CUDA version: {torch.version.cuda}")
        else:
            logger.info("No GPU acceleration available, falling back to CPU")
    else:
        # Default priority: CUDA > MPS > CPU
        if torch.cuda.is_available():
            device = torch.device("cuda")
            logger.info(f"Using CUDA device: {torch.cuda.get_device_name(0)}")
            logger.info(f"CUDA version: {torch.version.cuda}")
        elif hasattr(torch, "mps") and torch.backends.mps.is_available():
            # Make sure MPS backend is built and initialized
            torch.backends.mps.is_built()
            device = torch.device("mps")
            logger.info("Using MPS device (Apple Silicon)")
        else:
            # Check if CPU fallback is explicitly accepted
            accept_cpu = os.environ.get("ACCEPT_CPU_FALLBACK", "1").lower() in ("1", "true", "yes")
            if accept_cpu:
                logger.info("No GPU acceleration available, using CPU for processing")
                logger.info("Note: CPU processing may be significantly slower for diffusion models")
            else:
                logger.warning("No GPU acceleration available and CPU fallback not explicitly accepted")
                logger.warning("Set ACCEPT_CPU_FALLBACK=1 to confirm CPU usage is acceptable")
                logger.info("Proceeding with CPU processing (may be very slow)")
            
            # We still use CPU regardless of acceptance, but this provides better logging
            device = torch.device("cpu")
        
    return device

def is_gpu_available():
    """
    Returns whether any GPU acceleration is available (CUDA or MPS).
    
    Returns:
        bool: True if GPU acceleration is available
    """
    # If CPU mode is forced, report as if no GPU is available
    force_cpu = os.environ.get("FORCE_CPU_MODE", "0").lower() in ("1", "true", "yes")
    if force_cpu:
        return False
        
    return torch.cuda.is_available() or (hasattr(torch, "mps") and torch.backends.mps.is_available())

def get_device_memory_info():
    """
    Returns memory information for the current device if available.
    
    Returns:
        dict: Memory information or None if not available
    """
    # Only attempt to get memory info if not in forced CPU mode
    force_cpu = os.environ.get("FORCE_CPU_MODE", "0").lower() in ("1", "true", "yes")
    if force_cpu:
        return None
        
    if torch.cuda.is_available():
        # Get memory information for CUDA devices
        device_count = torch.cuda.device_count()
        memory_info = {}
        
        for i in range(device_count):
            memory_info[f"cuda:{i}"] = {
                "device_name": torch.cuda.get_device_name(i),
                "total_memory": torch.cuda.get_device_properties(i).total_memory,
                "free_memory": torch.cuda.memory_reserved(i) - torch.cuda.memory_allocated(i),
                "used_memory": torch.cuda.memory_allocated(i)
            }
        return memory_info
    
    # No memory info available for MPS or CPU
    return None

# Sample usage example
if __name__ == "__main__":
    device = get_device()
    print(f"Using device: {device}")
    
    is_gpu = is_gpu_available()
    print(f"GPU acceleration available: {is_gpu}")
    
    if str(device) == "cpu":
        print("Warning: Using CPU for processing may be very slow for diffusion models!")
    
    memory_info = get_device_memory_info()
    if memory_info:
        print("Memory information:")
        for device_id, info in memory_info.items():
            print(f"Device {device_id}: {info['device_name']}")
            print(f"  Total memory: {info['total_memory'] / 1e9:.2f} GB")
            print(f"  Used memory: {info['used_memory'] / 1e9:.2f} GB")
            print(f"  Free memory: {info['free_memory'] / 1e9:.2f} GB") 