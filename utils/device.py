import torch


def get_device(preference: str = "auto") -> torch.device:
    """Auto-select the best available device."""
    if preference != "auto":
        return torch.device(preference)
    if torch.backends.mps.is_available():
        device = torch.device("mps")
        print("Using MPS (Apple Silicon GPU)")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
        print("Using CUDA GPU")
    else:
        device = torch.device("cpu")
        print("Using CPU")
    return device
