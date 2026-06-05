import torch
from pathlib import Path

checkpoint_path = Path("unet_checkpoint.pth")
checkpoint = torch.load(checkpoint_path, map_location="cpu")

print("=== Checkpoint Structure ===")
if isinstance(checkpoint, dict):
    print(f"Type: dict with keys: {list(checkpoint.keys())}")
    
    # Check if it has model_state or state_dict
    if "model_state" in checkpoint:
        state_dict = checkpoint["model_state"]
        print(f"\nmodel_state keys: {list(state_dict.keys())[:10]}... (showing first 10)")
    elif "state_dict" in checkpoint:
        state_dict = checkpoint["state_dict"]
        print(f"\nstate_dict keys: {list(state_dict.keys())[:10]}... (showing first 10)")
    else:
        state_dict = checkpoint
        print(f"\nDirect state_dict keys: {list(state_dict.keys())[:10]}... (showing first 10)")
else:
    print(f"Type: {type(checkpoint)}")
    state_dict = checkpoint
    print(f"Keys: {list(state_dict.keys())[:10]}... (showing first 10)")

print(f"\nTotal keys in state_dict: {len(state_dict)}")

# Check what model this is
first_keys = list(state_dict.keys())
print(f"\nFirst few keys: {first_keys[:5]}")

if any("input_conv" in k for k in state_dict.keys()):
    print("\n✓ This is a ResidualDenoiser checkpoint")
elif any("encoder" in k for k in state_dict.keys()):
    print("\n✓ This is a SimpleConvDenoiser (U-Net) checkpoint")
else:
    print("\n? Unknown model type")
