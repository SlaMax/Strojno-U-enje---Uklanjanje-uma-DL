import torch
from pathlib import Path

# Provjeri koja arhitektura je u svakom checkpointu
checkpoints = {
    "test_checkpoint.pth": "Nepoznato",
    "unet_checkpoint.pth": "Nepoznato", 
    "residual_checkpoint_colab.pth": "Nepoznato"
}

for ckpt_name in checkpoints:
    try:
        checkpoint = torch.load(ckpt_name, map_location="cpu")
        state_dict = checkpoint
        
        first_keys = list(state_dict.keys())[:5]
        
        if any("encoder" in k for k in state_dict.keys()):
            model_type = "SimpleConvDenoiser (U-Net)"
        elif any("input_conv" in k for k in state_dict.keys()):
            model_type = "ResidualDenoiser"
        else:
            model_type = "Unknown"
        
        checkpoints[ckpt_name] = model_type
        print(f"{ckpt_name}: {model_type}")
        print(f"  Keys: {first_keys}")
    except Exception as e:
        print(f"{ckpt_name}: ERROR - {e}")

print("\nCheckpoint mapping:")
print(checkpoints)
