import torch

checkpoint = torch.load("test_checkpoint.pth", map_location="cpu")

if "model_state" in checkpoint:
    model_state = checkpoint["model_state"]
    print("Model state keys:")
    for key in list(model_state.keys())[:10]:
        print(f"  {key}")
    
    if any("encoder" in k for k in model_state.keys()):
        print("\n✓ This is SimpleConvDenoiser (U-Net)")
    elif any("input_conv" in k for k in model_state.keys()):
        print("\n✓ This is ResidualDenoiser")
    else:
        print("\n? Unknown model type")
