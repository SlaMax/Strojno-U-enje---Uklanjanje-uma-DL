import torch
import torch.nn as nn
import numpy as np
from pathlib import Path
from torch.utils.data import DataLoader
import csv

from data import VoiceBankDemandDataset
from models import ResidualDenoiser, SimpleConvDenoiser
from utils import compute_snr, compute_si_sdr, spectrogram_to_waveform, waveform_to_spectrogram

try:
    from pesq import pesq
except ImportError:
    pesq = None

try:
    from pystoi import stoi
except ImportError:
    stoi = None

def load_model(checkpoint_path, model_type):
    """Load model from checkpoint"""
    model = ResidualDenoiser()
    
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    
    # Handle different checkpoint formats
    if isinstance(checkpoint, dict):
        if "model_state" in checkpoint:
            state_dict = checkpoint["model_state"]
        elif "state_dict" in checkpoint:
            state_dict = checkpoint["state_dict"]
        else:
            state_dict = checkpoint
    else:
        state_dict = checkpoint
    
    model.load_state_dict(state_dict)
    return model

def denoise_sample(model, noisy, config, device):
    """Denoise a single sample"""
    with torch.no_grad():
        noisy = noisy.unsqueeze(0).to(device)
        noisy_spec = waveform_to_spectrogram(
            noisy, 
            n_fft=config["n_fft"], 
            hop_length=config["hop_length"], 
            win_length=config["win_length"]
        )
        noisy_mag = noisy_spec.abs().unsqueeze(1)
        mask = model(noisy_mag)
        estimated_spec = noisy_spec * mask.squeeze(1)
        estimate = spectrogram_to_waveform(
            estimated_spec.cpu(),
            n_fft=config["n_fft"],
            hop_length=config["hop_length"],
            win_length=config["win_length"],
            length=noisy.shape[-1],
        )
    return estimate

def compute_metrics(clean, estimate):
    """Compute all metrics for a sample"""
    snr = compute_snr(clean.unsqueeze(0), estimate.unsqueeze(0)).item()
    si_sdr = compute_si_sdr(clean.unsqueeze(0), estimate.unsqueeze(0)).item()
    
    clean_np = clean.numpy().flatten()
    estimate_np = estimate.numpy().flatten()
    
    pesq_val = None
    stoi_val = None
    
    if pesq is not None:
        try:
            pesq_val = pesq(16000, clean_np, estimate_np, "wb")
        except Exception:
            pass
    
    if stoi is not None:
        try:
            stoi_val = stoi(clean_np, estimate_np, 16000, extended=False)
        except Exception:
            pass
    
    return snr, si_sdr, pesq_val, stoi_val

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}\n")
    
    config = {"n_fft": 512, "hop_length": 128, "win_length": 512}
    
    # Load models
    print("Loading models...")
    unet_model = load_model("unet_checkpoint.pth", "unet").to(device).eval()
    residual_model = load_model("residual_checkpoint_colab.pth", "residual").to(device).eval()
    print("✓ Models loaded\n")
    
    # Load dataset
    dataset = VoiceBankDemandDataset("dataset", subset="test")
    print(f"Evaluating {len(dataset)} samples...\n")
    
    # CSV headers
    csv_headers = [
        "Sample_ID", "Filename",
        "Noisy_SNR", "Noisy_SI_SDR", "Noisy_PESQ", "Noisy_STOI",
        "UNet_SNR", "UNet_SI_SDR", "UNet_PESQ", "UNet_STOI",
        "Residual_SNR", "Residual_SI_SDR", "Residual_PESQ", "Residual_STOI"
    ]
    
    # Open CSV for writing
    csv_file = Path("evaluation_results.csv")
    with open(csv_file, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(csv_headers)
        
        with torch.no_grad():
            for idx in range(len(dataset)):
                noisy, clean = dataset[idx]
                
                # Get original filename
                clean_path, noisy_path = dataset.pairs[idx]
                filename = clean_path.name
                
                # Metrics for noisy (baseline)
                noisy_snr, noisy_si_sdr, noisy_pesq, noisy_stoi = compute_metrics(clean, noisy)
                
                # Denoise with U-Net
                unet_estimate = denoise_sample(unet_model, noisy, config, device)
                unet_snr, unet_si_sdr, unet_pesq, unet_stoi = compute_metrics(clean, unet_estimate)
                
                # Denoise with Residual
                residual_estimate = denoise_sample(residual_model, noisy, config, device)
                residual_snr, residual_si_sdr, residual_pesq, residual_stoi = compute_metrics(clean, residual_estimate)
                
                # Write row
                row = [
                    idx + 1,
                    filename,
                    f"{noisy_snr:.3f}", f"{noisy_si_sdr:.3f}", 
                    f"{noisy_pesq:.3f}" if noisy_pesq else "N/A",
                    f"{noisy_stoi:.3f}" if noisy_stoi else "N/A",
                    f"{unet_snr:.3f}", f"{unet_si_sdr:.3f}",
                    f"{unet_pesq:.3f}" if unet_pesq else "N/A",
                    f"{unet_stoi:.3f}" if unet_stoi else "N/A",
                    f"{residual_snr:.3f}", f"{residual_si_sdr:.3f}",
                    f"{residual_pesq:.3f}" if residual_pesq else "N/A",
                    f"{residual_stoi:.3f}" if residual_stoi else "N/A",
                ]
                writer.writerow(row)
                
                # Progress
                if (idx + 1) % 100 == 0:
                    print(f"Processed {idx+1}/{len(dataset)} samples...")
    
    print(f"\n✓ CSV saved to: {csv_file}")
    
    # Print summary statistics
    print("\n" + "="*80)
    print("SUMMARY STATISTICS")
    print("="*80)
    
    import pandas as pd
    df = pd.read_csv(csv_file)
    
    # Convert numeric columns
    numeric_cols = [col for col in df.columns if col not in ["Sample_ID", "Filename"]]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors='coerce')
    
    print("\nNOISY AUDIO (Baseline):")
    print(f"  SNR:   {df['Noisy_SNR'].mean():.3f} ± {df['Noisy_SNR'].std():.3f} dB")
    print(f"  SI-SDR: {df['Noisy_SI_SDR'].mean():.3f} ± {df['Noisy_SI_SDR'].std():.3f} dB")
    print(f"  PESQ:  {df['Noisy_PESQ'].mean():.3f} ± {df['Noisy_PESQ'].std():.3f}")
    print(f"  STOI:  {df['Noisy_STOI'].mean():.3f} ± {df['Noisy_STOI'].std():.3f}")
    
    print("\nU-NET:")
    print(f"  SNR:   {df['UNet_SNR'].mean():.3f} ± {df['UNet_SNR'].std():.3f} dB")
    print(f"  SI-SDR: {df['UNet_SI_SDR'].mean():.3f} ± {df['UNet_SI_SDR'].std():.3f} dB")
    print(f"  PESQ:  {df['UNet_PESQ'].mean():.3f} ± {df['UNet_PESQ'].std():.3f}")
    print(f"  STOI:  {df['UNet_STOI'].mean():.3f} ± {df['UNet_STOI'].std():.3f}")
    
    print("\nRESIDUAL NETWORK:")
    print(f"  SNR:   {df['Residual_SNR'].mean():.3f} ± {df['Residual_SNR'].std():.3f} dB")
    print(f"  SI-SDR: {df['Residual_SI_SDR'].mean():.3f} ± {df['Residual_SI_SDR'].std():.3f} dB")
    print(f"  PESQ:  {df['Residual_PESQ'].mean():.3f} ± {df['Residual_PESQ'].std():.3f}")
    print(f"  STOI:  {df['Residual_STOI'].mean():.3f} ± {df['Residual_STOI'].std():.3f}")
    
    print("\nIMPROVEMENT (U-Net vs Noisy):")
    print(f"  SNR:   {(df['UNet_SNR'].mean() - df['Noisy_SNR'].mean()):.3f} dB")
    print(f"  SI-SDR: {(df['UNet_SI_SDR'].mean() - df['Noisy_SI_SDR'].mean()):.3f} dB")
    print(f"  PESQ:  {(df['UNet_PESQ'].mean() - df['Noisy_PESQ'].mean()):.3f}")
    print(f"  STOI:  {(df['UNet_STOI'].mean() - df['Noisy_STOI'].mean()):.3f}")
    
    print("\nIMPROVEMENT (Residual vs Noisy):")
    print(f"  SNR:   {(df['Residual_SNR'].mean() - df['Noisy_SNR'].mean()):.3f} dB")
    print(f"  SI-SDR: {(df['Residual_SI_SDR'].mean() - df['Noisy_SI_SDR'].mean()):.3f} dB")
    print(f"  PESQ:  {(df['Residual_PESQ'].mean() - df['Noisy_PESQ'].mean()):.3f}")
    print(f"  STOI:  {(df['Residual_STOI'].mean() - df['Noisy_STOI'].mean()):.3f}")
    print("="*80)

if __name__ == "__main__":
    main()
