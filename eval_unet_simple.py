import torch
import torch.nn as nn
import numpy as np
from pathlib import Path
from torch.utils.data import DataLoader
import torchaudio.transforms as T
import torchaudio

from data import VoiceBankDemandDataset
from models import ResidualDenoiser
from utils import compute_snr, compute_si_sdr, spectrogram_to_waveform, waveform_to_spectrogram

try:
    from pesq import pesq
except ImportError:
    pesq = None

try:
    from pystoi import stoi
except ImportError:
    stoi = None

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}\n")
    
    # Load model
    model = ResidualDenoiser().to(device)
    checkpoint = torch.load("unet_checkpoint.pth", map_location="cpu")
    model.load_state_dict(checkpoint)
    model.eval()
    print("✓ Model loaded successfully\n")
    
    # Load dataset
    dataset = VoiceBankDemandDataset("dataset", subset="test")
    print(f"Test set size: {len(dataset)} samples")
    
    # Evaluate on all samples
    num_samples = len(dataset)  # Evaluate all samples
    print(f"Evaluating on {num_samples} samples...\n")
    
    config = {"n_fft": 512, "hop_length": 128, "win_length": 512}
    
    snr_scores = []
    si_sdr_scores = []
    pesq_scores = []
    stoi_scores = []
    
    with torch.no_grad():
        for idx in range(num_samples):
            noisy, clean = dataset[idx]
            noisy = noisy.unsqueeze(0).to(device)  # [1, T]
            clean = clean.unsqueeze(0)  # [1, T]
            
            # Forward pass
            noisy_spec = waveform_to_spectrogram(
                noisy, 
                n_fft=config["n_fft"], 
                hop_length=config["hop_length"], 
                win_length=config["win_length"]
            )  # [B, 1, F, T]
            noisy_mag = noisy_spec.abs().unsqueeze(1)  # [B, 1, 1, F, T]
            mask = model(noisy_mag)  # [B, 1, 1, F, T]
            estimated_spec = noisy_spec * mask.squeeze(1)  # [B, 1, F, T]
            
            estimate = spectrogram_to_waveform(
                estimated_spec.cpu(),
                n_fft=config["n_fft"],
                hop_length=config["hop_length"],
                win_length=config["win_length"],
                length=noisy.shape[-1],
            )
            
            # Compute metrics
            snr = compute_snr(clean, estimate.unsqueeze(0))
            si_sdr = compute_si_sdr(clean, estimate.unsqueeze(0))
            
            snr_scores.append(snr.item())
            si_sdr_scores.append(si_sdr.item())
            
            # External metrics
            clean_np = clean.numpy().flatten()
            estimate_np = estimate.numpy().flatten()
            
            if pesq is not None:
                try:
                    pesq_val = pesq(16000, clean_np, estimate_np, "wb")
                    pesq_scores.append(pesq_val)
                except Exception as e:
                    pass
            
            if stoi is not None:
                try:
                    stoi_val = stoi(clean_np, estimate_np, 16000, extended=False)
                    stoi_scores.append(stoi_val)
                except Exception as e:
                    pass
            
            # Print progress
            if (idx + 1) % 50 == 0:
                print(f"Processed {idx+1}/{num_samples} samples...")
    
    print("\n" + "="*60)
    print("EVALUATION RESULTS")
    print("="*60)
    print(f"Samples evaluated: {num_samples}")
    print(f"  SNR (avg):   {np.mean(snr_scores):.3f} dB ± {np.std(snr_scores):.3f} dB")
    print(f"  SI-SDR (avg):{np.mean(si_sdr_scores):.3f} dB ± {np.std(si_sdr_scores):.3f} dB")
    
    if pesq_scores:
        print(f"  PESQ (avg):  {np.mean(pesq_scores):.3f} ± {np.std(pesq_scores):.3f}")
    else:
        print("  PESQ:        not available")
    
    if stoi_scores:
        print(f"  STOI (avg):  {np.mean(stoi_scores):.3f} ± {np.std(stoi_scores):.3f}")
    else:
        print("  STOI:        not available")
    print("="*60)

if __name__ == "__main__":
    main()
