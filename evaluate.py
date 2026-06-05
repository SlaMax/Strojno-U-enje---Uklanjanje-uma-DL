import argparse
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader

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


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate denoising model")
    parser.add_argument("--data-root", required=True, help="Path to VoiceBank-DEMAND dataset root")
    parser.add_argument("--checkpoint", required=True, help="Path to model checkpoint")
    parser.add_argument("--model", default="residual", choices=["residual", "unet"], help="Model architecture")
    parser.add_argument("--batch-size", type=int, default=1, help="Evaluation batch size")
    parser.add_argument("--num-workers", type=int, default=0, help="Dataloader num workers")
    return parser.parse_args()


def build_model(name: str, device: torch.device):
    if name == "residual":
        return ResidualDenoiser().to(device)
    if name == "unet":
        return SimpleConvDenoiser().to(device)
    raise ValueError(f"Unsupported model: {name}")


def load_checkpoint(checkpoint_path: Path, model: torch.nn.Module):
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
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


def denoise_batch(model, noisy, config, device):
    noisy = noisy.to(device)
    noisy_spec = waveform_to_spectrogram(noisy, n_fft=config["n_fft"], hop_length=config["hop_length"], win_length=config["win_length"])  # [B, 1, F, T]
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
    return estimate.cpu()


def compute_external_scores(clean_wav, estimated_wav, sample_rate):
    clean_np = clean_wav.numpy().flatten()
    estimate_np = estimated_wav.numpy().flatten()
    scores = {}
    if pesq is not None:
        try:
            scores["pesq"] = pesq(sample_rate, clean_np, estimate_np, "wb")
        except Exception:
            scores["pesq"] = None
    if stoi is not None:
        try:
            scores["stoi"] = stoi(clean_np, estimate_np, sample_rate, extended=False)
        except Exception:
            scores["stoi"] = None
    return scores


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    config = {"n_fft": 512, "hop_length": 128, "win_length": 512}

    model = build_model(args.model, device)
    load_checkpoint(Path(args.checkpoint), model)
    model.eval()

    dataset = VoiceBankDemandDataset(args.data_root, subset="test")
    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=args.num_workers)

    snr_scores = []
    si_sdr_scores = []
    pesq_scores = []
    stoi_scores = []

    with torch.no_grad():
        for noisy, clean in loader:
            estimate = denoise_batch(model, noisy, config, device)
            snr_scores.append(compute_snr(clean, estimate).item())
            si_sdr_scores.append(compute_si_sdr(clean, estimate).item())
            external = compute_external_scores(clean.squeeze(0), estimate.squeeze(0), sample_rate=16000)
            if external.get("pesq") is not None:
                pesq_scores.append(external["pesq"])
            if external.get("stoi") is not None:
                stoi_scores.append(external["stoi"])

    print(f"Evaluation results on {len(loader.dataset)} examples:")
    print(f"  SNR:   {np.mean(snr_scores):.3f} dB")
    print(f"  SI-SDR: {np.mean(si_sdr_scores):.3f} dB")
    if pesq_scores:
        print(f"  PESQ:  {np.mean(pesq_scores):.3f}")
    else:
        print("  PESQ:  not available (install pesq)")
    if stoi_scores:
        print(f"  STOI:  {np.mean(stoi_scores):.3f}")
    else:
        print("  STOI:  not available (install pystoi)")


if __name__ == "__main__":
    main()
