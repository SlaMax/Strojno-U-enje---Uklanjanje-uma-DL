import argparse
from pathlib import Path
import soundfile as sf
import torch

from models import ResidualDenoiser, SimpleConvDenoiser
from utils import spectrogram_to_waveform, waveform_to_spectrogram, compute_snr, compute_si_sdr


def parse_args():
    parser = argparse.ArgumentParser(description="Denoise a single audio file")
    parser.add_argument("--checkpoint", required=True, help="Path to model checkpoint")
    parser.add_argument("--input", required=True, help="Noisy input WAV file")
    parser.add_argument("--output", required=True, help="Destination denoised WAV file")
    parser.add_argument("--clean", default=None, help="Optional clean reference WAV for comparison")
    parser.add_argument("--model", default="residual", choices=["residual", "unet"], help="Model architecture")
    parser.add_argument("--sample-rate", type=int, default=16000, help="Sample rate")
    return parser.parse_args()


def build_model(name: str, device: torch.device):
    if name == "residual":
        return ResidualDenoiser().to(device)
    if name == "unet":
        return SimpleConvDenoiser().to(device)
    raise ValueError(f"Unsupported model: {name}")


def load_checkpoint(checkpoint_path: Path, model: torch.nn.Module):
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    model.load_state_dict(checkpoint["model_state"])
    return model


def denoise_file(model, waveform, config, device):
    model.eval()
    with torch.no_grad():
        waveform = torch.from_numpy(waveform).unsqueeze(0).to(device)
        spec = waveform_to_spectrogram(waveform, n_fft=config["n_fft"], hop_length=config["hop_length"], win_length=config["win_length"])
        noisy_mag = spec.abs().unsqueeze(1)
        mask = model(noisy_mag)
        estimate_spec = spec * mask.squeeze(1)
        denoised = spectrogram_to_waveform(estimate_spec, n_fft=config["n_fft"], hop_length=config["hop_length"], win_length=config["win_length"], length=waveform.shape[-1])
        return denoised.squeeze(0).cpu().numpy()


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(args.model, device)
    load_checkpoint(Path(args.checkpoint), model)

    waveform, sr = sf.read(args.input)
    if waveform.ndim > 1:
        waveform = waveform.mean(axis=1)
    if sr != args.sample_rate:
        raise ValueError(f"Expected sample rate {args.sample_rate}, got {sr}")

    denoised = denoise_file(model, waveform.astype("float32"), {"n_fft": 512, "hop_length": 128, "win_length": 512}, device)
    sf.write(args.output, denoised, args.sample_rate)
    print(f"Saved denoised output to {args.output}")

    if args.clean is not None:
        clean_waveform, clean_sr = sf.read(args.clean)
        if clean_waveform.ndim > 1:
            clean_waveform = clean_waveform.mean(axis=1)
        if clean_sr != args.sample_rate:
            raise ValueError(f"Expected sample rate {args.sample_rate}, got {clean_sr}")
        min_len = min(len(clean_waveform), len(denoised))
        clean_tensor = torch.from_numpy(clean_waveform[:min_len].astype("float32")).unsqueeze(0)
        denoised_tensor = torch.from_numpy(denoised[:min_len].astype("float32")).unsqueeze(0)
        print(f"SNR: {compute_snr(clean_tensor, denoised_tensor).item():.3f} dB")
        print(f"SI-SDR: {compute_si_sdr(clean_tensor, denoised_tensor).item():.3f} dB")


if __name__ == "__main__":
    main()
