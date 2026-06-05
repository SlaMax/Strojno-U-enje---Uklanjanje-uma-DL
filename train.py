import argparse
from pathlib import Path
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from data import VoiceBankDemandDataset
from models import ResidualDenoiser, SimpleConvDenoiser
from utils import waveform_to_spectrogram


def build_model(name: str, device: torch.device):
    if name == "residual":
        model = ResidualDenoiser()
    elif name == "unet":
        model = SimpleConvDenoiser()
    else:
        raise ValueError(f"Unsupported model: {name}")
    return model.to(device)


def parse_args():
    parser = argparse.ArgumentParser(description="Train an audio denoising model")
    parser.add_argument("--data-root", required=True, help="Path to VoiceBank-DEMAND dataset root")
    parser.add_argument("--model", default="residual", choices=["residual", "unet"], help="Model architecture")
    parser.add_argument("--epochs", type=int, default=30, help="Number of epochs")
    parser.add_argument("--batch-size", type=int, default=8, help="Batch size")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate")
    parser.add_argument("--checkpoint", default="best_checkpoint.pth", help="Checkpoint filename")
    parser.add_argument("--sample-rate", type=int, default=16000, help="Sample rate")
    parser.add_argument("--segment-seconds", type=float, default=4.0, help="Segment length in seconds")
    parser.add_argument("--num-workers", type=int, default=0, help="Dataloader num workers")
    return parser.parse_args()


def train_epoch(model, loader, optimizer, criterion, device, config):
    model.train()
    total_loss = 0.0
    for noisy, clean in tqdm(loader, desc="Train", leave=False):
        noisy = noisy.to(device)
        clean = clean.to(device)
        noisy_spec = waveform_to_spectrogram(noisy, n_fft=config["n_fft"], hop_length=config["hop_length"], win_length=config["win_length"])
        clean_spec = waveform_to_spectrogram(clean, n_fft=config["n_fft"], hop_length=config["hop_length"], win_length=config["win_length"])

        noisy_mag = noisy_spec.abs()
        clean_mag = clean_spec.abs()
        
        min_t = min(noisy_mag.shape[-1], clean_mag.shape[-1])
        noisy_mag = noisy_mag[..., :min_t]
        clean_mag = clean_mag[..., :min_t]
        
        noisy_mag = noisy_mag.unsqueeze(1)
        clean_mag = clean_mag.unsqueeze(1)

        output = model(noisy_mag)
        loss = criterion(output * noisy_mag, clean_mag)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * noisy.size(0)

    return total_loss / len(loader.dataset)


def validate_epoch(model, loader, criterion, device, config):
    model.eval()
    total_loss = 0.0
    with torch.no_grad():
        for noisy, clean in tqdm(loader, desc="Valid", leave=False):
            noisy = noisy.to(device)
            clean = clean.to(device)
            noisy_spec = waveform_to_spectrogram(noisy, n_fft=config["n_fft"], hop_length=config["hop_length"], win_length=config["win_length"])
            clean_spec = waveform_to_spectrogram(clean, n_fft=config["n_fft"], hop_length=config["hop_length"], win_length=config["win_length"])

            noisy_mag = noisy_spec.abs().unsqueeze(1)
            clean_mag = clean_spec.abs().unsqueeze(1)
            
            min_t = min(noisy_mag.shape[-1], clean_mag.shape[-1])
            noisy_mag = noisy_mag[..., :min_t]
            clean_mag = clean_mag[..., :min_t]
            
            output = model(noisy_mag)
            loss = criterion(output * noisy_mag, clean_mag)
            total_loss += loss.item() * noisy.size(0)
    return total_loss / len(loader.dataset)


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    config = {
        "n_fft": 512,
        "hop_length": 128,
        "win_length": 512,
    }

    dataset = VoiceBankDemandDataset(args.data_root, subset="train", sample_rate=args.sample_rate, segment_seconds=args.segment_seconds)
    val_dataset = VoiceBankDemandDataset(args.data_root, subset="test", sample_rate=args.sample_rate, segment_seconds=args.segment_seconds)

    train_loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True)

    model = build_model(args.model, device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", patience=3, factor=0.5, verbose=True)
    criterion = nn.MSELoss()

    best_val = float("inf")
    checkpoint_path = Path(args.checkpoint)

    for epoch in range(1, args.epochs + 1):
        train_loss = train_epoch(model, train_loader, optimizer, criterion, device, config)
        val_loss = validate_epoch(model, val_loader, criterion, device, config)
        scheduler.step(val_loss)

        print(f"Epoch {epoch:02d}: train_loss={train_loss:.6f}, val_loss={val_loss:.6f}")

        if val_loss < best_val:
            best_val = val_loss
            torch.save({
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "epoch": epoch,
                "val_loss": val_loss,
                "config": config,
                "model": args.model,
            }, checkpoint_path)
            print(f"Saved best checkpoint to {checkpoint_path}")

    print("Training finished.")


if __name__ == "__main__":
    main()
