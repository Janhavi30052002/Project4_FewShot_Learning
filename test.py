import torch
from torch.utils.data import DataLoader
from train import SiameseDataset
from model import SiameseLSTM
from extract_feature import process_pickle
from generate_paired_traj import generate_pairs

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def test_model():
    val_processed = process_pickle("validation_data.pkl")

    X_test, y_test = generate_pairs(val_processed, 10000)

    test_loader = DataLoader(
        SiameseDataset(X_test, y_test),
        batch_size=64
    )

    model = SiameseLSTM().to(device)
    model.load_state_dict(
        torch.load("best_model.pt", map_location=device)
    )

    model.eval()

    correct = 0
    total = 0

    with torch.no_grad():
        for X, y in test_loader:
            X, y = X.to(device), y.to(device)

            out = model(X)

            preds = (torch.sigmoid(out) > 0.5).float()

            correct += (preds == y).sum().item()
            total += y.size(0)

    acc = correct / total

    print(f"Accuracy={acc:.4f}")
