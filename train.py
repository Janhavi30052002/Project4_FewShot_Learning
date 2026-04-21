import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

from model import SiameseLSTM
from extract_feature import process_pickle
from generate_paired_traj import generate_pairs


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class SiameseDataset(Dataset):
    def __init__(self, X, y):
        self.X = X
        self.y = y

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return (
            torch.tensor(self.X[idx], dtype=torch.float32),
            torch.tensor(self.y[idx], dtype=torch.float32),
        )


def train_model():
    train_processed = process_pickle("train_data.pkl")

    X_train, y_train = generate_pairs(train_processed, 20000)

    train_loader = DataLoader(
        SiameseDataset(X_train, y_train),
        batch_size=64,
        shuffle=True,
    )

    model = SiameseLSTM().to(device)

    criterion = nn.BCEWithLogitsLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=0.0003
    )

    for epoch in range(10):
        model.train()

        total = 0
        correct = 0
        epoch_loss = 0

        for X, y in tqdm(train_loader):
            X = X.to(device)
            y = y.to(device)

            optimizer.zero_grad()

            out = model(X)

            loss = criterion(out, y)

            loss.backward()
            optimizer.step()

            preds = (torch.sigmoid(out) > 0.5).float()

            correct += (preds == y).sum().item()
            total += y.size(0)

            epoch_loss += loss.item()

        acc = correct / total

        print(
            f"Epoch {epoch+1}, "
            f"Loss={epoch_loss:.4f}, "
            f"Train Acc={acc:.4f}"
        )

    torch.save(model.state_dict(), "best_model.pt")
