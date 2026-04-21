import torch
import torch.nn as nn


class SiameseLSTM(nn.Module):
    def __init__(self, input_dim=6, hidden_dim=128):
        super().__init__()

        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=0.3
        )

        self.fc = nn.Sequential(
            nn.Linear(hidden_dim * 2, 256),
            nn.ReLU(),
            nn.Dropout(0.3),

            nn.Linear(256, 64),
            nn.ReLU(),
            nn.Dropout(0.2),

            nn.Linear(64, 1)
        )

    def encode(self, x):
        out, _ = self.lstm(x)

        mean_pool = torch.mean(out, dim=1)
        max_pool, _ = torch.max(out, dim=1)

        return mean_pool + max_pool

    def forward(self, x):
        x1 = x[:, 0]
        x2 = x[:, 1]

        e1 = self.encode(x1)
        e2 = self.encode(x2)

        diff = torch.abs(e1 - e2)

        return self.fc(diff).squeeze(1)
