import torch
import torch.nn as nn


class ConvLSTMCell(nn.Module):
    def __init__(self, in_channels, hidden_channels, kernel_size=3):
        super().__init__()
        padding = kernel_size // 2
        self.hidden_channels = hidden_channels
        self.conv = nn.Conv2d(
            in_channels + hidden_channels,
            4 * hidden_channels,
            kernel_size=kernel_size,
            padding=padding,
        )

    def forward(self, x, cur_state):
        h_cur, c_cur = cur_state
        combined = torch.cat([x, h_cur], dim=1)
        gates = self.conv(combined)
        cc_i, cc_f, cc_o, cc_g = torch.split(gates, self.hidden_channels, dim=1)

        i = torch.sigmoid(cc_i)
        f = torch.sigmoid(cc_f)
        o = torch.sigmoid(cc_o)
        g = torch.tanh(cc_g)

        c_next = f * c_cur + i * g
        h_next = o * torch.tanh(c_next)
        return h_next, c_next

    def init_hidden(self, batch_size, image_size, device):
        height, width = image_size
        return (
            torch.zeros(batch_size, self.hidden_channels, height, width, device=device),
            torch.zeros(batch_size, self.hidden_channels, height, width, device=device),
        )


class ConvLSTMAutoEncoder(nn.Module):
    def __init__(self, in_channels=3):
        super().__init__()

        self.encoder = nn.Sequential(
            nn.Conv2d(in_channels, 64, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),
        )

        self.convlstm1 = ConvLSTMCell(in_channels=128, hidden_channels=64, kernel_size=3)
        self.convlstm2 = ConvLSTMCell(in_channels=64, hidden_channels=64, kernel_size=3)

        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(64, 64, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.2, inplace=True),
            nn.ConvTranspose2d(64, in_channels, kernel_size=4, stride=2, padding=1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        B, T, C, H, W = x.shape
        device = x.device

        encoded_seq = [self.encoder(x[:, t]) for t in range(T)]
        feat_h, feat_w = encoded_seq[0].shape[2], encoded_seq[0].shape[3]

        h1, c1 = self.convlstm1.init_hidden(B, (feat_h, feat_w), device)
        h2, c2 = self.convlstm2.init_hidden(B, (feat_h, feat_w), device)

        outputs = []
        for t in range(T):
            h1, c1 = self.convlstm1(encoded_seq[t], (h1, c1))
            h2, c2 = self.convlstm2(h1, (h2, c2))
            recon_frame = self.decoder(h2)
            outputs.append(recon_frame)

        return torch.stack(outputs, dim=1)

    @staticmethod
    def compute_anomaly_map(original, reconstructed):
        diff = (original[:, -1] - reconstructed[:, -1]) ** 2
        error_map = diff.mean(dim=1)
        frame_score = error_map.mean(dim=(1, 2))
        return error_map, frame_score


class Simple2DAutoEncoder(nn.Module):
    """Spatial-only 2D AutoEncoder baseline (without temporal ConvLSTM layers)."""

    def __init__(self, in_channels=3):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(in_channels, 64, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(128, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(64, 64, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.2, inplace=True),
            nn.ConvTranspose2d(64, in_channels, kernel_size=4, stride=2, padding=1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        # Supports both (B, T, C, H, W) clips and (B, C, H, W) single frames
        if x.dim() == 5:
            B, T, C, H, W = x.shape
            flat = x.reshape(B * T, C, H, W)
            recon = self.decoder(self.encoder(flat))
            return recon.reshape(B, T, C, H, W)
        return self.decoder(self.encoder(x))

    @staticmethod
    def compute_anomaly_map(original, reconstructed):
        if original.dim() == 5:
            diff = (original[:, -1] - reconstructed[:, -1]) ** 2
        else:
            diff = (original - reconstructed) ** 2
        error_map = diff.mean(dim=1)
        frame_score = error_map.mean(dim=(1, 2))
        return error_map, frame_score

