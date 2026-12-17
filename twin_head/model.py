"""Shared PointNet encoder, conditional MLP decoders and performance surrogate."""

import torch
from torch import nn


class PointNet(nn.Module):
    """Pool over points, feeding the global features back into each local block."""

    def __init__(self):
        super().__init__()
        self.position = nn.Linear(3, 256)
        self.blocks = nn.ModuleList(nn.Linear(256, 128) for _ in range(4))

    def forward(self, points):
        x = self.position(points)
        for i, block in enumerate(self.blocks):
            if i:
                context = x.max(dim=1, keepdim=True).values.expand_as(x)
                x = torch.cat((x, context), dim=-1)
            x = block(x.relu())
        return x.max(dim=1).values


class Encoder(nn.Module):
    def __init__(self, latent_dim):
        super().__init__()
        self.features = PointNet()
        self.mean = nn.Linear(128 + 4, latent_dim)
        self.log_var = nn.Linear(128 + 4, latent_dim)

    def forward(self, points, conditions):
        x = torch.cat((self.features(points), conditions), dim=-1).relu()
        return self.mean(x), self.log_var(x)


class Decoder(nn.Module):
    def __init__(self, latent_dim, points, hidden):
        super().__init__()
        sizes = (latent_dim + 4, *hidden)
        self.layers = nn.ModuleList(nn.Linear(a, b) for a, b in zip(sizes, sizes[1:]))
        self.output = nn.Linear(sizes[-1], points * 3)

    def forward(self, z, conditions):
        x = torch.cat((z, conditions), dim=-1)
        for layer in self.layers:
            x = layer(x).relu()
        return self.output(x).reshape(len(x), -1, 3)


class Surrogate(nn.Module):
    """Estimate L, optionally also eta, given geometry and only (fck, q)."""

    def __init__(self, outputs="span"):
        super().__init__()
        self.indices = {"span": [0], "both": [0, 3]}[outputs]
        self.features = PointNet()
        self.regressor = nn.Sequential(
            nn.Linear(128 + 2, 64), nn.ReLU(), nn.Linear(64, len(self.indices))
        )

    def forward(self, points, conditions):
        return self.regressor(torch.cat((self.features(points), conditions[:, 1:3]), dim=-1))

    def targets(self, conditions):
        return conditions[:, self.indices]


class TwinHeadCVAE(nn.Module):
    def __init__(
        self, points=2048, latent_dim=32, hidden=(256, 512), twin=True, surrogate="both"
    ):
        super().__init__()
        self.latent_dim = latent_dim
        self.encoder = Encoder(latent_dim)
        self.target_decoder = Decoder(latent_dim, points, hidden)
        self.source_decoder = Decoder(latent_dim, points, hidden) if twin else None
        self.surrogate = Surrogate(surrogate) if surrogate != "off" else None

    def decode(self, z, conditions, domain="target"):
        if domain == "source" and self.source_decoder is not None:
            return self.source_decoder(z, conditions)
        if domain not in ("source", "target"):
            raise ValueError(f"Unknown domain {domain!r}")
        return self.target_decoder(z, conditions)

    def forward(self, points, conditions, domain="target", *, sample=True):
        mean, log_var = self.encoder(points, conditions)
        z = mean + torch.randn_like(mean) * (0.5 * log_var).exp() if sample else mean
        return self.decode(z, conditions, domain), mean, log_var

    def generate(self, conditions, refine_steps=0):
        """Sample the target prior and optionally optimize z with the trained surrogate."""
        z = torch.randn(len(conditions), self.latent_dim, device=conditions.device)
        if refine_steps:
            if self.surrogate is None:
                raise ValueError("Latent refinement requires a jointly trained surrogate")
            optimizer = torch.optim.Adam([z.requires_grad_()], lr=0.01)
            targets = self.surrogate.targets(conditions)
            for _ in range(refine_steps):
                prediction = self.surrogate(self.decode(z, conditions), conditions)
                loss = (prediction - targets).square().mean()
                optimizer.zero_grad(set_to_none=True)
                z.grad = torch.autograd.grad(loss, z)[0]
                optimizer.step()
        with torch.no_grad():
            return self.decode(z, conditions)
