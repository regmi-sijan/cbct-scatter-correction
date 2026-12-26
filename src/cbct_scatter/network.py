"""Small neural network that predicts the scatter from the measured signal (Stage 5).

Idea: deep scatter estimation, Maier et al. (2019), doi:10.1002/mp.13274, and the network of
Nomura et al. (2019), doi:10.1002/mp.13583, trained on simulated scatter. The type of network
is a U-Net, Ronneberger et al. (2015), doi:10.1007/978-3-319-24574-4_28. This one is much smaller
and works on 1 cm pixels, because scatter is smooth. The logarithm of the signal is the input,
because log-type input worked best for Maier et al. Size, training loss and settings are our own choice.
"""
import numpy as np
import torch
from torch import nn

LARGEST_SCATTER_FRACTION = 0.9  # the same limit as for the simple corrections


def block(inside, outside):
    return nn.Sequential(nn.Conv2d(inside, outside, 3, padding=1), nn.GroupNorm(4, outside), nn.ReLU(),
                         nn.Conv2d(outside, outside, 3, padding=1), nn.GroupNorm(4, outside), nn.ReLU())


class SmallUNet(nn.Module):
    """Input: measured signal, divided by the open beam, (batch, v, u). Output: scatter, same units and shape."""

    def __init__(self, width=16):
        super().__init__()
        self.down1, self.down2, self.bottom = block(1, width), block(width, 2 * width), block(2 * width, 4 * width)
        self.up2, self.up1 = block(6 * width, 2 * width), block(3 * width, width)
        self.last, self.pool = nn.Conv2d(width, 1, 1), nn.AvgPool2d(2)
        self.grow = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)

    def forward(self, measured):
        x = -torch.log(measured.clamp(min=1e-4)).unsqueeze(1) / 4.0
        x = nn.functional.pad(x, (0, 0, 1, 1), mode="replicate")  # 30 rows become 32
        a = self.down1(x)
        b = self.down2(self.pool(a))
        y = self.grow(self.bottom(self.pool(b)))
        y = self.grow(self.up2(torch.cat([y, b], 1)))
        y = self.last(self.up1(torch.cat([y, a], 1)))
        return 0.01 * nn.functional.softplus(y[:, 0, 1:-1])  # never negative, about 1% of the open beam


def line_error(estimate, measured, primary):
    """The same error as in corrections.line_error: what goes into the image."""
    removed = torch.minimum(estimate, LARGEST_SCATTER_FRACTION * measured)
    return -torch.log((measured - removed) / primary)


def train(training, validation, noise, seed, epochs=150, batch=32, rate=2e-3, report=None):
    """training, validation: (primary, scatter) arrays of shape (view, v, u).

    noise(signal, rng) adds quantum noise; every pass over the data gets new noise. Views are
    flipped at random, left-right and up-down. The weights with the smallest validation error
    are kept. Returns the network and its history.
    """
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    tensor = lambda x: torch.as_tensor(np.array(x, np.float32))  # noqa: E731
    primary, scatter = (np.asarray(x, np.float32) for x in training)
    check_primary, check_scatter = (np.asarray(x, np.float32) for x in validation)
    check_measured = tensor(noise(check_primary + check_scatter, np.random.default_rng(0)))
    check_primary = tensor(check_primary)
    net = SmallUNet()
    optimiser = torch.optim.Adam(net.parameters(), lr=rate)
    steps = int(np.ceil(len(primary) / batch))
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimiser, rate, epochs=epochs, steps_per_epoch=steps)
    history, best, kept = [], np.inf, None
    for epoch in range(epochs):
        net.train()
        measured, total = noise(primary + scatter, rng), 0.0
        order = rng.permutation(len(primary))
        for part in np.array_split(order, steps):
            m, p = measured[part], primary[part]
            if rng.random() < 0.5:
                m, p = m[..., ::-1], p[..., ::-1]
            if rng.random() < 0.5:
                m, p = m[:, ::-1], p[:, ::-1]
            m, p = tensor(m), tensor(p)
            loss = (line_error(net(m), m, p) ** 2).mean()
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
            schedule.step()
            total += float(loss.detach()) * len(part)
        net.eval()
        with torch.no_grad():
            error = float(torch.sqrt((line_error(net(check_measured), check_measured, check_primary) ** 2).mean()))
        history.append([float(np.sqrt(total / len(primary))), error])
        if error < best:
            best, kept = error, {k: v.clone() for k, v in net.state_dict().items()}
        if report and (epoch + 1) % 25 == 0:
            report(f"seed {seed}, pass {epoch + 1}: training {history[-1][0]:.4f}, validation {error:.4f}, best {best:.4f}")
    net.load_state_dict(kept)
    return net, history


def predict(net, measured):
    net.eval()
    with torch.no_grad():
        parts = [net(torch.as_tensor(np.array(part, np.float32))) for part in np.array_split(measured, max(1, len(measured) // 64))]
    return torch.cat(parts).numpy().astype(float)
