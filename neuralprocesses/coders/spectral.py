from functools import __all__, partial

from neuralprocesses.torch import nn
from neuralprocesses.util import register_module
import torch
import numpy as np
import torch.nn.functional as F

__all__ = ["SpectralConv"]

# Reference:
# https://github.com/peiman-m/SpecConvCNP/blob/main/modules.py

class BatchLinear(nn.Linear):
    def __init__(
        self,
        in_features,
        out_features,
        bias=True
        ):
        super(BatchLinear, self).__init__(
            in_features=in_features,
            out_features=out_features,
            bias=bias
            )
        nn.init.xavier_normal_(self.weight, gain=1)
        if bias:
            nn.init.constant_(self.bias, 0.0)

    def forward(self, x):
        num_functions, num_inputs = x.shape[0], x.shape[1]
        x = x.reshape(num_functions * num_inputs, self.in_features)
        out = super(BatchLinear, self).forward(x)
        return out.reshape(num_functions, num_inputs, self.out_features)


class AffineNd(nn.Module):
    def __init__(self, dim, in_channels, out_channels):
        super().__init__()
        self.dim = dim

        conv_map = {
            1: nn.Conv1d,
            2: nn.Conv2d,
            3: nn.Conv3d,
        }
        self.conv = conv_map[dim](in_channels, out_channels, 1)

        self.mode = {
            1: "linear",
            2: "bilinear",
            3: "trilinear",
        }[dim]

    def forward(self, x, out_size=None):
        if out_size is None:
            out_size = x.shape[-self.dim:]

        h = self.conv(x)

        return F.interpolate(
            h,
            size=out_size,
            mode=self.mode,
            align_corners=True,
        )    
    
class FourierBlockNd(nn.Module):
    def __init__(self, dim, in_channels, out_channels, modes, activation=nn.ReLU()):
        super().__init__()
        self.activation = activation
        self.sconv = SpectralConvNd(dim, in_channels, out_channels, modes)
        self.skip_path = AffineNd(dim, in_channels, out_channels)

    def forward(self, x, out_size=None):
        h1 = self.sconv(x)
        h2 = self.skip_path(x, out_size)
        return self.activation(h1 + h2)

@register_module
class SpectralConvNd(nn.Module):
    def __init__(
        self,
        dim: int,
        in_channels: int,
        out_channels: int,
        modes: int = 32,
    ):
        """N-dimensional spectral convolution layer.

        Args:
            dim (int): Number of spatial dimensions.
            in_channels (int): Number of input channels.
            out_channels (int): Number of output channels.
            modes (int): Number of Fourier modes retained per transformed dimension.
        """
        super().__init__()
        if dim < 1:
            raise ValueError(f"`dim` must be at least 1, got {dim}.")

        self.dim = dim
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.modes = modes

        self.scale = 1 / max(1, in_channels * out_channels)
        weight_shape = (in_channels, out_channels) + (modes,) * dim
        self.weights = torch.nn.Parameter(
            self.scale * torch.randn(*weight_shape, dtype=torch.cfloat)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply spectral convolution to `x`.

        Expects input shape `(batch, channels, *spatial)` where
        `len(spatial) == self.dim`.
        """
        fft_dims = tuple(range(-self.dim, 0))
        x_ft = torch.fft.rfftn(x, dim=fft_dims)

        out_ft = torch.zeros(
            x.shape[0],
            self.out_channels,
            *x_ft.shape[2:],
            dtype=torch.cfloat,
            device=x.device,
        )

        # Slice low frequencies for each spatial axis.
        #slices = [slice(None), slice(None)] + [slice(0, self.modes)] * self.dim
        spatial_slices = tuple(slice(0, min(self.modes, n)) for n in x_ft.shape[2:])
        slices = (slice(None), slice(None)) + spatial_slices
        x_slice = x_ft[tuple(slices)]

        out_ft[tuple(slices)] = torch.einsum(
            "bi...,io...->bo...", x_slice, self.weights
        )

        out = torch.fft.irfftn(out_ft, s=x.shape[-self.dim :], dim=fft_dims)
        return out
    
class UNO_Nd(nn.Module):
    def __init__(self, dim, in_channels=16, out_channels=16):
        super().__init__()
        self.dim = dim

        self.activation = nn.GELU()

        self.fc1 = BatchLinear(in_channels + dim, 32)
        self.fc2 = BatchLinear(32, 64)

        self.l1 = FourierBlockNd(dim, 64, 64, 32)
        self.l2 = FourierBlockNd(dim, 64, 128, 32)
        self.l3 = FourierBlockNd(dim, 128, 256, 32)
        self.l4 = FourierBlockNd(dim, 256, 128, 32)
        self.l5 = FourierBlockNd(dim, 128 + 64, 64, 32)

        self.fc3 = BatchLinear(2 * 64, 32)
        self.fc4 = BatchLinear(32, out_channels)

    def forward(self, x, grid):
        # x: (B, N, C)
        # grid: (B, N, dim)

        h = torch.cat((x, grid), dim=-1)
        h = self.activation(self.fc1(h))
        h = self.activation(self.fc2(h))

        # reshape to spatial grid
        # assume grid is structured → infer spatial dims
        spatial_shape = infer_spatial_shape(grid)  # you must define this

        h = h.permute(0, 2, 1).view(x.shape[0], 64, *spatial_shape)

        d = spatial_shape

        h1 = self.activation(self.l1(h, tuple(s // 2 for s in d)))
        h2 = self.activation(self.l2(h1, tuple(s // 4 for s in d)))
        h3 = self.activation(self.l3(h2, tuple(s // 4 for s in d)))
        h4 = self.activation(self.l4(h3, tuple(s // 2 for s in d)))

        h4 = torch.cat((h4, h1), dim=1)
        h5 = self.activation(self.l5(h4, d))
        h5 = torch.cat((h5, h), dim=1)

        # flatten back
        h5, spatial = flatten_spatial(h5)

        h = self.activation(self.fc3(h5))
        out = self.fc4(h)

        return out
    
class ConvDeepSet(nn.Module):
    def __init__(
        self,
        in_channels,
        out_channels,
        init_length_scale,
        normalize
        ):
        super(ConvDeepSet, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.hidden_channels = 2 * in_channels if normalize else in_channels
        self.normalize = normalize
        self.sigma = nn.Parameter(
            np.log(init_length_scale) * torch.ones(self.hidden_channels),
            requires_grad=True)
        self.fc = BatchLinear(self.hidden_channels, out_channels)
        self.sigma_fn = torch.exp

    def rbf(self, dists):
        scales = self.sigma_fn(self.sigma)[None, None, None, :]
        a, b, c = dists.shape
        return torch.exp(-0.5 * dists.view(a, b, c, -1) / scales ** 2)

    def forward(self, x, y, t):
        batch_size = x.shape[0]
        n_in = x.shape[1]

        dists = compute_dists(x, t)
        wt = self.rbf(dists)

        if self.normalize:
            density = torch.ones((batch_size, n_in, self.in_channels), device=x.device)
            y_out = torch.cat([density, y], dim=2)
        else:
            y_out = y

        y_out = y_out.unsqueeze(2) * wt
        y_out = y_out.sum(1)

        if self.normalize:
            density, conv = y_out.split(self.in_channels, dim=-1)
            normalized_conv = conv / (density + 1e-8)
            y_out = torch.cat((density, normalized_conv), dim=-1)

        y_out = self.fc(y_out)
        return y_out

# helpers
def flatten_spatial(x):
    b, c = x.shape[:2]
    spatial = x.shape[2:]
    return x.view(b, c, -1).permute(0, 2, 1), spatial


def unflatten_spatial(x, spatial):
    b, n, c = x.shape
    return x.permute(0, 2, 1).view(b, c, *spatial)

def compute_dists(x, t):
    return (x[:, :, None, :] - t[:, None, :, :]) ** 2