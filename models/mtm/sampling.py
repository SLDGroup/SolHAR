import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence
from einops import rearrange, reduce, repeat
from einops.layers.torch import Reduce, Rearrange
from timm.layers import DropPath

EPS = 1e-7


def expand(x, x_mask, idx_b, idx_t, idx_c):
    bsz, num_t, num_c, d_model = x.shape
    t_max = idx_t.max().item() + 1
    size = (bsz, t_max, num_c, d_model)
    idx_b = idx_b[:, :num_t, :]
    idx_c = idx_c[:, :num_t, :]
    indices = torch.stack([idx_b[~x_mask], idx_t[~x_mask], idx_c[~x_mask]])
    x = torch.sparse_coo_tensor(indices, x[~x_mask], size).to_dense()
    x_mask = torch.sparse_coo_tensor(indices, x.new_ones((indices.shape[1],)),
                                     size[:-1]).to_dense()
    x_mask = ~(x_mask.to(torch.bool))
    return x, x_mask


def shrink_t(x, x_mask, x_t, ratio):
    _, _, num_c, d_model = x.shape
    new_ts = []
    for timestamps in x_t // ratio:
        new_ts.append(torch.unique_consecutive(timestamps[timestamps >= 0]))
    new_t = pad_sequence(new_ts, batch_first=True, padding_value=-1)  # b t
    padding_mask = new_t < 0  # b t
    idx_t = torch.where(padding_mask, 0, new_t).long()
    x = torch.gather(x, 1, repeat(idx_t, "b t -> b t c d", c=num_c, d=d_model))
    x.masked_fill_(padding_mask[..., None, None], 0)
    x_mask = torch.gather(x_mask, 1, repeat(idx_t, "b t -> b t c", c=num_c))
    x_mask = x_mask.masked_fill(padding_mask[:, :, None], True)
    return x, x_mask, new_t


class Downsample(nn.Module):

    def __init__(self, d_model, ratio, mode):
        super().__init__()
        self.mode = mode
        self.ratio = ratio
        if self.mode == 'concat':
            self.lin = nn.Linear(d_model * 2, d_model)

    def forward(self, x, x_mask, idx_b, idx_t, idx_c, imp):

        x, x_mask = expand(x, x_mask, idx_b, idx_t, idx_c)

        num_t = x_mask.shape[1]
        res = num_t % self.ratio
        padding = 0 if res == 0 else self.ratio - res
        x = F.pad(x, (0, 0, 0, 0, 0, padding), 'constant', 0)
        x_mask = F.pad(x_mask, (0, 0, 0, padding), 'constant', True)

        x = rearrange(x, "b (t r) c d -> b t r c d", r=self.ratio)
        x_mask = rearrange(x_mask, "b (t r) c -> b t r c", r=self.ratio)

        if self.mode == 'max':
            x = x.masked_fill(x_mask[..., None], float("-inf")).max(dim=2).values
            x = x.nan_to_num(0, 0, 0)
        elif self.mode == 'avg':
            x_sum = x.masked_fill(x_mask[..., None], 0.).sum(dim=2)
            div = (~x_mask).sum(dim=2).unsqueeze(-1) + EPS
            x = x_sum / div
        elif self.mode == 'concat':
            x_max = x.masked_fill(x_mask[..., None], float("-inf")).max(dim=2).values
            x_max = x_max.nan_to_num(0, 0, 0)
            x_sum = x.masked_fill(x_mask[..., None], 0.).sum(dim=2)
            div = (~x_mask).sum(dim=2).unsqueeze(-1) + EPS
            x_avg = x_sum / div
            x = self.lin(torch.cat([x_max, x_avg], dim=-1))
        else:
            raise ValueError(self.mode)

        x_mask = x_mask.all(dim=2)

        x, x_mask, new_t = shrink_t(x, x_mask, idx_t[:, :, 0], self.ratio)
        idx_t = repeat(new_t, 'b t -> b t c', c=idx_t.shape[-1])

        return x, x_mask, idx_t


class DownsampleLayer(nn.Module):

    def __init__(self, d_model, ratio, mode):
        super().__init__()
        self.mode = mode
        self.ratio = ratio
        if self.mode in ['max', 'avg', 'concat']:
            self.down = Downsample(d_model, ratio, mode)
        elif self.mode in ['mlp', 'attn']:
            self.down = ImpDownsample(d_model, ratio, mode)
        else:
            self.down = None

    def forward(self, x, x_mask, idx_b, idx_t, idx_c, imp):
        if self.down is not None:
            x, x_mask, idx_t = self.down(x, x_mask, idx_b, idx_t, idx_c, imp)
        return x, x_mask, idx_t
