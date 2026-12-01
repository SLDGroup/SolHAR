'''
Wrapper modules that let the sparse / asynchronous HAR architectures
(SparseFormer, Warpformer, MTM) consume EITHER:

  * their native sparse batches (dict / padded tensor from the sparse collate fns), OR
  * plain dense windows of shape [B, W, 12] from SolHARDataset
    (channel order: left_wrist xyz, right_wrist xyz, left_leg xyz, right_leg xyz)

Dense windows are re-expressed as a "fully observed" sparse stream, so the
underlying model code is untouched and the weights are shared between modes.
The input type decides the path, so a model trained on dense data can also be
evaluated on the emulated / real batteryless loaders.
'''

import torch
import torch.nn as nn

NUM_SENSORS = 4
AXES = 3


class SparseTransformerModel(nn.Module):
    """ Wrapper for SparseHARTransformer.

        sparse input : dict {'packets': [N, ps, 3], 'indices': [N]}
        dense input  : tensor [B, W, 12]  -> every sensor is cut into back-to-back
                       packets of `packet_size` samples (all arrive, none missing).
                       If W is not divisible by packet_size, the OLDEST W % packet_size
                       samples are dropped so the most recent data is kept.
	"""
    def __init__(self, transformer_model, device, packet_size=8):
        super().__init__()
        self.transformer_model = transformer_model
        self.device = device
        self.packet_size = packet_size

    def forward(self, x):
        if isinstance(x, dict):
            return self.transformer_model(x['packets'].to(self.device),
                                          x['indices'].to(self.device))
        return self._forward_dense(x.to(self.device))

    def _forward_dense(self, x):
        # Mathematically identical to the block-diagonal-masked flat path, but
        # batched as [B, 4*P, D] so no (B*4*P)^2 mask is ever materialised
        # (the flat path would need ~1-4 GB per attention head for dense windows).
        m, ps = self.transformer_model, self.packet_size
        B, W, C = x.shape
        P = W // ps
        assert P > 0 and C == NUM_SENSORS * AXES, f"unexpected dense shape {tuple(x.shape)}"

        x = x[:, W - P * ps:, :]
        x = x.reshape(B, P, ps, NUM_SENSORS, AXES).permute(0, 3, 1, 2, 4)  # B,S,P,ps,3
        packets = x.reshape(B * NUM_SENSORS * P, ps, AXES)

        emb = m.encoder(packets.permute(0, 2, 1))          # [B*S*P, D]
        emb = emb.view(B, NUM_SENSORS * P, -1)             # [B, S*P, D]
        att = m.attention(emb)                             # no mask: all packets belong to the window
        att = m.layer_norm(emb + att)

        pooled = torch.cat([att.mean(dim=1), att.amax(dim=1)], dim=1)
        return m.classifier(pooled)


class WarpformerModel(nn.Module):
    """ Wrapper for Warpformer.

        sparse input : [B, L, 25] = 12 values | 12 masks | 1 timestamp (seconds)
        dense input  : [B, W, 12] -> all masks = 1, timestamps = (1..W)/fs
                       (the last sample sits at W/fs seconds, which equals
                       aggregation_window when W = aggregation_window * fs,
                       matching collate_warpformer). Any W works.
	"""
    def __init__(self, encoder, classifier, device, sample_frequency=25, num_classes=9):
        super().__init__()
        self.encoder = encoder
        self.classifier = classifier
        self.device = device
        self.fs = float(sample_frequency)
        self.num_classes = num_classes

    def _dense_to_warpformer(self, x, num_types):
        B, W, _ = x.shape
        t = torch.arange(1, W + 1, device=x.device, dtype=x.dtype) / self.fs
        t = t.view(1, W, 1).expand(B, W, 1)
        return torch.cat([x, torch.ones_like(x), t], dim=-1)   # [B, W, 25]

    def forward(self, x, num_types=12):
        x = x.to(self.device)
        if x.shape[-1] == num_types:                    # dense window
            x = self._dense_to_warpformer(x, num_types)
        padded_batch = x
        device = padded_batch.device

        event_value = padded_batch[:, :, :num_types]
        non_pad_mask = padded_batch[:, :, num_types:2 * num_types]
        event_time = padded_batch[:, :, 2 * num_types]

        B, L, K = non_pad_mask.shape
        t_expanded = event_time.unsqueeze(-1).expand(B, L, K)

        masked_t = torch.where(non_pad_mask == 1, t_expanded, torch.tensor(-1e9, device=device))
        filled_t, _ = torch.cummax(masked_t, dim=1)
        filled_t = torch.where(filled_t == -1e9, t_expanded, filled_t)

        tau = filled_t.clone()
        tau[:, 1:, :] = filled_t[:, 1:, :] - filled_t[:, :-1, :]
        tau = tau * non_pad_mask

        embeddings = self.encoder(event_time, event_value, non_pad_mask, tau=tau)
        predictions = self.classifier(embeddings)
        return predictions.view(-1, self.num_classes)


class MTMModel(nn.Module):
    """ Wrapper for MTM.

        sparse input : dict {'padded','mask','t','static'} from collate_mtm
        dense input  : tensor [B, W, 12] -> mask all False (= observed), integer
                       time steps t = t_end-W+1 .. t_end with t_end = W + packet_size.
                       This mirrors collate_mtm, where the newest sample sits at
                       (aggregation_window + packet_len/fs) * fs = W + packet_len
                       when W = aggregation_window * fs. Works for any W.
	"""
    def __init__(self, transformer_model, device, packet_size=8):
        super().__init__()
        self.transformer_model = transformer_model
        self.device = device
        self.packet_size = packet_size

    def forward(self, x):
        if isinstance(x, dict):
            padded_x = x['padded'].to(self.device)
            padded_mask = x['mask'].to(self.device)
            padded_t = x['t'].to(self.device)
            x_static = x['static'].to(self.device)
        else:
            padded_x = x.to(self.device)
            B, W, C = padded_x.shape
            padded_mask = torch.zeros(B, W, C, dtype=torch.bool, device=self.device)
            t_end = W + self.packet_size            # derived from the window, not hard-coded
            padded_t = torch.arange(W, device=self.device) + (t_end - (W - 1))
            padded_t = padded_t.unsqueeze(0).expand(B, W).contiguous().long()
            x_static = torch.zeros(B, 0, dtype=padded_x.dtype, device=self.device)
        return self.transformer_model(padded_x, padded_mask, padded_t, x_static)