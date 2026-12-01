import torch
import torch.nn as nn
import torch.nn.functional as F


def deterministic_window_pool(x, indices, batch_size):
    """Mean + max pooling of packets per window, without torch_scatter.

    torch_scatter's CUDA kernels use atomic adds, so float summation order varies
    run to run. Here packets are placed into a padded [B, P_max, D] tensor (unique
    (window, slot) targets -> deterministic) and reduced with ordinary reductions.

    x: [N, D]; indices: [N], non-decreasing (packets of a window are contiguous,
    as produced by the collate fn). Windows with no packets pool to zeros.
    """
    N, D = x.shape
    assert N == 0 or bool((indices[1:] >= indices[:-1]).all()), "indices must be sorted"
    counts = torch.bincount(indices, minlength=batch_size)            # [B]
    starts = torch.cumsum(counts, dim=0) - counts                      # first row per window
    pos = torch.arange(N, device=x.device) - starts[indices]           # slot inside window
    p_max = max(int(counts.max()), 1)

    padded = x.new_zeros(batch_size, p_max, D)
    padded[indices, pos] = x
    valid = torch.zeros(batch_size, p_max, dtype=torch.bool, device=x.device)
    valid[indices, pos] = True

    mean = padded.sum(dim=1) / counts.clamp(min=1).unsqueeze(1).to(x.dtype)
    mx = padded.masked_fill(~valid.unsqueeze(-1), float('-inf')).amax(dim=1)
    mx = torch.where((counts > 0).unsqueeze(1), mx, torch.zeros_like(mx))
    return mean, mx

class SelfAttention(nn.Module):
    """
    Custom single-head attention layer that supports dynamic boolean masking.
    Expects 3D input tensor of shape: [B, L, D]
    """
    def __init__(self, head_size, embd_dim):
        super().__init__()
        self.head_size = head_size
        self.embd_dim = embd_dim
        self.query_embed = nn.Linear(embd_dim, head_size, bias=False)
        self.key_embed = nn.Linear(embd_dim, head_size, bias=False)
        self.value_embed = nn.Linear(embd_dim, head_size, bias=False)
        self.dropout = nn.Dropout(0.2)

    def forward(self, x, attn_mask=None):
        B, L, D = x.shape
        k = self.key_embed(x)  # Shape: [B, L, head_size]
        q = self.query_embed(x)  # Shape: [B, L, head_size]

        # Calculate raw attention scores -> Shape: [B, L, L]
        wei = q @ k.transpose(-2, -1) * (self.head_size ** -0.5)
        
        # Apply the block-diagonal boundary mask
        if attn_mask is not None:
            # Wherever mask is True, values are forced to -inf so softmax zeroes them out
            wei = wei.masked_fill(attn_mask, float('-inf'))
            
        wei = F.softmax(wei, dim=-1)
        wei = self.dropout(wei)

        # Cache attention weights to CPU for later analysis/visualization
        self.wei = wei[0].detach().cpu()

        v = self.value_embed(x)  # Shape: [B, L, head_size]
        out = wei @ v            # Shape: [B, L, head_size]

        return out


class MultiHeadAttention(nn.Module):
    """
    Assembles multiple SelfAttention heads in parallel and projects them 
    back to the embedding dimension.
    """
    def __init__(self, num_heads, head_size, embd_dim):
        super().__init__()
        assert num_heads * head_size == embd_dim, "num_heads * head_size must equal embd_dim!"
        
        self.heads = nn.ModuleList([SelfAttention(head_size, embd_dim) for _ in range(num_heads)])
        self.proj = nn.Linear(embd_dim, embd_dim)
        self.dropout = nn.Dropout(0.2)

    def forward(self, x, attn_mask=None):
        # Pass the block-diagonal mask down to every parallel attention head
        out = torch.cat([h(x, attn_mask=attn_mask) for h in self.heads], dim=-1)
        out = self.dropout(self.proj(out))
        return out


class PacketEncoder(nn.Module):
    """
    Extracts high-level features from individual raw bursts.
    Input Shape: [Total_Packets_In_Batch, 3, Packet_Size]
    Output Shape: [Total_Packets_In_Batch, Hidden_Dim]
    """
    def __init__(self, packet_size=8, hidden_dim=128):
        super().__init__()
        self.feature_extractor = nn.Sequential(
            nn.Conv1d(in_channels=3, out_channels=32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv1d(in_channels=32, out_channels=64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Flatten(),  # Collapses [64, Packet_Size] into a flat vector per packet
            nn.Linear(64 * packet_size, hidden_dim),
            nn.ReLU()
        )

    def forward(self, x):
        return self.feature_extractor(x)


class SparseHARTransformer(nn.Module):
    """
    Complete end-to-end network capable of handling variable packets per window.
    Integrates your custom MultiHeadAttention module and asymmetric scatter pooling.
    """
    def __init__(self, num_classes, packet_size=8, hidden_dim=32, num_heads=4):
        super().__init__()
        self.hidden_dim = hidden_dim
        
        # Calculate individual head size to perfectly match hidden dimension on concat
        head_size = hidden_dim // num_heads
        
        # 1. Packet Embedding Layer
        self.encoder = PacketEncoder(packet_size=packet_size, hidden_dim=hidden_dim)
        
        # 2. Intra-Window Masked Self-Attention
        self.attention = MultiHeadAttention(num_heads=num_heads, head_size=head_size, embd_dim=hidden_dim)
        self.layer_norm = nn.LayerNorm(hidden_dim)
        
        # 3. Final Classification MLP Head
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * 2, 32),
            nn.ReLU(),
            nn.Dropout(p=0.2),
            nn.Linear(32, num_classes)
        )

    def forward(self, collated_packets, collated_indices):
        """
        Parameters
        ----------
        collated_packets: torch.Tensor
            Flat continuous list of packets. Shape: [Total_Packets_In_Batch, Packet_Size, 3]
        collated_indices: torch.Tensor
            1D tracking array mapping each row index to a window ID. Shape: [Total_Packets_In_Batch]
            Example: [0, 0, 0, 1, 2, 2]
        """
        # --- STEP 1: EMBED PACKETS ---
        # Conv1d expects channels middle: [Total_Packets, Channels, Packet_Size]
        x = collated_packets.permute(0, 2, 1)  # Shape: [Total_Packets_In_Batch, 3, Packet_Size]
        embeddings = self.encoder(x)           # Shape: [Total_Packets_In_Batch, 128]
        
        # --- STEP 2: GENERATE BLOCK-DIAGONAL MASK ---
        # Outer comparison creates boundary walls between unmatched window index markers
        # True positions signify illegal cross-window token leakage
        illegal_mask = (collated_indices.unsqueeze(0) != collated_indices.unsqueeze(1))
        
        # --- STEP 3: EXECUTE ATTENTION ---
        # Reshape to pseudo 3D tensor to feed your module format -> [1, Total_Packets_In_Batch, 128]
        embeddings_3d = embeddings.unsqueeze(0)
        
        # The 2D mask auto-broadcasts nicely to fit the attention calculations
        attn_output = self.attention(embeddings_3d, attn_mask=illegal_mask)
        
        # Drop back down to a flat packet array list, add residual connection, and normalize
        attn_output = attn_output.squeeze(0)  # Shape: [Total_Packets_In_Batch, 128]
        x_attended = self.layer_norm(embeddings + attn_output)
        
        # --- STEP 4: ASYNCHRONOUS SCATTER POOLING ---
        # Group variable entries by their true window tracking indexes
        # mean_pooled shape: [True_Batch_Size, 128]
        # (deterministic replacement for scatter_mean / scatter_max)
        batch_size = int(collated_indices.max()) + 1
        mean_pooled, max_pooled = deterministic_window_pool(x_attended, collated_indices, batch_size)
        
        # Combine statistics into a descriptive window profile tensor -> Shape: [True_Batch_Size, 256]
        pooled_features = torch.cat([mean_pooled, max_pooled], dim=1)
        
        # --- STEP 5: PREDICT CLASS LOGITS ---
        # Output shape: [True_Batch_Size, Num_Classes]
        logits = self.classifier(pooled_features)
        
        return logits


# Quick Verification Dummy Check
if __name__ == "__main__":
    # Create mock parameters matching a batch size of 2 windows (Window 0 has 3 packets, Window 1 has 2 packets)
    mock_packets = torch.randn(5, 8, 3) # 5 total packets, length 8, 3 IMU axes
    mock_indices = torch.tensor([0, 0, 0, 1, 1], dtype=torch.long)
    
    # Initialize network for 5 activity classifications
    model = SparseHARTransformer(num_classes=5, packet_size=8, hidden_dim=128)
    
    # Run mock pass
    out = model(mock_packets, mock_indices)
    print("Model forward execution successful!")
    print("Output Logits Shape (Should match true batch size 2):", out.shape)