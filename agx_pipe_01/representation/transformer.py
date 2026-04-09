import torch
import torch.nn as nn
import math

class Time2Vec(nn.Module):
    """
    Continuous time representation for Time-Series Transformer.
    Inspired by 'Time2Vec: Learning a Vector Representation of Time'
    """
    def __init__(self, time_dim: int):
        super().__init__()
        self.time_dim = time_dim
        
        # Keep dim even for sin/cos pairs if we wanted, but Time2Vec uses
        # 1 linear term and dim-1 periodic terms.
        self.w0 = nn.Parameter(torch.randn(1, 1) * 0.02)
        self.b0 = nn.Parameter(torch.randn(1, 1) * 0.02)
        
        self.w_p = nn.Parameter(torch.randn(1, time_dim - 1) * 0.02)
        self.b_p = nn.Parameter(torch.randn(1, time_dim - 1) * 0.02)
        
    def forward(self, t: torch.Tensor) -> torch.Tensor:
        """
        Args:
            t: (batch, seq_len, 1) or (batch, seq_len)
        Returns:
            (batch, seq_len, time_dim)
        """
        if t.dim() == 2:
            t = t.unsqueeze(-1)
            
        # Scale time heavily to prevent gradient explosion from massive MJD spans
        t_scaled = t / 3650.0  # roughly decades
            
        v0 = t_scaled * self.w0 + self.b0
        v_p = torch.sin(t_scaled * self.w_p + self.b_p)
        
        return torch.cat([v0, v_p], dim=-1)

class TransformerAutoencoder(nn.Module):
    """
    Transformer-based autoencoder for sparse, irregular time series.
    Uses continuous time-step embedding and attention masking.
    """
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 64,
        latent_dim: int = 20,
        num_heads: int = 4,
        num_layers: int = 2,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.latent_dim = latent_dim
        
        # Embeddings
        self.feature_proj = nn.Linear(input_dim, hidden_dim // 2)
        self.time_embed = Time2Vec(time_dim=hidden_dim // 2)
        
        # Transformer Encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        # CLS token acting as latent summary
        self.cls_token = nn.Parameter(torch.randn(1, 1, hidden_dim) * 0.02)
        
        # Projection to mean and logvar for VAE (or just bottleneck if regular AE)
        # We'll use a standard bottleneck here.
        self.to_latent = nn.Linear(hidden_dim, latent_dim)
        
        # Decoder (from latent back to sequence)
        # Simple feedforward decoder for reconstruction
        self.decoder_latent_proj = nn.Linear(latent_dim, hidden_dim)
        
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            batch_first=True,
            norm_first=True,
        )
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers=num_layers)
        
        self.output_proj = nn.Linear(hidden_dim, input_dim)
        
    def forward(self, x: torch.Tensor, mjds: torch.Tensor, mask: torch.Tensor = None):
        """
        Args:
            x: (batch, seq_len, input_dim) features
            mjds: (batch, seq_len) observation times
            mask: (batch, seq_len) boolean mask where True = VALID epoch
        """
        batch_size, seq_len, _ = x.size()
        
        # Normalize time (start at 0 for each sequence)
        # Note: if masks exist, we might want to offset MJD based on the first valid MJD.
        if mask is not None:
            # Need to get the first valid MJD per sequence
            # (batch_size, 1)
            first_valid_mjd = torch.zeros(batch_size, 1, device=x.device)
            for i in range(batch_size):
                valid_idx = torch.nonzero(mask[i]).flatten()
                if len(valid_idx) > 0:
                    first_valid_mjd[i] = mjds[i, valid_idx[0]]
            t = mjds - first_valid_mjd
        else:
            t = mjds - mjds[:, 0:1]
            
        # Extra safety pad for NaNs
        t = torch.nan_to_num(t, nan=0.0)
            
        t_embed = self.time_embed(t) # (batch, seq_len, hidden_dim/2)
        f_embed = self.feature_proj(x) # (batch, seq_len, hidden_dim/2)
        
        # Combine feature and time embeddings
        seq_embed = torch.cat([f_embed, t_embed], dim=-1) # (batch, seq_len, hidden_dim)
        
        # Prepend CLS token
        cls_tokens = self.cls_token.expand(batch_size, -1, -1)
        # (batch, seq_len + 1, hidden_dim)
        embed = torch.cat([cls_tokens, seq_embed], dim=1)
        
        # Attention Mask
        # PyTorch Transformer padding mask expects True for elements that should be IGNORED
        # Our `mask` has True for VALID epochs, so we invert it.
        if mask is not None:
            # (batch, seq_len) -> (batch, seq_len + 1) where CLS stands at index 0 and is valid
            pad_mask = ~mask # True means padding
            cls_mask = torch.zeros(batch_size, 1, dtype=torch.bool, device=mask.device)
            enc_pad_mask = torch.cat([cls_mask, pad_mask], dim=1)
        else:
            enc_pad_mask = None
            
        # Encode
        enc_out = self.encoder(embed, src_key_padding_mask=enc_pad_mask)
        
        # Extract latent vector from CLS token
        cls_out = enc_out[:, 0, :]
        z = self.to_latent(cls_out) # (batch, latent_dim)
        
        # Decode
        # Unroll latent vector to match sequence length
        z_proj = self.decoder_latent_proj(z).unsqueeze(1) # (batch, 1, hidden_dim)
        # Target for decoder is the time-embedded sequence (acting as queries)
        tgt = t_embed # (batch, seq_len, hidden_dim/2)
        # Pad tgt to hidden dim size
        tgt = torch.cat([tgt, torch.zeros_like(tgt, device=tgt.device)], dim=-1)
        
        # We use standard pad_mask for the memory (encoder out). 
        # But we actually want to decode at the sequence length. 
        # Wait, the decoder memory is `enc_out`.
        dec_out = self.decoder(
            tgt=tgt,
            memory=enc_out,
            memory_key_padding_mask=enc_pad_mask
        )
        
        reconstruction = self.output_proj(dec_out)
        
        return z, reconstruction

    def encode(self, x: torch.Tensor, mjds: torch.Tensor, mask: torch.Tensor = None) -> torch.Tensor:
        """Extract latent embeddings."""
        z, _ = self.forward(x, mjds, mask=mask)
        return z
