"""
Representation Learning Module
===============================
LSTM autoencoders and TCN for learning compact representations
of multi-wavelength time-series data.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from typing import Dict, List, Optional, Tuple, Union
from pathlib import Path
import warnings


class MaskedLSTM(nn.Module):
    """
    LSTM layer with mask support for handling padded sequences.
    """
    
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        num_layers: int = 1,
        dropout: float = 0.0,
        bidirectional: bool = False,
    ):
        """
        Initialize masked LSTM.
        
        Args:
            input_dim: Input feature dimension
            hidden_dim: Hidden layer dimension
            num_layers: Number of LSTM layers
            dropout: Dropout probability
            bidirectional: Whether to use bidirectional LSTM
        """
        super().__init__()
        
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=bidirectional,
        )
        
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.bidirectional = bidirectional
        
    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass with masking.
        
        Args:
            x: Input tensor (batch, seq_len, input_dim)
            mask: Boolean mask (batch, seq_len), True for valid positions
            
        Returns:
            Tuple of (output, hidden_state)
        """
        # Pack padded sequences if mask provided
        if mask is not None:
            lengths = mask.sum(dim=1).cpu()
            packed = nn.utils.rnn.pack_padded_sequence(
                x,
                lengths,
                batch_first=True,
                enforce_sorted=False,
            )
            output, hidden = self.lstm(packed)
            # Restore full padded length so reconstruction matches input shape
            output, _ = nn.utils.rnn.pad_packed_sequence(
                output,
                batch_first=True,
                total_length=x.size(1),
            )
        else:
            output, hidden = self.lstm(x)
        
        return output, hidden


class NeowiseLSTMAutoencoder(nn.Module):
    """
    LSTM Autoencoder for NEOWISE time-series data.
    
    Architecture:
    - Encoder: 1-2 LSTM layers -> latent representation
    - Decoder: LSTM layers -> reconstruction
    
    Optimized for RTX 3050 with mixed precision support.
    """
    
    def __init__(
        self,
        input_dim: int = 4,  # W1, W2 mag + unc
        hidden_dim: int = 96,
        num_layers: int = 2,
        latent_dim: int = 20,
        dropout: float = 0.2,
        bidirectional: bool = True,
    ):
        """
        Initialize NEOWISE LSTM autoencoder.
        
        Args:
            input_dim: Input feature dimension
            hidden_dim: LSTM hidden dimension
            num_layers: Number of LSTM layers
            latent_dim: Latent space dimension
            dropout: Dropout probability
            bidirectional: Use bidirectional encoder
        """
        super().__init__()
        
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.latent_dim = latent_dim
        
        # Encoder
        self.encoder = MaskedLSTM(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            dropout=dropout,
            bidirectional=bidirectional,
        )
        
        encoder_output_dim = hidden_dim * 2 if bidirectional else hidden_dim
        
        # Latent projection
        self.latent_proj = nn.Sequential(
            nn.Linear(encoder_output_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, latent_dim),
        )
        
        # Decoder
        self.decoder_init = nn.Linear(latent_dim, hidden_dim * num_layers)
        
        self.decoder = MaskedLSTM(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            dropout=dropout,
            bidirectional=False,
        )
        
        self.output_proj = nn.Linear(hidden_dim, input_dim)
        
    def encode(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Encode input to latent representation.
        
        Args:
            x: Input tensor (batch, seq_len, input_dim)
            mask: Valid position mask
            
        Returns:
            Latent representation (batch, latent_dim)
        """
        _, hidden = self.encoder(x, mask)
        
        # Extract last layer hidden state
        if isinstance(hidden, tuple):
            h = hidden[0]
        else:
            h = hidden
        
        # Handle bidirectional
        if h.dim() == 3:
            # Concatenate forward and backward
            h_fwd = h[-1, :, :self.hidden_dim]
            h_bwd = h[-1, :, self.hidden_dim:] if h.shape[-1] > self.hidden_dim else h_fwd
            h_cat = torch.cat([h_fwd, h_bwd], dim=-1)
        else:
            h_cat = h[-1] if h.dim() == 2 else h
        
        latent = self.latent_proj(h_cat)
        return latent
    
    def decode(
        self,
        latent: torch.Tensor,
        x_input: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Decode latent representation to reconstruction.
        
        Args:
            latent: Latent representation (batch, latent_dim)
            x_input: Input sequence for decoder
            mask: Valid position mask
            
        Returns:
            Reconstructed sequence (batch, seq_len, input_dim)
        """
        # Initialize decoder hidden state
        h_init = self.decoder_init(latent)
        h_init = h_init.view(-1, self.decoder.num_layers, self.hidden_dim)
        h_init = h_init.transpose(0, 1).contiguous()
        
        c_init = torch.zeros_like(h_init)
        
        output, _ = self.decoder(x_input, mask)
        reconstruction = self.output_proj(output)
        
        return reconstruction
    
    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Full autoencoder forward pass.
        
        Args:
            x: Input tensor (batch, seq_len, input_dim)
            mask: Valid position mask
            
        Returns:
            Tuple of (latent, reconstruction)
        """
        latent = self.encode(x, mask)
        
        # Use original input for decoder
        reconstruction = self.decode(latent, x, mask)
        
        return latent, reconstruction


class HubbleLSTMAutoencoder(nn.Module):
    """
    LSTM Autoencoder for Hubble photometry data.
    
    Simpler architecture for sparse Hubble data.
    """
    
    def __init__(
        self,
        input_dim: int = 1,
        hidden_dim: int = 64,
        num_layers: int = 1,
        latent_dim: int = 16,
        dropout: float = 0.2,
    ):
        """
        Initialize Hubble LSTM autoencoder.
        
        Args:
            input_dim: Input feature dimension
            hidden_dim: LSTM hidden dimension
            num_layers: Number of LSTM layers
            latent_dim: Latent space dimension
            dropout: Dropout probability
        """
        super().__init__()
        
        self.encoder = MaskedLSTM(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            dropout=dropout,
        )
        
        self.latent_proj = nn.Sequential(
            nn.Linear(hidden_dim, latent_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

        self.decoder = MaskedLSTM(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            dropout=dropout,
        )

        self.output_proj = nn.Linear(hidden_dim, input_dim)
        
    def encode(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Encode to latent space."""
        _, hidden = self.encoder(x, mask)
        
        if isinstance(hidden, tuple):
            h = hidden[0]
        else:
            h = hidden
        
        h_last = h[-1] if h.dim() >= 2 else h
        return self.latent_proj(h_last)
    
    def decode(
        self,
        latent: torch.Tensor,
        x_input: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Decode from latent space."""
        # Note: Decoder uses standard LSTM forward pass
        # The latent vector could be used to condition the input if needed
        output, _ = self.decoder(x_input, mask)
        return self.output_proj(output)
    
    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Full forward pass."""
        latent = self.encode(x, mask)
        reconstruction = self.decode(latent, x, mask)
        return latent, reconstruction


class TemporalConvNet(nn.Module):
    """
    Temporal Convolutional Network for subtle variability detection.
    
    Optional module that can be combined with LSTM for enhanced
    feature extraction from NEOWISE light curves.
    """
    
    def __init__(
        self,
        input_dim: int = 4,
        channels: List[int] = None,
        kernel_size: int = 3,
        dropout: float = 0.2,
    ):
        """
        Initialize TCN.
        
        Args:
            input_dim: Input feature dimension
            channels: List of channel dimensions for each layer
            kernel_size: Convolution kernel size
            dropout: Dropout probability
        """
        super().__init__()
        
        channels = channels or [32, 64, 96]
        self.channels = channels
        
        layers = []
        in_channels = input_dim
        
        for i, out_channels in enumerate(channels):
            dilation = 2 ** i
            padding = (kernel_size - 1) * dilation // 2
            
            layers.append(nn.Sequential(
                nn.Conv1d(
                    in_channels,
                    out_channels,
                    kernel_size,
                    padding=padding,
                    dilation=dilation,
                ),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.BatchNorm1d(out_channels),
            ))
            
            in_channels = out_channels
        
        self.network = nn.ModuleList(layers)
        self.output_dim = channels[-1]
        
    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            x: Input tensor (batch, seq_len, input_dim)
            mask: Valid position mask
            
        Returns:
            Output tensor (batch, seq_len, output_dim)
        """
        # Transpose to (batch, dim, seq)
        x = x.transpose(1, 2)
        
        for layer in self.network:
            x = layer(x)
        
        # Transpose back
        x = x.transpose(1, 2)
        
        # Apply mask
        if mask is not None:
            x = x * mask.unsqueeze(-1).float()
        
        return x


class CombinedEmbedder(nn.Module):
    """
    Combines embeddings from multiple autoencoders.
    
    Supports contrastive alignment for overlapping NEOWISE+Hubble objects.
    """
    
    def __init__(
        self,
        neowise_latent_dim: int = 20,
        hubble_latent_dim: int = 16,
        combined_dim: int = 48,
        enable_contrastive: bool = True,
        contrastive_temp: float = 0.07,
    ):
        """
        Initialize combined embedder.
        
        Args:
            neowise_latent_dim: NEOWISE latent dimension
            hubble_latent_dim: Hubble latent dimension
            combined_dim: Combined embedding dimension
            enable_contrastive: Enable contrastive learning
            contrastive_temp: Contrastive temperature
        """
        super().__init__()
        
        self.neowise_dim = neowise_latent_dim
        self.hubble_dim = hubble_latent_dim
        self.combined_dim = combined_dim
        self.enable_contrastive = enable_contrastive
        self.contrastive_temp = contrastive_temp
        
        # Projection layers
        self.neowise_proj = nn.Sequential(
            nn.Linear(neowise_latent_dim, combined_dim // 2),
            nn.ReLU(),
            nn.LayerNorm(combined_dim // 2),
        )
        
        self.hubble_proj = nn.Sequential(
            nn.Linear(hubble_latent_dim, combined_dim // 2),
            nn.ReLU(),
            nn.LayerNorm(combined_dim // 2),
        )
        
        # Combined representation
        self.combined_proj = nn.Sequential(
            nn.Linear(combined_dim, combined_dim),
            nn.ReLU(),
            nn.LayerNorm(combined_dim),
        )
        
    def forward(
        self,
        neowise_latent: torch.Tensor,
        hubble_latent: Optional[torch.Tensor] = None,
        hubble_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Create combined embedding.
        
        Args:
            neowise_latent: NEOWISE latent vectors (batch, neo_dim)
            hubble_latent: Hubble latent vectors (batch, hub_dim)
            hubble_mask: Mask for objects with Hubble data
            
        Returns:
            Combined embedding (batch, combined_dim)
        """
        neo_proj = self.neowise_proj(neowise_latent)
        
        if hubble_latent is not None:
            hub_proj = self.hubble_proj(hubble_latent)
            
            # Handle missing Hubble data
            if hubble_mask is not None:
                hub_proj = hub_proj * hubble_mask.unsqueeze(-1).float()
            
            combined = torch.cat([neo_proj, hub_proj], dim=-1)
        else:
            # Pad with zeros if no Hubble data
            zero_hub = torch.zeros_like(neo_proj)
            combined = torch.cat([neo_proj, zero_hub], dim=-1)
        
        return self.combined_proj(combined)
    
    def contrastive_loss(
        self,
        neowise_latent: torch.Tensor,
        hubble_latent: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Compute contrastive alignment loss.
        
        Args:
            neowise_latent: NEOWISE latent vectors
            hubble_latent: Hubble latent vectors
            mask: Valid pair mask
            
        Returns:
            Contrastive loss
        """
        if not self.enable_contrastive:
            return torch.tensor(0.0, device=neowise_latent.device)
        
        # Project to common space
        neo_proj = F.normalize(self.neowise_proj(neowise_latent), dim=-1)
        hub_proj = F.normalize(self.hubble_proj(hubble_latent), dim=-1)
        
        # Compute similarity matrix
        similarity = torch.matmul(neo_proj, hub_proj.T) / self.contrastive_temp
        
        # InfoNCE loss
        batch_size = similarity.shape[0]
        labels = torch.arange(batch_size, device=neowise_latent.device)
        
        loss = F.cross_entropy(similarity, labels)
        
        if mask is not None:
            # Weight by valid pairs
            valid_pairs = mask.sum()
            if valid_pairs > 0:
                loss = loss * (mask.float().mean())
        
        return loss


class ReconstructionLoss(nn.Module):
    """
    Masked reconstruction loss for autoencoders.
    """
    
    def __init__(
        self,
        reduction: str = 'mean',
        weight_noisy_epochs: bool = True,
    ):
        """
        Initialize loss.
        
        Args:
            reduction: Loss reduction ('mean', 'sum', 'none')
            weight_noisy_epochs: Weight loss by epoch quality
        """
        super().__init__()
        self.reduction = reduction
        self.weight_noisy_epochs = weight_noisy_epochs
        
    def forward(
        self,
        reconstruction: torch.Tensor,
        target: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        weights: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Compute masked MSE loss.
        
        Args:
            reconstruction: Reconstructed sequence
            target: Original sequence
            mask: Valid position mask
            weights: Per-epoch weights
            
        Returns:
            Loss value
        """
        # MSE per element
        loss = (reconstruction - target) ** 2
        
        # Apply mask
        if mask is not None:
            loss = loss * mask.unsqueeze(-1).float()
            
            # Normalize by valid elements
            n_valid = mask.sum()
            if n_valid > 0:
                if weights is not None:
                    loss = loss * weights.unsqueeze(-1)
                loss = loss.sum() / n_valid
            else:
                loss = loss.sum()
        else:
            if weights is not None:
                loss = loss * weights.unsqueeze(-1)
            loss = loss.mean()
        
        if self.reduction == 'sum':
            return loss.sum()
        elif self.reduction == 'mean':
            return loss.mean()
        return loss


class AutoencoderTrainer:
    """
    Trainer for LSTM autoencoders with mixed precision support.
    """
    
    def __init__(
        self,
        model: nn.Module,
        device: str = 'cuda',
        learning_rate: float = 1e-3,
        weight_decay: float = 1e-5,
        mixed_precision: bool = True,
        max_grad_norm: float = 1.0,
    ):
        """
        Initialize trainer.
        
        Args:
            model: Autoencoder model
            device: Training device
            learning_rate: Learning rate
            weight_decay: Weight decay
            mixed_precision: Enable FP16 training
            max_grad_norm: Maximum gradient norm for clipping
        """
        self.device = torch.device(device)
        self.model = model.to(self.device)
        self.mixed_precision = mixed_precision and device == 'cuda'
        self.max_grad_norm = max_grad_norm
        
        self.optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay,
        )
        
        self.scaler = torch.cuda.amp.GradScaler() if self.mixed_precision else None
        
        self.criterion = ReconstructionLoss()
        
        self._best_loss = float('inf')
        self._patience_counter = 0
        
    def train_epoch(
        self,
        dataloader: DataLoader,
    ) -> float:
        """
        Train for one epoch.
        
        Args:
            dataloader: Training data loader
            
        Returns:
            Average loss
        """
        self.model.train()
        total_loss = 0.0
        n_batches = 0
        
        for batch in dataloader:
            neo = batch['neowise'].to(self.device)
            neo_mask = batch['neowise_mask'].to(self.device)
            neo_weights = batch.get('neowise_weights', None)
            if neo_weights is not None:
                neo_weights = neo_weights.to(self.device)
            
            neo_mjd = batch.get('neowise_mjd')
            if neo_mjd is not None:
                neo_mjd = neo_mjd.to(self.device)
            
            self.optimizer.zero_grad()
            
            if self.mixed_precision:
                with torch.cuda.amp.autocast():
                    if self.model.__class__.__name__ == 'TransformerAutoencoder':
                        latent, recon = self.model(neo, mjds=neo_mjd, mask=neo_mask)
                    else:
                        latent, recon = self.model(neo, neo_mask)
                    loss = self.criterion(recon, neo, neo_mask, neo_weights)
                
                self.scaler.scale(loss).backward()
                
                # Gradient clipping
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
                
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                if self.model.__class__.__name__ == 'TransformerAutoencoder':
                    latent, recon = self.model(neo, mjds=neo_mjd, mask=neo_mask)
                else:
                    latent, recon = self.model(neo, neo_mask)
                loss = self.criterion(recon, neo, neo_mask, neo_weights)
                loss.backward()
                
                # Gradient clipping
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
                
                self.optimizer.step()
            
            total_loss += loss.item()
            n_batches += 1
        
        return total_loss / n_batches
    
    def validate(
        self,
        dataloader: DataLoader,
    ) -> float:
        """
        Validate model.
        
        Args:
            dataloader: Validation data loader
            
        Returns:
            Average validation loss
        """
        self.model.eval()
        total_loss = 0.0
        n_batches = 0
        
        with torch.no_grad():
            for batch in dataloader:
                neo = batch['neowise'].to(self.device)
                neo_mask = batch['neowise_mask'].to(self.device)
                neo_mjd = batch.get('neowise_mjd')
                if neo_mjd is not None:
                    neo_mjd = neo_mjd.to(self.device)
                
                if self.model.__class__.__name__ == 'TransformerAutoencoder':
                    latent, recon = self.model(neo, mjds=neo_mjd, mask=neo_mask)
                else:
                    latent, recon = self.model(neo, neo_mask)
                loss = self.criterion(recon, neo, neo_mask)
                
                total_loss += loss.item()
                n_batches += 1
        
        if n_batches == 0:
            return 0.0
            
        return total_loss / n_batches
    
    def train_with_early_stopping(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        num_epochs: int = 100,
        patience: int = 10,
        save_path: Optional[Path] = None,
    ) -> List[float]:
        """
        Train with early stopping.
        
        Args:
            train_loader: Training data loader
            val_loader: Validation data loader
            num_epochs: Maximum epochs
            patience: Early stopping patience
            save_path: Path to save best model
            
        Returns:
            Training losses
        """
        train_losses = []
        val_losses = []
        
        for epoch in range(num_epochs):
            train_loss = self.train_epoch(train_loader)
            val_loss = self.validate(val_loader)
            
            train_losses.append(train_loss)
            val_losses.append(val_loss)
            
            # Early stopping check
            if val_loss < self._best_loss:
                self._best_loss = val_loss
                self._patience_counter = 0
                
                if save_path:
                    self.save(save_path)
            else:
                self._patience_counter += 1
            
            if self._patience_counter >= patience:
                print(f"Early stopping at epoch {epoch + 1}")
                break
        
        return train_losses
    
    def get_embeddings(
        self,
        dataloader: DataLoader,
    ) -> Tuple[np.ndarray, List[str]]:
        """
        Extract embeddings from trained model.
        
        Args:
            dataloader: Data loader
            
        Returns:
            Tuple of (embeddings, object_ids)
        """
        self.model.eval()
        embeddings = []
        object_ids = []
        
        with torch.no_grad():
            for batch in dataloader:
                neo = batch['neowise'].to(self.device)
                neo_mask = batch['neowise_mask'].to(self.device)
                neo_mjd = batch.get('neowise_mjd')
                if neo_mjd is not None:
                    neo_mjd = neo_mjd.to(self.device)
                
                if self.model.__class__.__name__ == 'TransformerAutoencoder':
                    latent, _ = self.model(neo, mjds=neo_mjd, mask=neo_mask)
                else:
                    latent, _ = self.model(neo, neo_mask)
                embeddings.append(latent.cpu().numpy())
                object_ids.extend(batch['object_id'])
        
        return np.vstack(embeddings), object_ids
    
    def save(self, path: Path):
        """Save model checkpoint."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'best_loss': self._best_loss,
        }, path)
    
    def load(self, path: Path):
        """Load model checkpoint."""
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self._best_loss = checkpoint['best_loss']
