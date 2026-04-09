"""
Visualization Module
=====================
Publication-ready figures for AGX-PIPE-01.

Includes:
- Multi-wavelength light curves
- Latent space projections
- Sky maps
- Score distributions
"""

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any, Union
import warnings

import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Ellipse
import matplotlib.dates as mdates

# Try to import optional dependencies
try:
    from sklearn.manifold import TSNE
    HAS_TSNE = True
except ImportError:
    HAS_TSNE = False
    warnings.warn("scikit-learn TSNE not available")

try:
    import umap
    HAS_UMAP = True
except ImportError:
    HAS_UMAP = False
    warnings.warn("UMAP not available")


class StyleConfig:
    """Publication-ready style configuration."""
    
    # Colors
    NEOWISE_COLOR = '#FF6B35'      # Orange for IR
    HUBBLE_COLOR = '#4ECDC4'       # Teal for optical/UV
    GAIA_COLOR = '#45B7D1'         # Light blue
    PANSTARRS_COLOR = '#9B59B6'    # Purple
    TMASS_COLOR = '#E74C3C'        # Red
    ANOMALY_COLOR = '#FF006E'      # Hot pink for anomalies
    NORMAL_COLOR = '#3A86FF'       # Blue for normal
    UNCERTAINTY_COLOR = '#CCCCCC'  # Gray for uncertainty
    
    # Fonts
    FONT_FAMILY = 'sans-serif'
    FONT_SIZE = 12
    TITLE_SIZE = 14
    LABEL_SIZE = 11
    
    # Figure settings
    DPI = 300
    FIGSIZE_LIGHTCURVE = (12, 6)
    FIGSIZE_LATENT = (10, 8)
    FIGSIZE_SKYMAP = (14, 8)
    
    # Line styles
    LINEWIDTH = 1.5
    MARKERSIZE = 6
    ALPHA = 0.7


def setup_style():
    """Apply publication-ready style."""
    try:
        plt.style.use('seaborn-v0_8-darkgrid')
    except (OSError, IOError):
        try:
            plt.style.use('seaborn-darkgrid')
        except (OSError, IOError):
            pass  # Use default style

    plt.rcParams['font.family'] = StyleConfig.FONT_FAMILY
    plt.rcParams['font.size'] = StyleConfig.FONT_SIZE
    plt.rcParams['axes.titlesize'] = StyleConfig.TITLE_SIZE
    plt.rcParams['axes.labelsize'] = StyleConfig.LABEL_SIZE
    plt.rcParams['lines.linewidth'] = StyleConfig.LINEWIDTH
    plt.rcParams['lines.markersize'] = StyleConfig.MARKERSIZE
    plt.rcParams['figure.dpi'] = StyleConfig.DPI


class LightCurvePlotter:
    """
    Plotter for multi-wavelength light curves.
    """
    
    def __init__(self, style_config: Optional[StyleConfig] = None):
        """
        Initialize plotter.
        
        Args:
            style_config: Style configuration
        """
        self.style = style_config or StyleConfig()
        setup_style()
        
    def plot_neowise(
        self,
        mjds: np.ndarray,
        w1_mags: np.ndarray,
        w2_mags: np.ndarray,
        w1_uncs: Optional[np.ndarray] = None,
        w2_uncs: Optional[np.ndarray] = None,
        masks: Optional[np.ndarray] = None,
        title: str = '',
        ax: Optional[plt.Axes] = None,
    ) -> plt.Figure:
        """
        Plot NEOWISE light curve.
        
        Args:
            mjds: Modified Julian Dates
            w1_mags: W1 magnitudes
            w2_mags: W2 magnitudes
            w1_uncs: W1 uncertainties
            w2_uncs: W2 uncertainties
            masks: Valid epoch masks
            title: Plot title
            ax: Existing axes to plot on
            
        Returns:
            Figure object
        """
        if ax is None:
            fig, ax = plt.subplots(figsize=self.style.FIGSIZE_LIGHTCURVE)
        else:
            fig = ax.figure
        
        # Apply mask if provided
        if masks is not None:
            mjds = mjds[masks]
            w1_mags = w1_mags[masks]
            w2_mags = w2_mags[masks]
            if w1_uncs is not None:
                w1_uncs = w1_uncs[masks]
            if w2_uncs is not None:
                w2_uncs = w2_uncs[masks]
        
        # Plot W1
        ax.errorbar(
            mjds, w1_mags, yerr=w1_uncs,
            fmt='o', color=self.style.NEOWISE_COLOR,
            label='W1 (3.4μm)', alpha=self.style.ALPHA,
            capsize=3,
        )
        
        # Plot W2
        ax.errorbar(
            mjds, w2_mags, yerr=w2_uncs,
            fmt='s', color=self.style.HUBBLE_COLOR,
            label='W2 (4.6μm)', alpha=self.style.ALPHA,
            capsize=3,
        )
        
        ax.set_xlabel('MJD')
        ax.set_ylabel('Magnitude')
        ax.set_title(title)
        ax.legend(loc='upper right')
        ax.invert_yaxis()  # Magnitudes are inverted
        
        plt.tight_layout()
        return fig
    
    def plot_multi_survey(
        self,
        candidate: Any,  # Candidate object
        neowise_lc: Optional[Any] = None,
        hubble_lc: Optional[Any] = None,
        gaia_lc: Optional[Any] = None,
        title: str = '',
        save_path: Optional[Path] = None,
    ) -> plt.Figure:
        """
        Plot multi-wavelength light curve overlaying all surveys.
        
        Args:
            candidate: Candidate object
            neowise_lc: NEOWISE light curve
            hubble_lc: Hubble light curve
            gaia_lc: Gaia light curve
            title: Plot title
            save_path: Path to save figure
            
        Returns:
            Figure object
        """
        fig, (ax1, ax2) = plt.subplots(
            2, 1, figsize=(self.style.FIGSIZE_LIGHTCURVE[0], 
                          self.style.FIGSIZE_LIGHTCURVE[1] * 0.8),
            sharex=True,
        )
        
        # Title with candidate info
        full_title = f"{title}\n{candidate.object_id} (Confidence: {candidate.discovery_confidence:.3f})"
        fig.suptitle(full_title, fontsize=self.style.TITLE_SIZE)
        
        # Plot NEOWISE
        if neowise_lc is not None:
            mjds = np.array([e.mjd for e in neowise_lc.epochs])
            w1_mags = np.array([e.w1_mag for e in neowise_lc.epochs])
            w2_mags = np.array([e.w2_mag for e in neowise_lc.epochs])
            w1_uncs = np.array([e.w1_unc for e in neowise_lc.epochs])
            w2_uncs = np.array([e.w2_unc for e in neowise_lc.epochs])
            
            ax1.errorbar(
                mjds, w1_mags, yerr=w1_uncs,
                fmt='o', color=self.style.NEOWISE_COLOR,
                label='NEOWISE W1', alpha=self.style.ALPHA, capsize=3,
            )
            ax1.errorbar(
                mjds, w2_mags, yerr=w2_uncs,
                fmt='s', color=self.style.HUBBLE_COLOR,
                label='NEOWISE W2', alpha=self.style.ALPHA, capsize=3,
            )
            
            ax1.set_ylabel('NEOWISE Mag')
            ax1.legend(loc='upper right')
            ax1.invert_yaxis()
        
        # Plot Hubble
        if hubble_lc is not None:
            mjds = np.array([o.mjd for o in hubble_lc.observations])
            mags = np.array([o.magnitude for o in hubble_lc.observations if o.magnitude])
            uncs = np.array([o.flux_err for o in hubble_lc.observations])
            
            if len(mags) > 0:
                ax2.errorbar(
                    mjds, mags, yerr=uncs,
                    fmt='^', color=self.style.GAIA_COLOR,
                    label='Hubble', alpha=self.style.ALPHA, capsize=3,
                )
        
        # Plot Gaia
        if gaia_lc is not None:
            for obs in gaia_lc.observations:
                ax2.scatter(
                    obs.mjd, obs.magnitude,
                    color=self.style.PANSTARRS_COLOR,
                    label=f'Gaia {obs.band}',
                    marker='D', alpha=self.style.ALPHA,
                )
        
        ax2.set_xlabel('MJD')
        ax2.set_ylabel('Other Surveys Mag')
        ax2.legend(loc='upper right')
        ax2.invert_yaxis()
        
        plt.tight_layout()
        
        if save_path:
            save_path = Path(save_path)
            save_path.parent.mkdir(parents=True, exist_ok=True)
            plt.savefig(save_path, dpi=self.style.DPI, bbox_inches='tight')
        
        return fig


class LatentSpacePlotter:
    """
    Plotter for latent space visualizations.
    """
    
    def __init__(self, method: str = 'umap'):
        """
        Initialize plotter.
        
        Args:
            method: Dimensionality reduction method ('umap', 'tsne', 'pca')
        """
        self.method = method
        setup_style()
        # Expose style configuration for convenience
        self.style = StyleConfig
        
    def reduce_dimensions(
        self,
        embeddings: np.ndarray,
        n_components: int = 2,
        **kwargs,
    ) -> np.ndarray:
        """
        Reduce dimensionality of embeddings for visualization.
        
        Args:
            embeddings: Input embeddings (N, D)
            n_components: Target dimension
            **kwargs: Method-specific kwargs
            
        Returns:
            Reduced array (N, n_components)
        """
        if len(embeddings) < 5:
            # Fallback for very small datasets where UMAP/TSNE diverge
            if embeddings.shape[1] >= n_components:
                return embeddings[:, :n_components]
            else:
                padded = np.zeros((len(embeddings), n_components))
                padded[:, :embeddings.shape[1]] = embeddings
                return padded

        if self.method == 'pca':
            from sklearn.decomposition import PCA
            reducer = PCA(n_components=n_components, random_state=42)
            return reducer.fit_transform(embeddings)
        
        # Gaussian noise to break ties if all zeros
        if np.all(embeddings == 0):
            embeddings = embeddings + np.random.normal(0, 1e-6, embeddings.shape)
            
        # Ensure finite
        embeddings = np.nan_to_num(embeddings, nan=0.0, posinf=0.0, neginf=0.0)

        if self.method == 'tsne':
            if not HAS_TSNE:
                raise ImportError("scikit-learn required for t-SNE")
            reducer = TSNE(
                n_components=n_components,
                random_state=42,
                perplexity=kwargs.get('perplexity', 30),
                n_iter=kwargs.get('n_iter', 1000),
            )
            return reducer.fit_transform(embeddings)
        
        elif self.method == 'umap':
            if not HAS_UMAP:
                raise ImportError("umap-learn required for UMAP")
            reducer = umap.UMAP(
                n_components=n_components,
                random_state=42,
                n_neighbors=kwargs.get('n_neighbors', 15),
                min_dist=kwargs.get('min_dist', 0.1),
                metric=kwargs.get('metric', 'euclidean'),
            )
            return reducer.fit_transform(embeddings)
        
        else:
            raise ValueError(f"Unknown method: {self.method}")
    
    def plot_embeddings(
        self,
        embeddings: np.ndarray,
        scores: Optional[np.ndarray] = None,
        labels: Optional[np.ndarray] = None,
        title: str = 'Latent Space Projection',
        cmap: str = 'viridis',
        save_path: Optional[Path] = None,
        **reduce_kwargs,
    ) -> plt.Figure:
        """
        Plot 2D projection of embeddings.
        
        Args:
            embeddings: Input embeddings (N, D)
            scores: Scores for coloring (e.g., anomaly scores)
            labels: Cluster labels for coloring
            title: Plot title
            cmap: Colormap
            save_path: Path to save figure
            **reduce_kwargs: Dimensionality reduction kwargs
            
        Returns:
            Figure object
        """
        # Reduce dimensions
        reduced = self.reduce_dimensions(embeddings, n_components=2, **reduce_kwargs)
        
        fig, ax = plt.subplots(figsize=self.style.FIGSIZE_LATENT)
        
        # Determine coloring
        if scores is not None:
            scatter = ax.scatter(
                reduced[:, 0], reduced[:, 1],
                c=scores, cmap=cmap,
                alpha=0.6, s=20,
                edgecolors='none',
            )
            cbar = plt.colorbar(scatter, ax=ax)
            cbar.set_label('Discovery Confidence')
        elif labels is not None:
            unique_labels = np.unique(labels)
            colors = plt.cm.tab10(np.linspace(0, 1, len(unique_labels)))
            
            for i, label in enumerate(unique_labels):
                mask = labels == label
                ax.scatter(
                    reduced[mask, 0], reduced[mask, 1],
                    c=[colors[i]], label=f'Cluster {label}',
                    alpha=0.6, s=20,
                )
            ax.legend()
        else:
            ax.scatter(
                reduced[:, 0], reduced[:, 1],
                c='gray', alpha=0.4, s=20,
            )
        
        ax.set_xlabel('Component 1')
        ax.set_ylabel('Component 2')
        ax.set_title(title)
        ax.set_aspect('equal')
        
        plt.tight_layout()
        
        if save_path:
            save_path = Path(save_path)
            save_path.parent.mkdir(parents=True, exist_ok=True)
            plt.savefig(save_path, dpi=StyleConfig.DPI, bbox_inches='tight')
        
        return fig
    
    def plot_anomalies_highlighted(
        self,
        embeddings: np.ndarray,
        anomaly_scores: np.ndarray,
        threshold: float = 0.7,
        title: str = 'Anomalies in Latent Space',
        save_path: Optional[Path] = None,
    ) -> plt.Figure:
        """
        Plot embeddings with anomalies highlighted.
        
        Args:
            embeddings: Input embeddings
            anomaly_scores: Anomaly scores
            threshold: Anomaly threshold
            title: Plot title
            save_path: Path to save figure
            
        Returns:
            Figure object
        """
        reduced = self.reduce_dimensions(embeddings, n_components=2)
        
        fig, ax = plt.subplots(figsize=self.style.FIGSIZE_LATENT)
        
        # Ensure anomaly scores are finite for masking
        safe_scores = np.nan_to_num(anomaly_scores, nan=0.0)
        
        # Normal points
        normal_mask = safe_scores < threshold
        ax.scatter(
            reduced[normal_mask, 0], reduced[normal_mask, 1],
            c=StyleConfig.NORMAL_COLOR, alpha=0.3, s=15,
            label='Normal',
        )
        
        # Anomalous points
        anomaly_mask = safe_scores >= threshold
        ax.scatter(
            reduced[anomaly_mask, 0], reduced[anomaly_mask, 1],
            c=StyleConfig.ANOMALY_COLOR, alpha=0.8, s=30,
            edgecolors='white', linewidths=0.5,
            label=f'Anomaly (>{threshold})',
        )
        
        ax.set_xlabel('Component 1')
        ax.set_ylabel('Component 2')
        ax.set_title(title)
        ax.legend()
        ax.set_aspect('equal')
        
        plt.tight_layout()
        
        if save_path:
            save_path = Path(save_path)
            save_path.parent.mkdir(parents=True, exist_ok=True)
            plt.savefig(save_path, dpi=StyleConfig.DPI, bbox_inches='tight')
        
        return fig


class SkyMapPlotter:
    """
    Plotter for sky maps showing candidate positions.
    """
    
    def __init__(self):
        """Initialize sky map plotter."""
        setup_style()
        
    def plot_sky_map(
        self,
        ras: np.ndarray,
        decs: np.ndarray,
        scores: Optional[np.ndarray] = None,
        highlight_mask: Optional[np.ndarray] = None,
        title: str = 'Sky Distribution',
        save_path: Optional[Path] = None,
    ) -> plt.Figure:
        """
        Plot sky map of candidates.
        
        Args:
            ras: Right Ascensions (degrees)
            decs: Declinations (degrees)
            scores: Scores for coloring
            highlight_mask: Mask for highlighted points
            title: Plot title
            save_path: Path to save figure
            
        Returns:
            Figure object
        """
        fig, ax = plt.subplots(figsize=StyleConfig.FIGSIZE_SKYMAP)
        
        if highlight_mask is not None:
            # Plot normal points
            if not np.all(highlight_mask):
                ax.scatter(
                    ras[~highlight_mask], decs[~highlight_mask],
                    c=StyleConfig.NORMAL_COLOR, alpha=0.3, s=10,
                    label='Normal',
                )
            
            # Plot highlighted points
            ax.scatter(
                ras[highlight_mask], decs[highlight_mask],
                c=StyleConfig.ANOMALY_COLOR, alpha=0.8, s=30,
                edgecolors='white', linewidths=0.5,
                label='Candidate',
            )
        elif scores is not None:
            scatter = ax.scatter(
                ras, decs,
                c=scores, cmap='viridis',
                alpha=0.6, s=15,
            )
            cbar = plt.colorbar(scatter, ax=ax)
            cbar.set_label('Discovery Confidence')
        else:
            ax.scatter(ras, decs, c='gray', alpha=0.4, s=10)
        
        ax.set_xlabel('Right Ascension (degrees)')
        ax.set_ylabel('Declination (degrees)')
        ax.set_title(title)
        ax.set_aspect('equal')
        ax.legend()
        
        # Invert RA axis (standard for sky maps)
        ax.invert_xaxis()
        
        plt.tight_layout()
        
        if save_path:
            save_path = Path(save_path)
            save_path.parent.mkdir(parents=True, exist_ok=True)
            plt.savefig(save_path, dpi=StyleConfig.DPI, bbox_inches='tight')
        
        return fig
    
    def plot_sky_map_galactic(
        self,
        ras: np.ndarray,
        decs: np.ndarray,
        scores: Optional[np.ndarray] = None,
        title: str = 'Sky Distribution (Galactic)',
        save_path: Optional[Path] = None,
    ) -> plt.Figure:
        """
        Plot sky map in galactic coordinates.
        
        Args:
            ras: Right Ascensions (degrees, J2000)
            decs: Declinations (degrees, J2000)
            scores: Scores for coloring
            title: Plot title
            save_path: Path to save figure
            
        Returns:
            Figure object
        """
        # Convert to galactic coordinates
        try:
            from astropy.coordinates import SkyCoord
            from astropy import units as u
            
            coords = SkyCoord(ras * u.deg, decs * u.deg, frame='icrs')
            gal_l = coords.galactic.l.deg
            gal_b = coords.galactic.b.deg
        except ImportError:
            # Fallback: use equatorial coordinates
            warnings.warn("astropy not available, using equatorial coordinates")
            gal_l = ras
            gal_b = decs
        
        fig, ax = plt.subplots(figsize=StyleConfig.FIGSIZE_SKYMAP)
        
        if scores is not None:
            scatter = ax.scatter(
                gal_l, gal_b,
                c=scores, cmap='viridis',
                alpha=0.6, s=15,
            )
            cbar = plt.colorbar(scatter, ax=ax)
            cbar.set_label('Discovery Confidence')
        else:
            ax.scatter(gal_l, gal_b, c='gray', alpha=0.4, s=10)
        
        ax.set_xlabel('Galactic Longitude (degrees)')
        ax.set_ylabel('Galactic Latitude (degrees)')
        ax.set_title(title)
        ax.set_xlim(360, 0)  # Standard galactic coordinate display
        
        # Add galactic plane indication
        ax.axhline(y=0, color='gray', linestyle='--', alpha=0.5, label='Galactic Plane')
        ax.legend()
        
        plt.tight_layout()
        
        if save_path:
            save_path = Path(save_path)
            save_path.parent.mkdir(parents=True, exist_ok=True)
            plt.savefig(save_path, dpi=StyleConfig.DPI, bbox_inches='tight')
        
        return fig


class ScoreDistributionPlotter:
    """
    Plotter for score distributions and comparisons.
    """
    
    def __init__(self):
        """Initialize plotter."""
        setup_style()
    
    def plot_score_histograms(
        self,
        scores: Dict[str, np.ndarray],
        titles: Optional[Dict[str, str]] = None,
        save_path: Optional[Path] = None,
    ) -> plt.Figure:
        """
        Plot histograms of all score components.
        
        Args:
            scores: Dictionary of score arrays
            titles: Optional custom titles
            save_path: Path to save figure
            
        Returns:
            Figure object
        """
        n_scores = len(scores)
        ncols = min(3, n_scores)
        nrows = (n_scores + ncols - 1) // ncols
        
        fig, axes = plt.subplots(
            nrows, ncols,
            figsize=(ncols * 5, nrows * 4),
        )
        
        if nrows == 1 and ncols == 1:
            axes = np.array([[axes]])
        elif nrows == 1:
            axes = axes.reshape(1, -1)
        elif ncols == 1:
            axes = axes.reshape(-1, 1)
        
        titles = titles or {}
        
        for idx, (name, score_array) in enumerate(scores.items()):
            row = idx // ncols
            col = idx % ncols
            ax = axes[row, col]
            
            ax.hist(score_array, bins=50, color=StyleConfig.NORMAL_COLOR, alpha=0.7)
            ax.axvline(
                np.percentile(score_array, 95),
                color=StyleConfig.ANOMALY_COLOR,
                linestyle='--',
                label='95th percentile',
            )
            
            ax.set_xlabel('Score')
            ax.set_ylabel('Count')
            ax.set_title(titles.get(name, name))
            ax.legend()
        
        # Hide empty subplots
        for idx in range(n_scores, nrows * ncols):
            row = idx // ncols
            col = idx % ncols
            axes[row, col].set_visible(False)
        
        plt.tight_layout()
        
        if save_path:
            save_path = Path(save_path)
            save_path.parent.mkdir(parents=True, exist_ok=True)
            plt.savefig(save_path, dpi=StyleConfig.DPI, bbox_inches='tight')
        
        return fig
    
    def plot_score_scatter(
        self,
        x_scores: np.ndarray,
        y_scores: np.ndarray,
        x_label: str = 'HDBSCAN Anomaly',
        y_label: str = 'Isolation Forest Anomaly',
        final_scores: Optional[np.ndarray] = None,
        save_path: Optional[Path] = None,
    ) -> plt.Figure:
        """
        Plot scatter of two score components.
        
        Args:
            x_scores: X-axis scores
            y_scores: Y-axis scores
            x_label: X-axis label
            y_label: Y-axis label
            final_scores: Final confidence for coloring
            save_path: Path to save figure
            
        Returns:
            Figure object
        """
        fig, ax = plt.subplots(figsize=StyleConfig.FIGSIZE_LATENT)
        
        if final_scores is not None:
            scatter = ax.scatter(
                x_scores, y_scores,
                c=final_scores, cmap='viridis',
                alpha=0.6, s=20,
            )
            cbar = plt.colorbar(scatter, ax=ax)
            cbar.set_label('Final Confidence')
        else:
            ax.scatter(x_scores, y_scores, alpha=0.4, s=20)
        
        ax.set_xlabel(x_label)
        ax.set_ylabel(y_label)
        ax.set_title('Score Component Comparison')
        ax.set_aspect('equal')
        
        plt.tight_layout()
        
        if save_path:
            save_path = Path(save_path)
            save_path.parent.mkdir(parents=True, exist_ok=True)
            plt.savefig(save_path, dpi=StyleConfig.DPI, bbox_inches='tight')
        
        return fig


class CategorizationPlotter:
    """
    Plotter for probabilistic categorization results.
    
    Generates:
    - Latent space with hypothesis colors and uncertainty opacity
    - Feature contribution bar plots
    - Hypothesis probability summary charts
    """
    
    # Category color palette
    CATEGORY_COLORS = {
        'AGN-like': '#E74C3C',
        'Variable-star-like': '#3498DB',
        'Transient-like': '#F39C12',
        'Extragalactic-irregular': '#9B59B6',
        'Instrumental/artifact-like': '#95A5A6',
        'Unclassified': '#2C3E50',
    }
    
    def __init__(self):
        """Initialize categorization plotter."""
        setup_style()
    
    def plot_latent_with_hypotheses(
        self,
        embeddings: np.ndarray,
        categorization_results: List,
        reference_manager=None,
        method: str = 'umap',
        save_path: Optional[Path] = None,
    ) -> plt.Figure:
        """
        Plot candidates in latent space colored by top hypothesis,
        with opacity scaled by uncertainty.
        """
        plotter = LatentSpacePlotter(method=method)
        reduced = plotter.reduce_dimensions(embeddings, n_components=2)
        
        fig, ax = plt.subplots(figsize=(12, 9))
        
        # Background: all points in light gray
        ax.scatter(
            reduced[:, 0], reduced[:, 1],
            c='#EEEEEE', alpha=0.3, s=15, zorder=1,
        )
        
        # Group categorized objects by top hypothesis
        groups = {}
        for idx_r, r in enumerate(categorization_results):
            if idx_r >= len(embeddings):
                break
            top_cat = r.top_hypotheses[0][0] if r.top_hypotheses else 'Unclassified'
            if top_cat not in groups:
                groups[top_cat] = {'indices': [], 'alphas': []}
            groups[top_cat]['indices'].append(idx_r)
            
            # Opacity: inverse of entropy (high entropy = faint)
            max_entropy = np.log(6)  # max for 6 classes
            alpha = max(0.2, 1.0 - r.entropy / (max_entropy + 0.1))
            groups[top_cat]['alphas'].append(alpha)
        
        # Plot each group
        for cat_name, group in groups.items():
            idxs = group['indices']
            if not idxs:
                continue
            color = self.CATEGORY_COLORS.get(cat_name, '#7F8C8D')
            mean_alpha = np.mean(group['alphas'])
            ax.scatter(
                reduced[idxs, 0], reduced[idxs, 1],
                c=color, alpha=mean_alpha, s=35,
                edgecolors='white', linewidths=0.3,
                label=cat_name, zorder=2,
            )
        
        # Draw reference population centroids if available
        if reference_manager is not None:
            try:
                centroids = reference_manager.get_centroids()
                for name, centroid in centroids.items():
                    if name == 'Unclassified':
                        continue
                    cent_2d = plotter.reduce_dimensions(
                        centroid.reshape(1, -1), n_components=2
                    )
                    color = self.CATEGORY_COLORS.get(name, '#7F8C8D')
                    ax.scatter(
                        cent_2d[0, 0], cent_2d[0, 1],
                        marker='*', s=200, c=color,
                        edgecolors='black', linewidths=1.0,
                        zorder=3,
                    )
            except Exception:
                pass
        
        ax.set_xlabel('Component 1')
        ax.set_ylabel('Component 2')
        ax.set_title('Latent Space — Colored by Hypothesis (opacity ∝ confidence)')
        ax.legend(loc='upper right', fontsize=9, framealpha=0.9)
        
        plt.tight_layout()
        if save_path:
            save_path = Path(save_path)
            save_path.parent.mkdir(parents=True, exist_ok=True)
            plt.savefig(save_path, dpi=StyleConfig.DPI, bbox_inches='tight')
        
        return fig
    
    def plot_feature_contributions(
        self,
        categorization_results: List,
        top_n: int = 5,
        save_path: Optional[Path] = None,
    ) -> plt.Figure:
        """Horizontal bar chart of feature contributions for top candidates."""
        n_show = min(top_n, len(categorization_results))
        if n_show == 0:
            fig, ax = plt.subplots()
            ax.text(0.5, 0.5, 'No candidates', ha='center', va='center')
            return fig
        
        fig, axes = plt.subplots(
            1, n_show, figsize=(5 * n_show, 6), sharey=False,
        )
        if n_show == 1:
            axes = [axes]
        
        for ax, result in zip(axes, categorization_results[:n_show]):
            explanation = result.explanation
            if not explanation:
                ax.text(0.5, 0.5, 'No data', ha='center', va='center',
                        transform=ax.transAxes)
                continue
            
            sorted_feats = sorted(
                explanation.items(), key=lambda x: abs(x[1]), reverse=True
            )[:10]
            
            names = [f[0].replace('_', ' ').title() for f in sorted_feats]
            values = [f[1] for f in sorted_feats]
            colors = [StyleConfig.ANOMALY_COLOR if v > 0.05
                      else StyleConfig.NORMAL_COLOR for v in values]
            
            ax.barh(range(len(names)), values, color=colors, alpha=0.8)
            ax.set_yticks(range(len(names)))
            ax.set_yticklabels(names, fontsize=8)
            ax.set_xlabel('Contribution')
            title = result.object_id
            if result.top_hypotheses:
                title += f"\n{result.top_hypotheses[0][0]} ({result.top_hypotheses[0][1]:.0%})"
            ax.set_title(title, fontsize=10)
            ax.invert_yaxis()
        
        fig.suptitle('Feature Contributions — Top Candidates', fontsize=14)
        plt.tight_layout()
        
        if save_path:
            save_path = Path(save_path)
            save_path.parent.mkdir(parents=True, exist_ok=True)
            plt.savefig(save_path, dpi=StyleConfig.DPI, bbox_inches='tight')
        
        return fig
    
    def plot_hypothesis_summary(
        self,
        categorization_results: List,
        top_n: int = 15,
        save_path: Optional[Path] = None,
    ) -> plt.Figure:
        """Stacked bar chart showing probability distributions for top candidates."""
        n_show = min(top_n, len(categorization_results))
        if n_show == 0:
            fig, ax = plt.subplots()
            ax.text(0.5, 0.5, 'No candidates', ha='center', va='center')
            return fig
        
        results = categorization_results[:n_show]
        categories = list(results[0].all_probabilities.keys()) if results[0].all_probabilities else list(self.CATEGORY_COLORS.keys())
        
        fig, ax = plt.subplots(figsize=(max(10, n_show * 0.8), 7))
        
        x = np.arange(n_show)
        bottoms = np.zeros(n_show)
        
        for cat in categories:
            values = [r.all_probabilities.get(cat, 0.0) for r in results]
            color = self.CATEGORY_COLORS.get(cat, '#7F8C8D')
            ax.bar(
                x, values, bottom=bottoms,
                label=cat, color=color, alpha=0.85,
                width=0.7, edgecolor='white', linewidth=0.5,
            )
            bottoms += np.array(values)
        
        ax.set_xticks(x)
        ax.set_xticklabels(
            [r.object_id[:12] for r in results],
            rotation=45, ha='right', fontsize=8,
        )
        ax.set_ylabel('Probability')
        ax.set_title('Hypothesis Probability Distribution — Top Candidates')
        ax.legend(loc='upper right', fontsize=8, framealpha=0.9)
        ax.set_ylim(0, 1.05)
        
        plt.tight_layout()
        
        if save_path:
            save_path = Path(save_path)
            save_path.parent.mkdir(parents=True, exist_ok=True)
            plt.savefig(save_path, dpi=StyleConfig.DPI, bbox_inches='tight')
        
        return fig


class VisualizationPipeline:
    """
    Complete visualization pipeline for AGX-PIPE-01.
    
    Generates all publication-ready figures.
    """
    
    def __init__(self, output_dir: Path):
        """
        Initialize visualization pipeline.
        
        Args:
            output_dir: Output directory for figures
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        self.lightcurve_plotter = LightCurvePlotter()
        self.latent_plotter = LatentSpacePlotter(method='umap')
        self.skymap_plotter = SkyMapPlotter()
        self.score_plotter = ScoreDistributionPlotter()
        self.categorization_plotter = CategorizationPlotter()
        
    def generate_all_figures(
        self,
        candidates: List[Any],
        embeddings: np.ndarray,
        anomaly_scores: np.ndarray,
        coordinates: np.ndarray,
        score_components: Optional[Dict[str, np.ndarray]] = None,
        neowise_data: Optional[Dict] = None,
        hubble_data: Optional[Dict] = None,
        categorization_results: Optional[List] = None,
        reference_manager=None,
    ) -> Dict[str, Path]:
        """
        Generate all publication-ready figures.
        
        Args:
            candidates: List of Candidate objects
            embeddings: Combined embeddings
            anomaly_scores: Final anomaly scores
            coordinates: RA/Dec coordinates
            score_components: Individual score components
            neowise_data: NEOWISE light curve data
            hubble_data: Hubble light curve data
            categorization_results: CategorizationResult list
            reference_manager: ReferencePopulationManager instance
            
        Returns:
            Dictionary of figure name to path
        """
        paths = {}
        
        # 1. Latent space with anomalies highlighted
        paths['latent_anomalies'] = self.output_dir / 'latent_space_anomalies.png'
        self.latent_plotter.plot_anomalies_highlighted(
            embeddings, anomaly_scores,
            threshold=0.7,
            save_path=paths['latent_anomalies'],
        )
        
        # 2. Sky map
        paths['skymap'] = self.output_dir / 'sky_map.png'
        ras = coordinates[:, 0]
        decs = coordinates[:, 1]
        self.skymap_plotter.plot_sky_map(
            ras, decs,
            scores=anomaly_scores,
            save_path=paths['skymap'],
        )
        
        # 3. Score distributions
        if score_components is not None:
            paths['score_dist'] = self.output_dir / 'score_distributions.png'
            self.score_plotter.plot_score_histograms(
                score_components,
                save_path=paths['score_dist'],
            )
        
        # 4. Light curves for top candidates
        top_candidates = sorted(
            candidates,
            key=lambda c: c.discovery_confidence,
            reverse=True,
        )[:10]
        
        for i, cand in enumerate(top_candidates):
            paths[f'lc_{cand.object_id}'] = self.output_dir / f'lightcurve_{cand.object_id}.png'
            
            neo_lc = neowise_data.get(cand.object_id) if neowise_data else None
            hub_lc = hubble_data.get(cand.object_id) if hubble_data else None
            
            self.lightcurve_plotter.plot_multi_survey(
                cand, neo_lc, hub_lc,
                title=f"Top Candidate #{i+1}",
                save_path=paths[f'lc_{cand.object_id}'],
            )
        
        # 5. Categorization figures
        if categorization_results:
            # 5a. Latent space colored by hypothesis
            paths['latent_hypotheses'] = self.output_dir / 'latent_space_hypotheses.png'
            self.categorization_plotter.plot_latent_with_hypotheses(
                embeddings, categorization_results,
                reference_manager=reference_manager,
                save_path=paths['latent_hypotheses'],
            )
            
            # 5b. Feature contributions for top candidates
            # Sort by anomaly score for consistency
            sorted_results = sorted(
                categorization_results,
                key=lambda r: r.anomaly_score,
                reverse=True,
            )
            paths['feature_contributions'] = self.output_dir / 'feature_contributions.png'
            self.categorization_plotter.plot_feature_contributions(
                sorted_results, top_n=5,
                save_path=paths['feature_contributions'],
            )
            
            # 5c. Hypothesis summary
            paths['hypothesis_summary'] = self.output_dir / 'hypothesis_summary.png'
            self.categorization_plotter.plot_hypothesis_summary(
                sorted_results, top_n=15,
                save_path=paths['hypothesis_summary'],
            )
        
        return paths
