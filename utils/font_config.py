"""
Font Configuration Utility for Publication Plots

Handles font detection and configuration for publication-quality figures.
Provides fallbacks for missing fonts and caches font list.

Usage:
    from utils.font_config import configure_publication_fonts
    configure_publication_fonts()
"""

import matplotlib as mpl
import matplotlib.font_manager as fm
from pathlib import Path
import warnings


def list_available_fonts():
    """List all available fonts in the system.
    
    Returns:
        dict: Dictionary with font families as keys
    """
    fonts = {}
    for font in fm.fontManager.ttflist:
        fonts[font.name] = font.fname
    return fonts


def get_serif_fonts():
    """Get list of available serif fonts.
    
    Returns:
        list: Available serif font names
    """
    all_fonts = list_available_fonts()
    
    # Common serif fonts (in order of preference)
    preferred_serif = [
        'Times New Roman',
        'DejaVu Serif',
        'Liberation Serif',
        'Nimbus Roman',
        'Century',
        'Georgia',
        'Palatino',
        'Garamond',
        'serif'  # Generic fallback
    ]
    
    # Return first available
    available = [f for f in preferred_serif if f in all_fonts or f == 'serif']
    return available if available else ['serif']


def get_sans_fonts():
    """Get list of available sans-serif fonts.
    
    Returns:
        list: Available sans-serif font names
    """
    all_fonts = list_available_fonts()
    
    preferred_sans = [
        'Arial',
        'Helvetica',
        'DejaVu Sans',
        'Liberation Sans',
        'Nimbus Sans',
        'Verdana',
        'sans-serif'
    ]
    
    available = [f for f in preferred_sans if f in all_fonts or f == 'sans-serif']
    return available if available else ['sans-serif']


def get_monospace_fonts():
    """Get list of available monospace fonts.
    
    Returns:
        list: Available monospace font names
    """
    all_fonts = list_available_fonts()
    
    preferred_mono = [
        'Courier New',
        'DejaVu Sans Mono',
        'Liberation Mono',
        'Consolas',
        'Monaco',
        'monospace'
    ]
    
    available = [f for f in preferred_mono if f in all_fonts or f == 'monospace']
    return available if available else ['monospace']


def configure_publication_fonts(style='serif', size=10, rebuild_cache=False):
    """Configure matplotlib fonts for publication quality.
    
    Args:
        style: 'serif', 'sans', or 'mono'
        size: Base font size (default: 10pt)
        rebuild_cache: Force rebuild of font cache (slow)
    
    Returns:
        str: Name of configured font
    """
    if rebuild_cache:
        print("Rebuilding font cache (this may take a moment)...")
        fm._load_fontmanager(try_read_cache=False)
    
    # Get available fonts
    if style == 'serif':
        available = get_serif_fonts()
        family = 'serif'
    elif style == 'sans':
        available = get_sans_fonts()
        family = 'sans-serif'
    elif style == 'mono':
        available = get_monospace_fonts()
        family = 'monospace'
    else:
        warnings.warn(f"Unknown style '{style}', using serif")
        available = get_serif_fonts()
        family = 'serif'
    
    # Configure matplotlib
    selected = available[0]
    
    mpl.rcParams['font.family'] = family
    if selected not in ['serif', 'sans-serif', 'monospace']:
        mpl.rcParams[f'font.{family}'] = [selected]
    
    # Font sizes
    mpl.rcParams['font.size'] = size
    mpl.rcParams['axes.labelsize'] = size + 1
    mpl.rcParams['axes.titlesize'] = size + 2
    mpl.rcParams['xtick.labelsize'] = size - 1
    mpl.rcParams['ytick.labelsize'] = size - 1
    mpl.rcParams['legend.fontsize'] = size - 1
    mpl.rcParams['figure.titlesize'] = size + 4
    
    return selected


def print_font_info():
    """Print information about available fonts."""
    print("\n" + "="*70)
    print("  AVAILABLE FONTS")
    print("="*70)
    
    serif = get_serif_fonts()
    sans = get_sans_fonts()
    mono = get_monospace_fonts()
    
    print("\nSerif fonts:")
    for i, font in enumerate(serif[:5], 1):
        print(f"  {i}. {font}")
    
    print("\nSans-serif fonts:")
    for i, font in enumerate(sans[:5], 1):
        print(f"  {i}. {font}")
    
    print("\nMonospace fonts:")
    for i, font in enumerate(mono[:5], 1):
        print(f"  {i}. {font}")
    
    print("\n" + "="*70)
    
    # Show current configuration
    print("\nCurrent matplotlib configuration:")
    print(f"  font.family: {mpl.rcParams['font.family']}")
    print(f"  font.serif: {mpl.rcParams.get('font.serif', 'default')}")
    print(f"  font.size: {mpl.rcParams['font.size']}")
    print("="*70 + "\n")


def install_fonts_instructions():
    """Print instructions for installing fonts."""
    print("\n" + "="*70)
    print("  INSTALLING FONTS")
    print("="*70)
    
    print("\nTo install Times New Roman and other Microsoft fonts on Linux:")
    print("\n# Ubuntu/Debian:")
    print("  sudo apt-get install ttf-mscorefonts-installer")
    print("  sudo fc-cache -f -v")
    
    print("\n# Fedora/RHEL:")
    print("  sudo dnf install msttcore-fonts-installer")
    print("  sudo fc-cache -f -v")
    
    print("\n# Arch Linux:")
    print("  yay -S ttf-ms-fonts")
    print("  fc-cache -f -v")
    
    print("\nAfter installation:")
    print("  1. Restart Python/Jupyter kernel")
    print("  2. Clear matplotlib cache:")
    print("     rm -rf ~/.cache/matplotlib")
    print("  3. Verify with: python -c \"from utils.font_config import print_font_info; print_font_info()\"")
    
    print("\nAlternatively, use system fonts (recommended):")
    print("  - DejaVu Serif (excellent quality, pre-installed)")
    print("  - Liberation Serif (Times New Roman replacement)")
    print("="*70 + "\n")


def test_font_rendering():
    """Test font rendering with a simple plot."""
    import matplotlib.pyplot as plt
    import numpy as np
    
    # Configure fonts
    font_name = configure_publication_fonts(style='serif', size=10)
    
    # Create test plot
    fig, ax = plt.subplots(figsize=(8, 4))
    
    x = np.linspace(0, 10, 100)
    y = np.sin(x)
    
    ax.plot(x, y, linewidth=2)
    ax.set_xlabel('$x$ coordinate (m)')
    ax.set_ylabel('$y$ value')
    ax.set_title(f'Font Test: {font_name}')
    ax.grid(True, alpha=0.3)
    
    # Add text with different styles
    ax.text(5, 0.5, 'Regular text', fontsize=12)
    ax.text(5, 0.3, r'Math: $\int_0^\infty e^{-x^2} dx = \frac{\sqrt{\pi}}{2}$', fontsize=10)
    ax.text(5, 0.1, 'Bold text', fontweight='bold', fontsize=11)
    
    plt.tight_layout()
    
    # Save test figure
    output_path = 'font_test.png'
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"\n[OK] Test figure saved: {output_path}")
    print(f"  Using font: {font_name}")
    
    plt.close()


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='Font configuration utility')
    parser.add_argument('--info', action='store_true',
                       help='Show available fonts')
    parser.add_argument('--test', action='store_true',
                       help='Test font rendering')
    parser.add_argument('--install-help', action='store_true',
                       help='Show font installation instructions')
    parser.add_argument('--rebuild-cache', action='store_true',
                       help='Rebuild matplotlib font cache')
    
    args = parser.parse_args()
    
    if args.info:
        print_font_info()
    
    if args.install_help:
        install_fonts_instructions()
    
    if args.test:
        test_font_rendering()
    
    if args.rebuild_cache:
        print("Rebuilding font cache...")
        import matplotlib.font_manager as fm
        fm._load_fontmanager(try_read_cache=False)
        print("[OK] Font cache rebuilt")
        print("\nPlease restart Python and run again")
    
    if not any([args.info, args.test, args.install_help, args.rebuild_cache]):
        # Default: show info
        print_font_info()