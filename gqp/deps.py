import warnings

try:
    import matplotlib.pyplot as plt
    HAVE_MPL = True
    plt.switch_backend("Agg")
except Exception:
    HAVE_MPL = False
    plt = None

try:
    from rich.console import Console
    from rich.table import Table
    HAVE_RICH = True
    console = Console()
except Exception:
    HAVE_RICH = False
    Console = None
    Table = None
    console = None

try:
    from tqdm.auto import tqdm
    HAVE_TQDM = True
except Exception:
    HAVE_TQDM = False
    tqdm = None

__all__ = [
    "HAVE_MPL",
    "plt",
    "HAVE_RICH",
    "Console",
    "Table",
    "console",
    "HAVE_TQDM",
    "tqdm",
]
