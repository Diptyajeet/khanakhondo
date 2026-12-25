"""Where datasets live. Kept outside the repo so they cannot be committed."""
import os
from pathlib import Path


def data_dir() -> Path:
    configured = os.environ.get("KHANAKHONDO_DATA")
    return Path(configured) if configured else Path.home() / ".cache" / "khanakhondo" / "data"
