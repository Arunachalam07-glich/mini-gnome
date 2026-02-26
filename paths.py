from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_ROOT / "mini_gnome.pth"
SAMPLE_CIF_DIR = PROJECT_ROOT / "sample_cifs"
DEFAULT_SAMPLE_CIF = SAMPLE_CIF_DIR / "sample_1.cif"


def resolve_cif_path(filename) -> Path:
    """Resolve CIF filenames reliably across different working directories."""
    candidate = Path(filename)
    search_candidates = []

    if candidate.is_absolute():
        search_candidates.append(candidate)
    else:
        search_candidates.append(Path.cwd() / candidate)
        search_candidates.append(PROJECT_ROOT / candidate)

        if candidate.parent == Path("."):
            search_candidates.append(SAMPLE_CIF_DIR / candidate.name)

    for path in search_candidates:
        if path.exists():
            return path.resolve()

    checked = ", ".join(str(path) for path in search_candidates)
    raise FileNotFoundError(
        f"Could not find CIF file '{filename}'. Checked: {checked}"
    )
