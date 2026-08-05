"""Secure runtime access to Kaggle datasets for Colab testing."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True, slots=True)
class KaggleDataset:
    """A public or authorized Kaggle dataset reference, e.g. ``owner/dataset``."""

    reference: str
    output_directory: Path | str

    def __post_init__(self) -> None:
        if "/" not in self.reference or self.reference.startswith("/") or self.reference.endswith("/"):
            raise ValueError("reference must use the Kaggle 'owner/dataset' format")
        object.__setattr__(self, "output_directory", Path(self.output_directory))


def configure_kaggle_credentials(username: str | None, api_key: str | None) -> None:
    """Set credentials for only the current Python process; never writes a key to disk."""
    if not username or not username.strip() or not api_key or not api_key.strip():
        raise ValueError("Kaggle username and API key must both be provided")
    os.environ["KAGGLE_USERNAME"] = username
    os.environ["KAGGLE_KEY"] = api_key


def configure_kaggle_from_colab_secrets() -> None:
    """Load ``KAGGLE_USERNAME`` and ``KAGGLE_KEY`` from Google Colab Secrets."""
    try:
        from google.colab import userdata
    except ImportError as error:
        raise RuntimeError(
            "Google Colab Secrets are unavailable. Set KAGGLE_USERNAME and "
            "KAGGLE_KEY as environment variables instead."
        ) from error
    configure_kaggle_credentials(
        userdata.get("KAGGLE_USERNAME"),
        userdata.get("KAGGLE_KEY"),
    )


def download_kaggle_dataset(dataset: KaggleDataset, overwrite: bool = False) -> Path:
    """Download and unpack a Kaggle dataset after runtime authentication."""
    if not overwrite and dataset.output_directory.exists() and any(dataset.output_directory.iterdir()):
        return dataset.output_directory
    if not os.environ.get("KAGGLE_USERNAME") or not os.environ.get("KAGGLE_KEY"):
        raise RuntimeError(
            "Kaggle credentials are not configured. Use Colab Secrets or set "
            "KAGGLE_USERNAME and KAGGLE_KEY before downloading."
        )
    try:
        from kaggle.api.kaggle_api_extended import KaggleApi
    except ImportError as error:
        raise RuntimeError("Install the 'kaggle' package before downloading data.") from error

    dataset.output_directory.mkdir(parents=True, exist_ok=True)
    api = KaggleApi()
    api.authenticate()
    api.dataset_download_files(
        dataset.reference,
        path=str(dataset.output_directory),
        unzip=True,
        quiet=False,
        force=overwrite,
    )
    return dataset.output_directory
