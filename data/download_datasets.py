"""Download the Mall and UCSD Pedestrian datasets for Colab validation.

In Google Colab, add KAGGLE_USERNAME and KAGGLE_KEY to the notebook Secrets
panel and enable notebook access. Outside Colab, provide the same names as
runtime environment variables. Credentials are never written to disk.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from data_sources.kaggle import (
    KaggleDataset,
    configure_kaggle_credentials,
    download_kaggle_dataset,
)

DATASET_REFERENCES = {
    "mall": "chaozhuang/mall-dataset",
    "ucsd": "vael1kokach/ucsdpeds",
}
DEFAULT_OUTPUT_DIRECTORY = Path("/content/data")


def configure_runtime_kaggle_credentials() -> None:
    """Load credentials from Colab Secrets, or environment variables elsewhere."""
    try:
        from google.colab import userdata
    except ImportError:
        username = os.environ.get("KAGGLE_USERNAME")
        api_key = os.environ.get("KAGGLE_KEY")
    else:
        username = userdata.get("KAGGLE_USERNAME")
        api_key = userdata.get("KAGGLE_KEY")
    configure_kaggle_credentials(username, api_key)


def download_validation_datasets(
    output_directory: str | Path = DEFAULT_OUTPUT_DIRECTORY,
    datasets: tuple[str, ...] = ("mall", "ucsd"),
    overwrite: bool = False,
) -> dict[str, Path]:
    """Download requested validation datasets into named child directories."""
    unknown = set(datasets) - set(DATASET_REFERENCES)
    if unknown:
        raise ValueError(f"Unknown dataset names: {sorted(unknown)}")

    configure_runtime_kaggle_credentials()
    root = Path(output_directory)
    return {
        name: download_kaggle_dataset(
            KaggleDataset(DATASET_REFERENCES[name], root / name),
            overwrite=overwrite,
        )
        for name in datasets
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download Mall and UCSD Pedestrian validation datasets."
    )
    parser.add_argument("--output-directory", type=Path, default=DEFAULT_OUTPUT_DIRECTORY)
    parser.add_argument(
        "--dataset",
        choices=tuple(DATASET_REFERENCES),
        action="append",
        dest="datasets",
        help="Download only this dataset; repeat to download more than one.",
    )
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    selected = tuple(args.datasets) if args.datasets else tuple(DATASET_REFERENCES)
    downloaded = download_validation_datasets(
        args.output_directory, selected, args.overwrite
    )
    for name, path in downloaded.items():
        print(f"{name}: {path}")


if __name__ == "__main__":
    main()
