import os
import unittest
from pathlib import Path
from unittest.mock import patch

from data_sources.kaggle import KaggleDataset, configure_kaggle_credentials


class KaggleSourceTests(unittest.TestCase):
    def test_runtime_credentials_are_set_without_writing_files(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            configure_kaggle_credentials("test-user", "test-key")
            self.assertEqual(os.environ["KAGGLE_USERNAME"], "test-user")
            self.assertEqual(os.environ["KAGGLE_KEY"], "test-key")

    def test_dataset_reference_requires_owner_and_dataset(self) -> None:
        with self.assertRaises(ValueError):
            KaggleDataset("invalid-reference", Path("data"))
