# Configuration loader for RAG system

import yaml
import os
from pathlib import Path


class Config:
    """Configuration manager that loads from config.yaml."""

    def __init__(self, config_path="config.yaml"):
        self.config_path = config_path
        self._config = self._load_config()

    def _load_config(self):
        """Load configuration from YAML file."""
        if not os.path.exists(self.config_path):
            raise FileNotFoundError(f"Config file not found: {self.config_path}")

        with open(self.config_path, 'r', encoding='utf-8') as f:
            return yaml.safe_load(f)

    def get(self, *keys, default=None):
        """Get nested configuration value."""
        value = self._config
        for key in keys:
            if isinstance(value, dict):
                value = value.get(key)
                if value is None:
                    return default
            else:
                return default
        return value


    def __getitem__(self, key):
        return self._config[key]


_config = None


def get_config():
    """Get or create global config instance."""
    global _config
    if _config is None:
        _config = Config()
    return _config