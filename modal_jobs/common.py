"""Shared Modal.com configuration with lazy SDK import for local Windows smoke tests."""

from __future__ import annotations

from typing import Any

VOLUME_NAME = "aml-v2-vol"
VOLUME_MOUNT = "/vol/aml_v2"
SECRET_NAME = "aml-secrets"


def require_modal() -> Any:
    """Import modal lazily so local --smoke-test runs without requiring Modal SDK installed."""
    try:
        import modal  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "The 'modal' package is required for cloud execution. "
            "Install it with `pip install modal` or run with `--smoke-test` locally."
        ) from exc
    return modal


def get_base_image() -> Any:
    """Build standard Modal Debian image with ETL & ML dependencies."""
    modal = require_modal()
    return (
        modal.Image.debian_slim(python_version="3.11")
        .pip_install(
            "numpy",
            "pandas>=2.2",
            "pyarrow>=15",
            "PyYAML>=6.0",
            "pydantic>=2.7",
            "scikit-learn>=1.3",
            "joblib",
        )
        .add_local_dir("src", remote_path="/root/src")
        .add_local_dir("configs", remote_path="/root/configs")
    )


def get_volume(name: str = VOLUME_NAME) -> Any:
    modal = require_modal()
    return modal.Volume.from_name(name, create_if_missing=True)


def get_secret(name: str = SECRET_NAME) -> Any:
    modal = require_modal()
    return modal.Secret.from_name(name)

