# -*- coding: utf-8 -*-
"""Portable path resolution utilities for the open-science repository."""
import os

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_CFG_PATH = os.path.join(REPO_ROOT, "configs", "baseline.yaml")


def resolve_project_root(cfg):
    """Resolve project root relative to REPO_ROOT unless an explicit directory exists."""
    raw = str(cfg.get("paths", {}).get("project_root", ".")).strip()
    if raw in ("", ".", "./"):
        return REPO_ROOT
    cand = raw if os.path.isabs(raw) else os.path.abspath(os.path.join(REPO_ROOT, raw))
    return cand if os.path.isdir(cand) else REPO_ROOT


def resolve_raw_data_dir(cfg):
    """Resolve raw DT-CARGO v2 telemetry directory (DT_CARGO_RAW_DIR env var takes priority)."""
    env_dir = os.environ.get("DT_CARGO_RAW_DIR", "").strip()
    if env_dir:
        return os.path.abspath(env_dir)
    raw = str(cfg.get("paths", {}).get("raw_data_dir", "./data_raw/dt_cargo_v2")).strip()
    return raw if os.path.isabs(raw) else os.path.abspath(os.path.join(REPO_ROOT, raw))
