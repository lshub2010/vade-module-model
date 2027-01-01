"""`python -m model_module` — the only entry point."""

from __future__ import annotations

from .server import main


def run_public_profile(raw: bytes) -> int:
    """D112 local bootstrap only. No file, environment or CLI selects a profile."""
    from .provider import managed_client
    from .server import build_app

    # Parse before building the application: no transient unconfigured route
    # and no dynamic swap while a previous provider is serving a turn.
    client = managed_client(raw)
    return build_app(client=client).run([])


if __name__ == "__main__":
    raise SystemExit(main())
