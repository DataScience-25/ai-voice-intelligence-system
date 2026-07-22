"""Local entrypoint for the Dash application."""

from __future__ import annotations

from app.config.settings import settings
from app.dashboard.app import dash_app
from app.utils.logging import configure_logging


def main() -> None:
    configure_logging()
    dash_app.run(host=settings.app_host, port=settings.app_port, debug=settings.debug)


if __name__ == "__main__":
    main()

