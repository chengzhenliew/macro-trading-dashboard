"""Run ingestion: ``uv run python -m regime.ingest.run [--sources ...] [--no-refresh]``."""

from __future__ import annotations

import argparse
import logging
import sys

from regime.ingest import cftc, fomc, fred, naaim, prices
from regime.store import Store

MODULES = {"fred": fred, "prices": prices, "cftc": cftc, "naaim": naaim, "fomc": fomc}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sources", default=",".join(MODULES),
                   help=f"comma-separated subset of {','.join(MODULES)}")
    p.add_argument("--no-refresh", action="store_true", help="use cached raw data only")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    failed = []
    with Store() as store:
        for name in args.sources.split(","):
            try:
                MODULES[name].ingest(store, refresh=not args.no_refresh)
            except Exception as exc:  # noqa: BLE001 - report every failed source
                logging.error("%s failed: %s", name, exc)
                failed.append(name)
    if failed:
        logging.error("Failed sources: %s", failed)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
