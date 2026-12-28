"""Download NVD, EPSS and KEV archives."""

from pathlib import Path

from vulnprioritize.data import NVDClient, EPSSClient, KEVClient
from vulnprioritize.data.snapshots import build_snapshots
import yaml


def main(config_path: str = "configs/default.yaml"):
    cfg = yaml.safe_load(Path(config_path).read_text())
    nvd = NVDClient()
    epss = EPSSClient()
    kev = KEVClient()

    # Pre-warm the caches for all snapshots
    for tau in cfg["snapshots"]:
        print(f"Fetching EPSS for {tau} ...")
        epss.daily(tau)

    print("Fetching KEV catalog ...")
    kev.catalog()

    print("Warming NVD cache for the earliest snapshot ...")
    list(nvd.iter_cves_published_before(cfg["snapshots"][0]))

    print("Done. Data cached under data/.")


if __name__ == "__main__":
    main()