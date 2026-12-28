from pathlib import Path
import yaml

from vulnprioritize.data.snapshots import build_snapshots
from vulnprioritize.data import NVDClient, EPSSClient, KEVClient, AllowList


def main(config_path: str = "configs/default.yaml"):
    cfg = yaml.safe_load(Path(config_path).read_text())
    build_snapshots(
        snapshots=cfg["snapshots"],
        horizon_months=cfg["horizon_months"],
        nvd=NVDClient(),
        epss=EPSSClient(),
        kev=KEVClient(),
        allowlist=AllowList(),
        out_dir="data/snapshots",
    )


if __name__ == "__main__":
    main()