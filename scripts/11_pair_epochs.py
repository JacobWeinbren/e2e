#!/usr/bin/env python
"""Link multi-epoch cache tiles (CHANGES #57).

Usage:  python scripts/11_pair_epochs.py /root/uk_prep [--overwrite]
Run AFTER 02_preprocess has built tiles for the extra years fetched by
scripts/10_fetch_epochs.sh.  Prints a coverage report.
"""
import sys
from e2e_dem_gf.data.pair_epochs import pair_epochs

if __name__ == "__main__":
    rootdir = sys.argv[1] if len(sys.argv) > 1 else "/root/uk_prep"
    ow = "--overwrite" in sys.argv
    rep = pair_epochs(rootdir, write=True, overwrite=ow)
    print(f"[pair] groups={rep['groups']}  linked={rep['linked']}  "
          f"single-epoch={rep['single_epoch']}  skipped={rep['skipped']}")
    print("[pair] tiles WITHOUT a prior keep working: the loader emits a "
          "masked sentinel and the temporal features are zeroed.")
