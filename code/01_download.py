"""Download NHANES XPT files and the NCHS public-use linked mortality file.

Targets cycles 1999-2014 (mature mortality follow-up via the 2019 LMF release).
All sources are publicly downloadable from CDC; no credentialing required.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import sys
import time
import urllib.request
from pathlib import Path

CYCLES = [
    ("1999-2000", "1999", ""),
    ("2001-2002", "2001", "_B"),
    ("2003-2004", "2003", "_C"),
    ("2005-2006", "2005", "_D"),
    ("2007-2008", "2007", "_E"),
    ("2009-2010", "2009", "_F"),
    ("2011-2012", "2011", "_G"),
    ("2013-2014", "2013", "_H"),
]

# Component -> base file stem. Some components don't exist in early cycles;
# we treat 404s as missing and let the preprocessor handle it.
COMPONENTS = [
    "DEMO",   # demographics
    "BMX",    # body measurements
    "BPX",    # blood pressure (exam)
    "TCHOL",  # total cholesterol
    "HDL",    # HDL cholesterol (may be combined with TCHOL in earlier cycles)
    "TRIGLY", # triglycerides / LDL
    "GLU",    # plasma fasting glucose
    "GHB",    # glycohemoglobin (HbA1c)
    "BIOPRO", # standard biochemistry
    "CBC",    # complete blood count
    "CRP",    # C-reactive protein (1999-2010)
    "SMQ",    # smoking questionnaire
    "ALQ",    # alcohol use questionnaire
    "MCQ",    # medical conditions
    "DIQ",    # diabetes
    "BPQ",    # blood pressure & cholesterol Q
    "PAQ",    # physical activity
]

NHANES_BASE = "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public"
MORT_BASE = "https://ftp.cdc.gov/pub/Health_Statistics/NCHS/datalinkage/linked_mortality"


def url_for(cycle_dir: str, component: str, suffix: str) -> str:
    return f"{NHANES_BASE}/{cycle_dir}/DataFiles/{component}{suffix}.xpt"


def mort_url(cycle: str) -> str:
    return f"{MORT_BASE}/NHANES_{cycle.replace('-', '_')}_MORT_2019_PUBLIC.dat"


def fetch(url: str, dest: Path, min_bytes: int = 1024) -> str:
    """Download to dest atomically. Returns 'ok', 'skip', or 'fail:<reason>'."""
    if dest.exists() and dest.stat().st_size > min_bytes:
        return "skip"
    tmp = dest.with_suffix(dest.suffix + ".part")
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "moe-ebm-research/1.0"})
        with urllib.request.urlopen(req, timeout=60) as r:
            data = r.read()
        if len(data) < min_bytes:
            return f"fail:too_small({len(data)})"
        tmp.write_bytes(data)
        tmp.rename(dest)
        return "ok"
    except Exception as e:
        return f"fail:{type(e).__name__}:{e}"


def main(outdir: str) -> None:
    out = Path(outdir)
    (out / "xpt").mkdir(parents=True, exist_ok=True)
    (out / "mort").mkdir(parents=True, exist_ok=True)

    log = []
    for cycle, ydir, suf in CYCLES:
        for comp in COMPONENTS:
            url = url_for(ydir, comp, suf)
            dest = out / "xpt" / f"{comp}{suf}.xpt"
            status = fetch(url, dest)
            log.append((cycle, comp, status, url))
            print(f"[{cycle}] {comp}{suf:>3}: {status}")
        # mortality
        murl = mort_url(cycle)
        mdest = out / "mort" / f"MORT_{cycle.replace('-', '_')}.dat"
        status = fetch(murl, mdest)
        log.append((cycle, "MORT", status, murl))
        print(f"[{cycle}] MORT     : {status}")
        time.sleep(0.2)

    with (out / "download_log.tsv").open("w") as f:
        f.write("cycle\tcomponent\tstatus\turl\n")
        for row in log:
            f.write("\t".join(map(str, row)) + "\n")

    n_ok = sum(1 for _, _, s, _ in log if s in ("ok", "skip"))
    print(f"\nFetched {n_ok}/{len(log)} files. Log: {out / 'download_log.tsv'}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default="data/nhanes_raw")
    main(ap.parse_args().outdir)
