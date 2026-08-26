"""CPS ASEC 2023 (income year 2022) household-level table.

One row per interviewed household (H_HHTYPE = 1) in the lower 48 + DC, with
official-poverty person counts and demographics-only composition columns.
Every variable code below was verified against the official 2023 ASEC
public-use data dictionary (asec2023_ddl_pub_full.pdf, same census.gov
directory as the data); see data/notes/cps.md for the cited entries.

Key codings (from the dictionary):
- H_HHTYPE: 1 = Interview (2/3 = non-interview) -> keep only 1.
- HSUP_WGT: ASEC Supplement Final Weight, 2 implied decimals
  (example in dictionary: 255212 = 2552.12) -> divide by 100.
- POV_UNIV: 1 = in official poverty universe, 0 = not.
- PERLIS: poverty level of persons; -1 = not in universe, 1 = below
  poverty level, 2-4 = at/above poverty.
- A_EXPRRP: 1/2 = reference person (householder) with/without relatives.
- A_MARITL: 1/2 = married, civilian/AF spouse present.
- A_HGA: 39 = HS diploma, 40 = some college no degree, 41/42 = associate,
  43 = bachelor's, 44-46 = advanced.
- A_LFSR: 1 = working, 2 = with job not at work (0 = children/Armed Forces).
- PRDTRACE: 02 = Black only.  PEHSPNON: 1 = Hispanic.
- PRDISFLG: 1 = has a disability condition (universe: adult civilians,
  PRPERTYP = 2; children/AF are -1 = NIU).
- H_TENURE: 1 = owned or being bought.
"""

import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from povmap.paths import EXCLUDED_STATE_FIPS, PROCESSED, RAW

BASE_URL = "https://www2.census.gov/programs-surveys/cps/datasets/2023/march"
ZIP_URL = f"{BASE_URL}/asecpub23csv.zip"
DDL_URL = f"{BASE_URL}/asec2023_ddl_pub_full.pdf"

OUT_PARQUET = PROCESSED / "cps_households.parquet"

HH_COLS = ["H_SEQ", "H_HHTYPE", "GESTFIPS", "HSUP_WGT", "H_TENURE"]
PP_COLS = [
    "PH_SEQ",
    "A_AGE",
    "A_EXPRRP",
    "A_MARITL",
    "A_HGA",
    "A_LFSR",
    "PRDTRACE",
    "PEHSPNON",
    "PRDISFLG",
    "POV_UNIV",
    "PERLIS",
]

COMPOSITION_COLS = [
    "log_hh_size",
    "n_child",
    "n_elderly",
    "head_age",
    "head_educ_somecoll",
    "head_educ_ba",
    "head_employed",
    "single_parent",
    "head_black",
    "head_hisp",
    "own_home",
    "any_disab",
]


def _download(url: str, dest: Path, min_bytes: int) -> Path:
    if dest.exists() and dest.stat().st_size >= min_bytes:
        return dest
    with requests.get(url, stream=True, timeout=600) as resp:
        resp.raise_for_status()
        tmp = dest.with_suffix(dest.suffix + ".part")
        with open(tmp, "wb") as f:
            f.writelines(resp.iter_content(chunk_size=1 << 20))
        tmp.rename(dest)
    return dest


def fetch(raw_dir: Path | None = None) -> dict[str, Path]:
    """Download and unzip the ASEC 2023 CSVs and the data dictionary."""
    raw_dir = Path(raw_dir or RAW / "cps")
    raw_dir.mkdir(parents=True, exist_ok=True)
    zip_path = _download(ZIP_URL, raw_dir / "asecpub23csv.zip", 100_000_000)
    _download(DDL_URL, raw_dir / "asec2023_ddl_pub_full.pdf", 500_000)
    paths = {name: raw_dir / f"{name}23.csv" for name in ("hhpub", "pppub", "ffpub")}
    if not all(p.exists() and p.stat().st_size > 1_000_000 for p in paths.values()):
        with zipfile.ZipFile(zip_path) as zf:
            for name in ("hhpub23.csv", "pppub23.csv", "ffpub23.csv"):
                zf.extract(name, raw_dir)
    return paths


def build(raw_dir: Path | None = None) -> Path:
    paths = fetch(raw_dir)

    hh = pd.read_csv(paths["hhpub"], usecols=HH_COLS)
    # H_HHTYPE = 1 -> interviewed household (2 = Type A, 3 = Type B/C
    # non-interview; those have HSUP_WGT = 0 and no person records).
    hh = hh[hh.H_HHTYPE == 1].copy()
    hh["state_fips"] = hh.GESTFIPS.astype(int).astype(str).str.zfill(2)
    hh = hh[~hh.state_fips.isin(EXCLUDED_STATE_FIPS)]

    pp = pd.read_csv(paths["pppub"], usecols=PP_COLS)
    pp = pp[pp.PH_SEQ.isin(set(hh.H_SEQ))].copy()
    # The 2023 file has no nonpositive MARSUPWT/HSUP_WGT records among
    # interviewed households (verified; dictionary range floor is 0 only
    # for non-interviews), so no weight-based person drop is needed.

    age517 = pp.A_AGE.between(5, 17)
    pp["in_univ"] = (pp.POV_UNIV == 1).astype(int)
    pp["poor"] = (pp.PERLIS == 1).astype(int)  # PERLIS 1 = below poverty level
    pp["in_univ_517"] = (pp.in_univ & age517).astype(int)
    pp["poor_517"] = (pp.poor & age517).astype(int)
    pp["child"] = (pp.A_AGE < 18).astype(int)
    pp["elderly"] = (pp.A_AGE >= 65).astype(int)
    pp["disab"] = (pp.PRDISFLG == 1).astype(int)

    agg = pp.groupby("PH_SEQ").agg(
        hh_size=("A_AGE", "size"),
        u_cnt=("in_univ", "sum"),
        p_cnt=("poor", "sum"),
        u_cnt_517=("in_univ_517", "sum"),
        p_cnt_517=("poor_517", "sum"),
        n_child=("child", "sum"),
        n_elderly=("elderly", "sum"),
        any_disab=("disab", "max"),
    )

    # Householder = reference person: A_EXPRRP 1 (with relatives) or 2
    # (without relatives). Exactly one per interviewed household.
    head = pp[pp.A_EXPRRP.isin([1, 2])].set_index("PH_SEQ")
    if not head.index.is_unique:
        raise ValueError("multiple reference persons in a household")
    heads = pd.DataFrame(
        {
            "head_age": head.A_AGE,
            # A_HGA 40 = some college no degree, 41/42 = associate degrees.
            "head_educ_somecoll": head.A_HGA.isin([40, 41, 42]).astype(int),
            # A_HGA 43-46 = bachelor's or higher.
            "head_educ_ba": (head.A_HGA >= 43).astype(int),
            # A_LFSR 1 = working, 2 = with job not at work. Armed-forces
            # householders are code 0 and count as not employed here.
            "head_employed": head.A_LFSR.isin([1, 2]).astype(int),
            # Spouse present = A_MARITL 1 or 2.
            "spouse_present": head.A_MARITL.isin([1, 2]).astype(int),
            "head_black": (head.PRDTRACE == 2).astype(int),  # Black only
            "head_hisp": (head.PEHSPNON == 1).astype(int),
            "hh_id": head.index,
        }
    )

    out = (
        hh.set_index("H_SEQ")
        .join(agg, how="left")
        .join(heads.drop(columns="hh_id"), how="left")
    )
    if out.hh_size.isna().any():
        raise ValueError("interviewed household with no person records")

    out["hh_id"] = out.index
    out["weight"] = out.HSUP_WGT / 100  # 2 implied decimals per dictionary
    out["log_hh_size"] = np.log(out.hh_size)
    out["own_home"] = (out.H_TENURE == 1).astype(int)  # 1 = owned/being bought
    out["single_parent"] = ((out.spouse_present == 0) & (out.n_child > 0)).astype(int)

    cols = [
        "hh_id",
        "state_fips",
        "weight",
        "u_cnt",
        "p_cnt",
        "u_cnt_517",
        "p_cnt_517",
    ] + COMPOSITION_COLS
    out = out[cols].reset_index(drop=True).sort_values("hh_id")
    for c in ["u_cnt", "p_cnt", "u_cnt_517", "p_cnt_517", "n_child", "n_elderly"]:
        out[c] = out[c].astype(int)

    PROCESSED.mkdir(parents=True, exist_ok=True)
    out.to_parquet(OUT_PARQUET, index=False)
    return OUT_PARQUET


if __name__ == "__main__":
    path = build()
    df = pd.read_parquet(path)
    rate = (df.weight * df.p_cnt).sum() / (df.weight * df.u_cnt).sum()
    print(
        f"{len(df)} households, {df.state_fips.nunique()} states, "
        f"official poverty rate {rate:.2%} -> {path}"
    )
