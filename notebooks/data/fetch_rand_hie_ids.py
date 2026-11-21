"""Regenerate rand_hie_ids.csv: real person IDs and design variables for the RAND HIE extract.

statsmodels ships the RAND Health Insurance Experiment extract (20,190 person-years) used in
Cameron & Trivedi's textbook, but without person identifiers. The same 20,190 rows, in the same
order, are distributed with the R package sampleSelection (GPL >= 2) as `RandHIE`, which includes
`zper` (person identifier), `plan`, `site`, `year`, family size `num` and family `income`.

This script downloads that file from the CRAN mirror on GitHub, checks that its rows line up with
the statsmodels extract, and writes the identifier columns. Notebook 37 reads the CSV, so it runs
offline. Requires network access, `git` and `pip install pyreadr`.

Source: https://github.com/cran/sampleSelection/blob/master/data/RandHIE.rda
Original study: RAND Health Insurance Experiment, 1974–1982 (ICPSR 6439),
https://www.icpsr.umich.edu/web/ICPSR/studies/6439
"""
import pathlib, subprocess, tempfile
import numpy as np
import pyreadr
import statsmodels.api as sm

OUT = pathlib.Path(__file__).with_name("rand_hie_ids.csv")
with tempfile.TemporaryDirectory() as tmp:
    subprocess.run(["git", "clone", "-q", "--depth", "1", "https://github.com/cran/sampleSelection.git", tmp], check=True)
    r = pyreadr.read_r(str(pathlib.Path(tmp) / "data" / "RandHIE.rda"))
rand = next(iter(r.values())).reset_index(drop=True)
ext = sm.datasets.randhie.load_pandas().data
assert len(rand) == len(ext) == 20190
assert np.array_equal(rand.mdvis.values, ext.mdvis.values), "rows are not in the same order"
assert np.allclose(np.log(rand.coins.values + 1), ext.lncoins.values), "coinsurance does not line up"
cols = ["zper", "year", "plan", "site", "num", "income", "mdvis"]   # mdvis kept only to check row alignment
rand[cols].astype({"zper": int, "year": int, "plan": int, "site": int, "num": int, "mdvis": int}).to_csv(OUT, index=False)
print(f"wrote {OUT.name}: {len(rand):,} rows, {rand.zper.nunique():,} people")
