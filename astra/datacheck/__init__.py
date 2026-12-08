"""Compare two versions of ASTRA's raw input data without moving patient data.

The historic training data (AzureML) and the realtime feed (Databricks) cannot
be co-located, so the comparison runs in two steps:

1. **profile** — run once per environment on row-level data. Produces one JSON
   file of aggregates (counts, shares, histograms). See
   :func:`astra.datacheck.profile.profile_dataset` and
   :func:`astra.datacheck.privacy.write_profile`.
2. **compare** — run anywhere on two profile files. Produces a findings table
   and a report with flags. See
   :func:`astra.datacheck.compare.compare_profiles`.

CLI: ``python -m astra.datacheck {profile-historic,compare,self-test}``.

Import weight: ``sketch``, ``privacy``, ``compare`` and ``report`` need only
numpy and pandas. ``cohort``, ``loaders`` and ``profile`` import the existing
ASTRA data modules (no torch, no AzureML).
"""

import astra as _astra

if getattr(_astra, "__file__", None) is None:
    # A clone of the repository in a folder named "astra", sitting in the
    # working directory, is found before the package inside it. Python then
    # treats the repository folder as the package, and "astra.data" becomes
    # the repository's data folder instead of the code in astra/data.
    raise ImportError(
        "'astra' resolved to the repository folder, not to the package inside it "
        f"(found at: {list(getattr(_astra, '__path__', []))}). Restart Python and, before "
        "importing astra, put the repository root first on the path: "
        "sys.path.insert(0, '<path to the cloned repository>')."
    )
