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
