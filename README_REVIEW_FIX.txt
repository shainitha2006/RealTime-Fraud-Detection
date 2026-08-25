REVIEW DISTRIBUTION FIX

This version is based exactly on FraudWithLive_Aug20_REFERENCE_STYLE_INVESTIGATION_FIXED.

The only scoring change adds a small model-derived MEDIUM/REVIEW calibration band when
XGBoost fraud probability is elevated but remains below the tuned fraud threshold.
Existing high-risk BLOCK rules and the 0-30 APPROVE / 31-70 REVIEW / 71-100 BLOCK
bands remain unchanged.

No fake REVIEW labels are injected.
