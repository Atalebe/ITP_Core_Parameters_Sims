Script versioning policy:
- Use v1, v2, v3... only (no v1.1 / patch suffixes).
- A new "v" is created when:
  (a) statistical method changes,
  (b) estimator definition changes,
  (c) data selection changes,
  (d) output schema changes.
- Each script writes a JSON metadata header to results/ with:
  git commit hash, script version, timestamp, config hash, and input file hashes.
