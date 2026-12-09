# Phase 30 — Software supply chain security

## Implemented
- Dedicated mandatory CI supply-chain job: npm lockfile policy, npm high/critical advisory audit, CycloneDX frontend SBOM, Trivy tracked-source and candidate-image secret scanning, candidate backend image CycloneDX SBOM and high/critical OS/Python vulnerability scan. Scanner errors and vulnerabilities fail CI; CD already requires successful CI. No secret-scan report is published; only redacted status is retained.
- Check npm package source HTTPS registry identity and correctly sized SHA-256/384/512 integrity metadata. npm ci must still verify downloaded content. Reject tracked private env/key/inventory paths without logging values.
- Pin locally installed compatible direct requirements to tested environment versions, retaining existing exact pins. Firebase Admin was not installed locally and remains a minimum bound; requirements.in is an incomplete historical manifest, not a dependency lock. Torch direct CPU install now pins 2.12.0, matching local installed version; actual Linux CPU wheel build must be tested.
- Docker excludes additional local private inventories and key files; GitHub workflow defaults to read-only contents. Dependabot schedules weekly pip, npm, Docker and GitHub Actions updates; changes must pass CI and review.
- Build candidate with source SHA, record local image ID and archive SHA-256. These are integrity evidence, not signed provenance or proof that deployment webhook builds/uses the identical artifact. No registry publishing or signing configured. Full transitive Python lock with hashes, immutable base/service/scanner image digests, action commit SHA pinning and historical secret scanning remain open. Version-pinned scanner is Trivy 0.77.0; validate trusted registry/digest before production promotion.

## Local verification
Repository npm source/integrity and tracked secret-path checks passed. Regression suite: 28 passed in 3.38s (Phase 30, 29, 21). YAML parsed. npm advisory request did not complete and was stopped; no vulnerability verdict. Local pip-audit and Trivy executables not present. CI candidate image and scanner jobs not executed here; existing Docker access restrictions may prevent local execution. No CVE exemptions granted and no production mutation performed.

## Release policy
Block high/critical findings and any detected secrets; do not suppress scanner failures or use ignore-unfixed. Review medium/low findings separately. For historical leaks rotate/revoke exposed credentials before any history cleanup. Before launch require actual CI reports, inspect component inventory and fix vulnerabilities, generate hash-locked Linux dependencies and deploy the exact scanned digest with signed provenance. Do not treat local policy tests as CVE clearance.

Local npm offline CycloneDX generation succeeded: 998 components. Docker engine API attempted; named-pipe permission denied. SBOM is an inventory, not vulnerability clearance.
