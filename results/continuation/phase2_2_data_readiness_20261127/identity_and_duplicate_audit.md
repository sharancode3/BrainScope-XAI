# Identity, linkage and duplicate audit

**File-level checks performed in Phase 2.2.** Compared normalized CSV paths with the four JPEG directories without reading pixels: 6,400 rows, 6,400 distinct paths and filenames, zero missing files and zero unlisted JPEGs. Inspected headers for all 135 CSVs and keys of 120 result JSONs; no trusted clinical identity or visit crosswalk identified. The loader joins paths to labels, not people to examinations. Unique filenames do not identify people.

**Hash check:** regrouped the saved `sha256` and `dhash` columns of the [6,400-row audit inventory](../../audit/file_inventory.csv) and compared with [historical group counts](../../audit/duplicate_groups.json). These are archived byte fingerprints, not newly computed test-image features. dHash is coarse: group by equal value, then count only groups spanning more than one split.

| Category | Observed count | Meaning |
|---|---:|---|
| Exact byte-level repeat groups / files in them | 0 / 0 | 6,400 distinct nonempty archived SHA-256 values. Not evidence of patient independence. |
| Cross-split candidate groups / member images | 543 / 3,620 | Equal coarse dHash only, out of 2,814 distinct dHash values overall. Not counts of duplicate pairs, scans or people. |
| Adjudicated visual duplicate groups from these candidates | 0 confirmed; 543 unresolved | No pixel comparison or clinical linkage adjudication here. Do not relabel or remove images. |
| Phase 1 images unresolved for patient, exam and series identity | 6,400 | Distinct patients, repeat patients, exams, visits, reconstructions and cross-site overlaps: unknown, not zero. |
| Phase 2 rows admitted / excluded after record-level screening | 0 / 0 | No authorized candidate records to screen. All 6,400 Phase 1 JPEGs remain outside the proposed patient cohort; none was deleted or removed from its original split. |

**Future check, only after authorization:** verify custodian-issued stable patient keys across visits and sites, unique exam-to-patient and series-to-exam parentage, and separate reconstructions of the same acquisition. Group all linked descendants together. Use file SHA-256 for byte repeats; quarantine conflicting ownership for custodian resolution. If authorized and relevant, compare candidate image arrays and geometry using the original series and review provenance; record whether exact repeat, alternative reconstruction, unresolved or unrelated. Visual similarity alone never establishes a common patient. Do not attempt cross-source re-identification. Require approved custodian linkage or documented disjoint recruitment; otherwise do not combine or claim independence. No candidate external release has been inspected for stable or unique keys.
