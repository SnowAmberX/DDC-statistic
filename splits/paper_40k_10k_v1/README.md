# Frozen DDC paper split v1

Use the same [10,000 test works](../../data/paper_40k_10k_v1/test.csv) for all models. The [training file](../../data/paper_40k_10k_v1/train.csv) contains 40,000 works. Both use the six fields of the cleaned release. For text classification, supply only `Title` and `abstract` to the classifier. Keep `DDC` as a string so that leading zeros survive. The 26 [catalogue-verified books](../../data/cleaned_v3_1/catalogue_verified.csv) remain a separate targeted evaluation.

| Set | Works | Three-digit classes | AG News matches |
| --- | ---: | ---: | ---: |
| Training | 40,000 | 899 | 1 |
| Common test | 10,000 | 893 | 0 |

The training set incorporates all 35,351 original training places and all 3,000 places previously proposed for validation. A further 1,648 works come from the remaining source pool and one from reviewed AG News. No independent validation partition was created. Reserve model and prompt selection for training-side data. The main test contains between 1 and 16 works per represented class. The [per-class table](../../data/paper_40k_10k_v1/per_class.csv) lists actual counts, including zero counts.

## Review of the DDC 500 news candidates

The screening population was 9,322 eligible works identified as AG News with upstream code `500`. The code in [ag_review.py](ag_review.py) ranks broad or interdisciplinary science clues in the title and abstract first, general science terms in titles next, and uses a seeded SHA-256 ordering within each tier. The first 28 distinct works formed the targeted review queue. Its acceptance rate describes that queue only.

For each candidate, the review used the complete title and abstract in the clean release, the source workbook coordinate, the original AG News coordinate, and the historical label provenance. All 28 have official AG News topic Sci/Tech, which is broader than the three-digit DDC code. The criterion was support for `500` at section level, including its decimal subdivisions. Science education, policy, museums, and questions about individual disciplines also occur in science news and can belong elsewhere. The governing classification reference is the [OCLC DDC schedule for 500](https://www.oclc.org/content/dam/oclc/webdewey/help/500.pdf).

The [item-level review](../../data/paper_40k_10k_v1/ag500_review.csv) records one inclusion, 21 exclusions and six uncertain decisions. The inclusion is Michael Hopkin’s report from the British Association’s Festival of Science. The published introduction matches the archived AG News text. The original article reports findings in planetary science, nutritional genomics and clinical medicine across multiple days. The training sample uses the upstream title and abstract verbatim. This is a content-based adjudication by the assistant; OCLC supplies the classification scope. [Original Nature report](https://www.nature.com/news/2004/040906/full/news040906-6.html)

The frozen [decisions](ag500_decisions.csv) identify each reviewed work, its outcome, rationale, and any additional source used. These decisions let others reproduce the release offline. The other 27 news places returned to the general expansion pool. After subtitle quarantine, code `500` has 21 training works and four test works.

## Work selection

1. Verify the signed-off [quota table](approved_quotas.csv) and the [v3.1 cleaned corpus](../../data/cleaned_v3_1/manifest.json) from commit `6cef354177e824f541bff2437f3119cd5bc07387`. Each input row represents one previously resolved work group.
2. Screen all 197,747 source titles together with the 26 reserved catalogue titles before drawing either partition. If a normalized title occurs both on its own and with a nonempty colon-delimited subtitle, quarantine every ordinary work in that bucket, across all DDC codes and sources. The screen reuses the cleaning normalizer for articles, accents, catalogue bylines and format qualifiers. It does not require comparable synopsis lengths or wording. The [quarantine ledger](../../data/paper_40k_10k_v1/subtitle_quarantine.csv) lists 3,626 ordinary works and their normalized main titles. A shared title can describe distinct books, so the entries are held for review without asserting that every pair is the same work. Different subtitles with no bare-title counterpart are outside this particular screen.
3. Reserve the common test quota per three-digit class using only works marked `other` by the clean release. That marker means the work did not match the pinned AG News reference. The test draw is independent of the news review outcome.
4. Combine the original training and folded validation quotas. Add admitted news to `500`, then distribute the remaining expansion places by filling the smallest train counts first, subject to available works. Equal counts use the approved `ddc-train-40k-v1:` class-hash order. Both endpoints are verified against the original population. After quarantine, retain each planned training place wherever capacity allows, giving priority to original training, then folded validation, then expansion. Move only the 239 unfillable places to eligible classes with the smallest training totals, using the same tie break. All per-class test quotas and all global stage totals are preserved. The historical AG News decisions remain auditable and an admitted work must also clear the subtitle screen.
5. Within each class, draw the common test, original training, folded validation and additional other-source works in that order, each time from the remaining works. Group by representative source file and abstract word-count quartile, order works by a stage-specific seeded hash within each stratum, and take evenly spaced positions with a seeded offset. This preserves representation across those observable strata. Source files and abstract length are proxies for content variety. The [assignment ledger](../../data/paper_40k_10k_v1/assignments.csv) gives the split and selection stage of every work. The earlier quota proposals assigned counts only.

## Reproduce and verify

From the dataset repository root, use Python 3.12 or later. The split builder uses the standard library and the checked-in cleaned corpus. The optional near-duplicate audit also uses the repository’s C++17 matcher and `c++` (set `CXX` to choose another compiler).

```sh
python3 splits/paper_40k_10k_v1/verify.py --near
python3 splits/paper_40k_10k_v1/build.py --output /tmp/ddc-paper-rebuilt-v1
python3 splits/paper_40k_10k_v1/verify.py --release /tmp/ddc-paper-rebuilt-v1
diff -qr data/paper_40k_10k_v1 /tmp/ddc-paper-rebuilt-v1
python3 -m unittest discover -s splits/paper_40k_10k_v1
python3 -m unittest discover -s splits/paper_40k_10k_v1 -k partial_news
```

This freeze supersedes the split at `77e16b7`. The changed sampling pools also change the seeded draw. Of the previous 10,000 common test IDs, 2,774 are still in the common test set. Use the revised manifest digest to identify results from this freeze.

Choose a fresh output directory. The builder refuses to overwrite an existing freeze. Expected verification output is `Verified 40,000 training works, 10,000 common test works and 26 reserved catalogue works.` A matching rebuild produces an empty diff.

The [frozen manifest](../../data/paper_40k_10k_v1/manifest.json) pins input and output SHA-256 values. Its [digest](manifest.sha256) is checked before verification. Verification reconstructs the subtitle quarantine from all source and catalogue titles, checks its ledger, and rejects any selected quarantined work. It compares every exported work with the source release, reconciles class/stage counts, checks original-group membership and checks that the train, common test and reserved catalogue sets have disjoint normalized titles and abstracts. The additional near check found zero cross-set abstract pairs sharing at least 20 distinct five-word sequences with at least 80% containment of the smaller set. These tests measure the specified forms of overlap.
