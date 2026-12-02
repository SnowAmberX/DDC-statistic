# Cleaned DDC corpus v3.1

The [ordinary corpus](../data/cleaned_v3_1/works.csv.gz) contains one representative per accepted work. The [class counts](../data/cleaned_v3_1/per_class.csv) enumerate all 1,000 three-digit codes, including those with zero works. Read `DDC` as text to preserve leading zeros.

| Population | Records |
| --- | ---: |
| Original rows from 97 source tables | 436,378 |
| Rows that entered work grouping | 343,113 |
| Ordinary works across 899 populated classes | 197,747 |
| Of these, fingerprint-matched to AG News | 86,985 |
| Of these, from other or unidentified sources | 110,762 |
| Catalogue-verified books reserved separately | 26 |

The ordinary file contains `work_id`, `source_id`, `DDC`, `Title`, `abstract` and `source`. Use the title and abstract as classifier inputs. `source_id` locates the representative row by path, sheet and record. The AG News flag identifies a matching news article. Its three-digit DDC label comes from the upstream DDC data. AG News provides its own four topic labels. The ordinary file includes all eligible news records before sampling, and the published class frequencies reflect this choice.

## Rebuild from the upstream tables

Start in a full Git clone of this dataset repository. The builder reads the CSV and Excel imports and the language-identification model directly from [source commit 84ac373](https://github.com/Jerry-poor/DDC-statistic/tree/84ac373ef48816e66566b35133cb40251373031f/data/data_merge). It also reads the checked-in [reference files](reference/) for catalogue decisions, DDC labels, work identifiers and AG News fingerprints. Once the dependencies and Git history are available, the build runs offline.

The published build used Python 3.12.13, the three Python packages pinned in `requirements-raw.txt`, Git and a C++17 compiler. The compiler defaults to `c++` and can be selected with `CXX`. From the repository root, use a fresh output path for each build.

```sh
uv venv --python 3.12.13 .venv
uv pip install --python .venv/bin/python -r cleaning/requirements-raw.txt
.venv/bin/python cleaning/build.py --upstream . --output /tmp/ddc-clean-v3-1
.venv/bin/python cleaning/verify.py --release /tmp/ddc-clean-v3-1
diff data/cleaned_v3_1/manifest.json /tmp/ddc-clean-v3-1/manifest.json
```

Expected verification output is `Verified 197,747 works, 899 classes, 26 catalogue records and 436,378 source rows.` The manifest records the runtime, raw Git revision, reference and code hashes, and decoded output SHA-256 values. For matching runtimes the two manifests should be identical. To check the downloaded release directly, run `python3.12 cleaning/verify.py` from the repository root.

Run the cleaning tests, or one targeted check, from the same directory.

```sh
.venv/bin/python -m unittest discover -s cleaning/tests
.venv/bin/python -m unittest discover -s cleaning/tests -p test_work_export.py
```

## Cleaning and provenance

1. Read fields by header, retain the original DDC text and spreadsheet type or formatting, and record parsing problems. Single-digit codes of uncertain depth from batches 80–83 go to quarantine. Shallow labels can help link records to the same work. Only a supported three-digit label can supply a representative.
2. Normalize display markup and documented publisher or news-wire boilerplate. Screen for damaged text, missing fields, short descriptions, language, exposed catalogue labels and upstream AI-generation flags. The [row ledger](../data/cleaned_v3_1/source_rows.csv.gz) records hard exclusions and separate quality flags. A flag can remain on an accepted work, for example when a description ends in an ellipsis.
3. Group source records using text fingerprints, title and abstract comparisons, near duplicates, news coordinates and reviewed catalogue aliases. Quarantine conflicting DDC evidence, unresolved work matches and unsupported label mappings. Choose one deterministic representative from each admitted group. The [group ledger](../data/cleaned_v3_1/group_members.csv.gz) records the outcome, reason and representative for each grouped source row.
4. Preserve identifiers used in the preceding cleaned version with a [work ID crosswalk](reference/work_id_aliases.csv.gz). Its key is the smallest original title-and-abstract fingerprint in the group. The separate [identity review list](reference/unresolved_groups.csv) keeps three previously ambiguous groups in quarantine. Stable identifiers allow work-level comparisons across corpus versions.
5. Keep the 50 manually reviewed works apart from the ordinary corpus. The [26 verified books](../data/cleaned_v3_1/catalogue_verified.csv) carry their catalogue IDs and evidence URLs. The [review decisions](reference/review.csv) also account for the remaining 24. A positive catalogue check applies to the identified book and label. Labels in the ordinary corpus generally retain their upstream attribution.

The [source inventory](../data/cleaned_v3_1/source_inventory.json) lists Git blob IDs, tables, header mappings and input counts. The [summary](../data/cleaned_v3_1/summary.json) reports exclusions, group outcomes and source totals. The additional evidence tables name source rows involved in label conflicts, marked AI text matches, dictionary reviews and catalogue decisions. In the provenance tables, `ag_official_split` and `ag_row` locate the original AG News article. Experimental partitions and per-class sampling belong to a subsequent release.
