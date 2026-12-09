# Reproducibility deposit

Paper: "Accuracy–Coverage Trade-offs in Urban Prosperity Assessment under Data Scarcity: A Spatiotemporal Simulation Framework" (ICCAE-18 submission).

Prepared 9 December 2026. The deposit is plain text throughout: Python, CSV, JSON and Markdown, all UTF-8. There is no office document, no PDF and no compiled file in it.

Every number printed in the paper that comes from the simulation can be regenerated from this tree, with the exceptions listed in section 8 and the external source in section 9.

## 1. What is here

- `01_generator/`: the three generators, as run.
- `02_scripts/`: the scripts that produce every printed number.
- `03_results/`: every result file the paper's numbers are read from, kept as produced.
- `04_alexandria/`: the external city records that Table 8 uses, as two derived CSVs, plus the source workbook converted to one CSV per sheet.
- `05_workbook/`: the corrected-numbers workbook (the paper's tables in one file), converted to one CSV per sheet.
- `06_reimplementation/`: a second implementation of the protocol, written from the paper text alone, with its own README. It does not reproduce the paper's numbers; section 11 says where the gap sits.
- `MANIFEST.md`: every file with its size and MD5.

## 2. Layout

    01_generator/                    3 files   the three generators
    02_scripts/                     15 files   every script that produces a printed number
    03_results/                     24 files   archived run, variant A, crossing, omission, cap, paired runs
       archived/                                the delivered run: simcity.csv, results, per-replication, class means, summary
       variantA/                                the same outputs for the corrected generator
       crossing/                                the crossing contrasts, both generators
       omission/                                the omission sweep, both generators (retained; see section 8)
       cap/                                     the section 4.5 cap sweep, corrected and original generators
    04_alexandria/                   2 files   the two derived CSVs behind Table 8
       master_workbook/              24 files   the external workbook, one CSV per sheet
    05_workbook/                    10 files   the corrected-numbers workbook, one CSV per sheet
    06_reimplementation/             9 files   the second implementation written from the paper text
    README.md, MANIFEST.md                    this file and the file manifest

89 files, about 91 MB in total; `MANIFEST.md` gives every file's exact byte count and MD5. `04_alexandria/master_workbook/Master.csv` alone is 78 MB of that; drop it and the deposit is about 16 MB. It is the full extracted indicator database and can go if a repository has an upload limit, because the two derived CSVs in `04_alexandria/` are what the paper's Table 8 numbers are counted from.

## 3. Environment

    Python 3.10.12
    numpy 2.2.6

No other dependency is needed to reproduce a result. The tools used to build the paper and the workbook (python-docx, openpyxl) are not part of this deposit and are not needed for the results.

All commands below assume the working directory holds the generator named.

## 4. Seeds and design constants

    SEED = 20261207                     (01_generator/simcity.py)
    per-replication seed                SEED + 100000*(ord(scenario)-64) + rep, rep = 0..999
    replications                        1000
    years                               2000-2024, target years 2014 and 2024
    N_CITY = 1200, DESIGN_EFFECT = 2.0
    scenarios                           A-E as declared in SCEN

Both variants change only the measurement noise function, so every random draw is identical across the original and the variants: any difference between two runs is the noise model alone.

## 5. The generators

    01_generator/simcity.py            as delivered, md5 6c462c043c56f6bca73e4c727a3b30be
    01_generator/simcity_variantA.py   corrected noise model for the 0-1 indicator CPI-UGL-1.2,
                                       md5 80f921aa4935ef34ddf2bd912a395f0f
    01_generator/simcity_variantB.py   variant A plus Days to Start treated as count-like,
                                       md5 159dfc1ffc0b4d8df1da72d54f9fdf8b

Variant A replaces meas_sd for CPI-UGL-1.2 with sqrt(p(1-p)/n_eff*DE) on the 0-1 proportion scale. The diff against the original is ten lines: a replacement function meas_sd2 (proportion-scale sd for CPI-UGL-1.2, else the original meas_sd) and the one call site that uses it. Every other line is byte-identical.

## 6. Commands

    python3 simcity.py                     writes sim/ with simcity.csv, simcity_results.csv,
                                           simcity_by_class.csv, simcity_reps.csv, simcity_summary.json
    python3 decomp.py                      writes decomp.json (edit the path), prints the decomposition table
    python3 arms.py                        four-arm table, writes results3/ (edit OUT)
    python3 cross2.py 1000                 crossing contrasts, writes cross2.json
    python3 class_means_per_replication.py simcity.py 1000
    python3 omission_sweep.py simcity.py out.json
    python3 two_by_two.py simcity_variantA.py asm 1000     one 2x2, five rows, coverage and institutional
    python3 run_pair_asm.py simcity_variantA.py asm 0,20,40,60 out.json   omission sweep, fixed arm on the assembly
    python3 paired_arms_and_omission.py simcity.py
    python3 fixed_arms_probe.py simcity.py
    python3 paired_differences_and_class_means.py
    python3 cap_sweep.py 1000 AE --tag variantA        cap sweep, writes 03_results/cap/cap_variantA_1000.json
    python3 cap_sweep.py 1000 AE --generator simcity.py --tag original   same sweep on the original generator

A few scripts carry a placeholder output path beginning `/tmp/`; edit it before running. No other edit is needed.

## 7. Number-to-script map

| Printed item | Script | Command | Output | Column |
|---|---|---|---|---|
| Table 1, 2 and 4 (operations, class windows, computational specifications) | simcity.py | none | source | m3, m4a, t_est, IND declarations |
| Table 3 (scenarios) | simcity.py | none | source | SCEN |
| Table 5 (comparator definitions M0-M4C) | simcity.py | none | source | method functions m3, m4a, m4b, m4c, m0 |
| Table 6 (19 indicators) | simcity.py | none | source | IND, lines 70-190 |
| Table 7, all four arms and M3 | two_by_two.py | python3 two_by_two.py simcity_variantA.py asm 1000 | two_by_two_asm.json | cpi, cov, inst |
| Table 7, city-series alternative | two_by_two.py | python3 two_by_two.py simcity_variantA.py city 1000 | two_by_two_city.json | cpi, cov, inst |
| Table 8 (city records applied to seven target years) | external | none | 04_alexandria | see section 9 |
| Table 9 | simcity.py | python3 simcity.py | sim/simcity_results.csv | mae, coverage |
| Table 10 | simcity.py | python3 simcity.py | sim/simcity_results.csv | mae_common |
| Table 11 | class_means_per_replication.py | python3 class_means_per_replication.py simcity.py 1000 | stdout | per-replication class mean |
| Table 11, pooled alternative | simcity.py | python3 simcity.py | sim/simcity_by_class.csv | mae (pooled, see section 10) |
| Table 12(a) | simcity.py | python3 simcity.py | sim/simcity_results.csv | cpi_avail, cpi_zero |
| Table 12(b) | simcity.py | python3 simcity.py | sim/simcity_reps.csv | paired differences over reps |
| Table 13 (the decomposition of Table 12(a)) | decomp.py | python3 decomp.py | decomp.json | total, est, constr |
| The crossing contrasts in section 4.3 (0.49, 0.97, 0.86, 0.59, 2.20; 0.45, 0.30, 0.47, 0.79, 1.09) | cross2.py | python3 cross2.py 1000 | crossing/cross2_original.json, cross2_variantA.json | pair M3-AF, M4A-AF, M3-FA |
| The gain percentages in section 4.3 (3%, 40%, 23%, 15%, 34%) | simcity.py | python3 simcity.py | sim/simcity_results.csv | cpi_avail of M4A and M3 |
| The repetition shares in section 4.3 (42% to 64%) | simcity.py | python3 simcity.py | sim/simcity_reps.csv | count of reps with cpi_avail(M4A) < cpi_avail(M3) |
| The paired standard errors in sections 4.3 and 4.5 | paired_arms_and_omission.py | python3 paired_arms_and_omission.py simcity.py | paired_arms_and_omission_variantA.json | per-scenario paired d and se |
| The zero-fill pair in section 4.3 (1.269, 6.527) and the 0.599-point spread in section 4.1 | simcity.py | python3 simcity.py | sim/simcity_results.csv | cpi_avail and cpi_zero for M4A; cpi_avail for M4A to M4C |
| The cap figures in section 4.5 (4.87 to 2.70 and 3.36 to 2.20; 1.99 and 2.18 at 51.9% and 68.9%; composite 1.29, 1.46, 1.27 against 2.36, 4.05, 2.77; adaptive coverage 86.7%, 85.0%, 87.1%; fixed coverage 73.8%, 52%, 69%) | cap_sweep.py | python3 cap_sweep.py 1000 AE --tag variantA | cap/cap_variantA_1000.json | percase M3 and M4A, composite_m3, cov |

The archived outputs of each of these runs are in `03_results/`, so a number can be checked without rerunning anything.

## 8. What cannot be regenerated from this deposit

1. The fixed-selection rows of Table 7 and the fixed column of the decomposition table as they were printed in an earlier draft (1.466, 1.245, 88.5%, 12.63; and 1.371, 1.374, 1.372, 1.429). The script that produced those draft figures is not held. The definition they came from has been reconstructed and is stated in the paper: institutional indicators estimated in the fixed arms from the published city series alone. Under that definition the original generator gives 1.476 and 1.257 at 98.4% and 88.1% coverage, within 0.01 and 0.3 of a point of the draft figures. The paper prints the assembly definition for all four arms, and this deposit produces it; the city-series 2 by 2 is here too, so either can be restored without a new run.
2. The figures the paper quotes from the independent re-implementation (2.61 and 1.71 points). That implementation is included as `06_reimplementation/`, and both figures reproduce from it: `driver.py` gives 2.610 and `run4.py` gives 1.711. It does not reproduce the paper's own numbers, and section 11 states the gap and where it sits. The institutional-class figures it reports (4.74 under M3 in scenario A) fall inside the 4.7 to 6.2 range the paper quotes from it.
3. The omission-levels table printed in an earlier draft is not in the paper and is not regenerated here as a table. Its result files are retained unchanged in `03_results/omission/` (`loss_original.json`, `loss_variantA.json`) with the fixed column in `pairs_asm_0_20.json` and `pairs_asm_40_60.json`, so the sweep remains reproducible from them exactly as before; it is simply not printed.

Nothing else in the paper is unreproducible from this deposit.

## 9. External source, not simulation

    Table 8, and the data-admissibility audit
    04_alexandria/iccea18_alex_windows_detail-6643e8d3.csv
    04_alexandria/iccea18_alex_windows_drivers-e94304ac.csv
    04_alexandria/master_workbook/    (the source workbook, one CSV per sheet)

The city counts (59 of 62 indicators, 6 of 58 and 12 of 58 available at 2014 and 2024) are derived from the master workbook. The workbook and the two derived CSVs are included; the counting script is not, so those figures are checked against the workbook rather than regenerated by a script.

## 10. Two bases for the same quantity

`simcity_by_class.csv` pools every case error into one mean per scenario, method and class. Table 11 prints the mean over replications of the per-replication class mean, which is what `class_means_per_replication.py` computes. For scenario A institutional the two are 12.418 and 12.635 on the original generator. Any class number quoted from this deposit must say which basis it uses.

## 11. The second implementation

`06_reimplementation/` holds a second implementation of the simulation protocol, written from sections 2 to 4 of the paper without the original code and without any output of it. It exists so that a reader can see, by running it, how much of the reported result the protocol fixes and how much is decided by details the paper leaves open.

- It needs Python 3 and numpy only. No data files, no network access, no compiled extension, no local state. Every script writes into the directory named by the environment variable `OUT`.
- `driver.py` reproduces 2.610 and `run4.py` reproduces 1.711, each in under a minute on one core (42.7 s and 54.2 s measured on the machine that prepared this deposit).
- It does not reproduce the paper's numbers. Scenario A under M4A: composite error 1.711 against the paper's 1.269, per-value error 2.832 against 3.119, coverage 80.6% against 87%. The widest divergence is the institutional class, where under M3 the second implementation reports 4.74 against the paper's 1.76. This is the gap the paper itself reports in section 4.7: its own text says the independent implementation did not reproduce the result. The deposit does not imply agreement anywhere.

Three ambiguities in the paper moved the figure. One line each:

1. Whether the spatial operations are applied at the target year or to a dense per-year assembled series.
2. Whether the per-indicator volatility is absolute units or a percentage of the indicator's level.
3. Where the two institutional indicators sit relative to the other seventeen, which decides what abstaining on them costs.

`06_reimplementation/` uses none of the rest of the deposit: its scripts import nothing from `01_generator/` or `02_scripts/` and read no file from `03_results/`, `04_alexandria/` or `05_workbook/`. Everything in those directories belongs to the paper's own numbers; everything in `06_reimplementation/` belongs to the second implementation and to its own. A reader can therefore tell which side of the gap each artefact sits on.

The one edit made to the reimplementation for this deposit: it writes to `$OUT` instead of to absolute paths. No computation changed, and both headline figures reproduce exactly. The module docstrings are as written, interpretation notes included. `06_reimplementation/README.md` is the second implementation's own account of its files and its tables.

## 12. Format notes

- The two workbooks are included as CSV, one file per sheet, values rather than formulas. The single exception is 81 cells in `04_alexandria/master_workbook/Scores.csv`, which carry a formula that the source workbook never calculated; those cells are written as their formula text and begin with `=`.
- Provenance notes in the city workbook were normalised: notes that named the assistant which relayed values and decisions now say "the assistant" (2,462 cells), and notes that named the author now say "the author" (30 cells); 12 cells carried both. 2,504 cells across nine files were changed this way. No value, year, source name or date was altered, and the row and column counts of every file are unchanged.
- No file name or directory name in this deposit identifies anyone.

## 13. Licence

Licence terms are to be set by the copyright holders before this deposit is published. Nothing in the deposit as it stands grants a licence for reuse.
