# Independent re-implementation of the ICCAE-18 simulation protocol

A second implementation of the simulation protocol described in sections 2, 3
and 4 of the paper "Accuracy-Coverage Trade-offs in Urban Prosperity
Assessment under Data Scarcity: A Spatiotemporal Simulation Framework",
written from the paper text alone. No other implementation of the protocol and
no output of one was read while it was written. Its purpose is to let a reader
see, by running it, how much of the reported result is fixed by the protocol
and how much is decided by details the paper leaves open.

## Files

| file | what it is |
|---|---|
| `reimpl.py` | First implementation: generator and estimator written from the paper alone, with my own constants. |
| `driver.py` | Driver for the first implementation: runs the five scenarios, summarises, writes `out_*.csv` and `out_main.json`. Imports `reimpl`. |
| `reimpl2.py` | Second pass: the same pipeline driven by the supplied generator parameter table (publication rates by class, sample sizes and design effect, AR(1) coefficients, scenario B/C/D mechanisms, blackout windows, election years). |
| `reimpl3.py` | Third pass: the full per-indicator parameter table (volatility, standardisation rule, base level), values carried in raw units and scored once when the error is computed. Imports `reimpl2`. |
| `run4.py` | Driver for the final configuration: volatility as a percentage of level, institutional series aligned per year, M1 carrying on the city series. Imports `reimpl3` and `driver`. |
| `arms.py` | First 2x2 (adaptive selection x abstention). Superseded by `arms2.py`; kept because its numbers are quoted in the comparison. |
| `arms2.py` | 2x2 with a common operation set for both arms. Also defines the fixed arm used by the sweep. |
| `sweep.py` | Omission-level sweep (20%, 40%, 60% and the published design). Imports `arms2`. |

`sim.py` from the same work was a merged copy of `reimpl.py` and `driver.py`
and is not needed here.

## Requirements

Python 3 and numpy (tested with numpy 2.x). Nothing else: no data files, no
network access, no compiled extensions, no local state. Every script writes its
output into the directory named by the environment variable `OUT` (default: the
current directory).

## How to run

```
export PYTHONPATH=$PWD
OUT=$PWD python3 -c "import driver; driver.main(1000)"    # first implementation, ~45 s
OUT=$PWD python3 run4.py                                   # final configuration, ~55 s
OUT=$PWD python3 arms2.py                                  # four arms, ~10 s
OUT=$PWD python3 sweep.py 20 40 60 design                  # sweep, ~25-45 s per level
```

Each script prints its results and writes JSON and CSV files into `OUT`.

## What it produces

The numbers below were produced by running exactly these files from an empty
directory, not from a stored cache.

First implementation (`driver.py`, `reimpl.py`), scenario A:

| method | composite error | per-value error (coverage) |
|---|---|---|
| M4A | 2.610 | 2.490 (88%) |
| M3 | 1.010 | 2.559 (100%) |

This is the reading quoted as 2.61.

Final configuration (`run4.py`), scenario A:

| method | composite error | per-value error (coverage) |
|---|---|---|
| M1 | 0.744 | 1.99 (97%) |
| M2 | 2.091 | 1.79 (70%) |
| M3 | 1.269 | 3.08 (98%) |
| M4A | 1.711 | 2.83 (81%) |
| M4B | 1.585 | 4.00 (89%) |
| M4C | 1.659 | 1.79 (76%) |

This is the reading quoted as 1.71. Institutional-class error under M3 is 4.74.

Four arms (`arms2.py`), scenario A: adaptive selection with abstention 1.711
(80.6% coverage), adaptive without abstention 1.211, fixed selection with
abstention 1.450 (91.8%), fixed without abstention 1.354.

## The three ambiguities that move the headline number

1. **Where the spatial operations are applied.** At the target year, or to a
   dense per-year assembled spatial series. The first implementation assembled
   the series and reported 2.610; from the second pass on, the operations are
   applied at the target year. The second pass also replaced my invented
   generator constants with the supplied table, so my runs do not separate
   these two changes: together they moved M4A in scenario A from 2.610 to
   1.696.
2. **The units of the per-indicator volatility.** Read as absolute units, the
   volatile indicator CPI-ES-1.2 (volatility 4.0 against an objective maximum
   of 10) swings 40 points on a 0-100 score scale, which cannot be right; read
   as a percentage of the indicator's level it swings 6.5. Effect on M4A in
   scenario A: 2.639 (absolute) against 1.717 (percentage).
3. **Where the two institutional indicators sit relative to the other
   seventeen**, which decides what abstaining on them costs. Left at their
   table levels, abstaining on both costs +0.512 points on the composite;
   aligned so that their score tracks the mean score of the other seventeen in
   every year, it costs +0.335. Effect on M4A in scenario A: 1.717 against
   1.711; on the institutional-class error under M3: 6.22 against 4.74.

## Limits

- M0 is a coverage baseline in the paper, not an estimator, so six methods are
  implemented (M1, M2, M3, M4A, M4B, M4C).
- The acceptance thresholds 0.25 / 0.5 / 1.0 points are treated as reporting
  bounds on the composite, not as a standardisation step.
- The generator follows the mechanism the paper describes and the supplied
  parameter table; it is not the paper's generator, and it does not reproduce
  the paper's numbers exactly. The size of the remaining gap, and where it
  sits, is the point of running it.
