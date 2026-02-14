# Rust (1987) in Rust

Pure Rust implementation of Rust (1987), _Optimal Replacement of GMC Bus Engines_.

## Scope

This repo includes:
- Parsing of original `.asc` files (column-major vectors).
- Construction of bus-period panel states and replacement decisions.
- Transition-kernel estimation from discretized mileage states.
- Dynamic discrete choice solver (Type-I EV shocks).
- NFXP estimation with numerical optimization (Nelder-Mead).
- A paper-focused estimation path for Groups 1-4 with two objective conventions:
  - `paper1987-col4`: full objective (choice + exact transition likelihood), intended to track Table IX col. 4 conventions.
  - `ranielin`: companion-style partial objective conventions used in common external replications.
- Simulation-and-recovery tests.

## Project layout

- `src/data.rs`: raw file parsing and panel construction.
- `src/model.rs`: transition objects and model representation.
- `src/solver.rs`: value function fixed point and choice probabilities.
- `src/estimate.rs`: generic NFXP estimator.
- `src/paper.rs`: paper-comparable estimators and objective variants.
- `src/replicate.rs`: multi-target replication runner and CSV output.
- `src/simulate.rs`: synthetic panel simulation from a solved model.
- `src/main.rs`: CLI.

## Setup

Install Rust:

```bash
curl https://sh.rustup.rs -sSf | sh -s -- -y --no-modify-path
. "$HOME/.cargo/env"
```

Fetch data:

```bash
./scripts/fetch_data.sh
```

## CLI usage

Single-group estimation:

```bash
cargo run --release -- \
  --group t8h203 \
  --binsize 5000 \
  --max-state 90 \
  --beta 0.9999
```

Replication table (predefined groups/binning targets):

```bash
cargo run --release -- --replicate --replicate-csv replication.csv
```

Paper Groups 1-4, Table-IX-style objective:

```bash
cargo run --release -- \
  --paper-groups-1-4 \
  --paper-mode paper1987-col4 \
  --beta 0.9999
```

Companion-style (`ranielin`) objective:

```bash
cargo run --release -- \
  --paper-groups-1-4 \
  --paper-mode ranielin \
  --beta 0.9999
```

## Current paper replication results

Command:

```bash
cargo run --release -- --paper-groups-1-4 --paper-mode paper1987-col4 --beta 0.9999
```

Current output:
- `theta30 = 0.356`
- `theta31 = 0.632`
- `theta1 = 2.475`
- `R = 9.565`
- `objective_log_likelihood = -6086.421`
- `objective_log_likelihood_at_rust_col4_params(0.3489, 0.6394, 2.6275, 9.7558) = -6087.358`

Rust (1987) Table IX col. 4 targets (reported in paper):
- `theta30 = 0.3489`
- `theta31 = 0.6394`
- `theta11 (theta1) = 2.6275`
- `R = 9.7558`
- `LL = -6055.250`

## Discrepancy note

This implementation is close in transition parameters but does not exactly match Rust’s reported full log-likelihood or cost parameters in Table IX col. 4.

Observed gap:
- Reported paper LL: `-6055.250`
- Current full objective LL at this implementation’s optimum: `-6086.421`
- LL at Rust’s reported col. 4 parameters under this implementation: `-6087.358`

Interpretation:
- The remaining difference is not just optimizer convergence.
- It reflects convention-level differences (sample conditioning, transition support handling near absorbing states, and exact likelihood bookkeeping details) that require line-by-line paper-faithful reconstruction for exact numeric identity.

## Tests

Run standard tests:

```bash
cargo test
```

Includes:
- Generic simulation recovery (`src/estimate.rs`).
- Paper-mode simulation recovery smoke test (`src/paper.rs`).

Optional heavy test (ignored by default):

```bash
cargo test paper::tests::paper1987_simulation_recovery_strict -- --ignored --nocapture
```
