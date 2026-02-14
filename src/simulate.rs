use rand::prelude::*;

use crate::data::Record;
use crate::model::RustModel;
use crate::solver::{CostSpec, solve};

pub fn simulate_panel(
    model: &RustModel,
    cost: CostSpec,
    n_buses: usize,
    n_periods: usize,
    seed: u64,
) -> Vec<Record> {
    let mut rng = StdRng::seed_from_u64(seed);
    let solution = solve(model, cost, 1e-10, 50_000);

    let mut records = Vec::with_capacity(n_buses * n_periods);

    for b in 0..n_buses {
        let mut state = 0usize;
        for t in 0..n_periods {
            let p_replace = solution.p_replace[state].clamp(0.0, 1.0);
            let decision_replace = rng.random::<f64>() < p_replace;
            records.push(Record {
                bus_id: b as i32,
                period: t,
                state,
                decision_replace,
            });

            let transition = if decision_replace {
                &model.replace_transition[state]
            } else {
                &model.keep_transition[state]
            };
            state = sample_categorical(transition, &mut rng);
        }
    }

    records
}

fn sample_categorical(probs: &[f64], rng: &mut StdRng) -> usize {
    let u = rng.random::<f64>();
    let mut cdf = 0.0;
    for (i, p) in probs.iter().enumerate() {
        cdf += p.max(0.0);
        if u <= cdf {
            return i;
        }
    }
    probs.len().saturating_sub(1)
}
