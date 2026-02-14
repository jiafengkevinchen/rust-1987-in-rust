use crate::model::RustModel;

#[derive(Debug, Clone)]
pub struct Solution {
    pub value: Vec<f64>,
    pub p_keep: Vec<f64>,
    pub p_replace: Vec<f64>,
}

#[derive(Debug, Clone, Copy)]
pub struct CostSpec {
    pub replacement_cost: f64,
    pub maintenance_intercept: f64,
    pub maintenance_linear: f64,
    pub maintenance_quadratic: f64,
    pub mileage_scale_thousands: f64,
}

impl CostSpec {
    pub fn maintenance_cost(self, state: usize) -> f64 {
        let x = state as f64 * self.mileage_scale_thousands;
        self.maintenance_intercept
            + self.maintenance_linear * x
            + self.maintenance_quadratic * x * x
    }
}

pub fn solve(model: &RustModel, cost: CostSpec, tol: f64, max_iter: usize) -> Solution {
    let n_states = model.max_state + 1;
    let mut v = vec![0.0_f64; n_states];
    let mut v_new = vec![0.0_f64; n_states];

    for _ in 0..max_iter {
        for s in 0..n_states {
            let cont_keep = dot(&model.keep_transition[s], &v);
            let cont_rep = dot(&model.replace_transition[s], &v);

            let q_keep = -cost.maintenance_cost(s) + model.beta * cont_keep;
            let q_rep = -cost.replacement_cost - cost.maintenance_cost(0) + model.beta * cont_rep;

            v_new[s] = logsumexp2(q_keep, q_rep);
        }

        let mut diff: f64 = 0.0;
        for i in 0..n_states {
            diff = diff.max((v_new[i] - v[i]).abs());
            v[i] = v_new[i];
        }

        if diff < tol {
            break;
        }
    }

    let mut p_keep = vec![0.0_f64; n_states];
    let mut p_replace = vec![0.0_f64; n_states];

    for s in 0..n_states {
        let cont_keep = dot(&model.keep_transition[s], &v);
        let cont_rep = dot(&model.replace_transition[s], &v);

        let q_keep = -cost.maintenance_cost(s) + model.beta * cont_keep;
        let q_rep = -cost.replacement_cost - cost.maintenance_cost(0) + model.beta * cont_rep;

        let denom = logsumexp2(q_keep, q_rep);
        p_keep[s] = (q_keep - denom).exp();
        p_replace[s] = (q_rep - denom).exp();
    }

    Solution {
        value: v,
        p_keep,
        p_replace,
    }
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn logsumexp2(a: f64, b: f64) -> f64 {
    let m = a.max(b);
    m + ((a - m).exp() + (b - m).exp()).ln()
}

#[cfg(test)]
mod tests {
    use super::{CostSpec, solve};
    use crate::data::Record;
    use crate::model::RustModel;

    #[test]
    fn probabilities_are_valid() {
        let records = vec![
            Record {
                bus_id: 1,
                period: 0,
                state: 0,
                decision_replace: false,
            },
            Record {
                bus_id: 1,
                period: 1,
                state: 1,
                decision_replace: false,
            },
            Record {
                bus_id: 1,
                period: 2,
                state: 2,
                decision_replace: true,
            },
            Record {
                bus_id: 1,
                period: 3,
                state: 1,
                decision_replace: false,
            },
        ];
        let model = RustModel::from_records(&records, 0.95, 5);
        let sol = solve(
            &model,
            CostSpec {
                replacement_cost: 12.0,
                maintenance_intercept: 0.0,
                maintenance_linear: 0.3,
                maintenance_quadratic: 0.01,
                mileage_scale_thousands: 1.0,
            },
            1e-10,
            10_000,
        );

        for (pk, pr) in sol.p_keep.iter().zip(sol.p_replace.iter()) {
            let s = pk + pr;
            assert!(*pk >= 0.0 && *pk <= 1.0);
            assert!(*pr >= 0.0 && *pr <= 1.0);
            assert!((s - 1.0).abs() < 1e-10);
        }
    }
}
