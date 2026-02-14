use crate::data::Record;

#[derive(Debug, Clone)]
pub struct RustModel {
    pub beta: f64,
    pub max_state: usize,
    pub keep_transition: Vec<Vec<f64>>,
    pub replace_transition: Vec<Vec<f64>>,
}

impl RustModel {
    pub fn from_records(records: &[Record], beta: f64, max_state: usize) -> Self {
        let n_states = max_state + 1;
        let mut keep_deltas = vec![0.0_f64; n_states];
        let mut replace_next = vec![0.0_f64; n_states];

        for pair in records.windows(2) {
            let cur = &pair[0];
            let nxt = &pair[1];
            if cur.bus_id != nxt.bus_id || nxt.period != cur.period + 1 {
                continue;
            }

            if cur.decision_replace {
                replace_next[nxt.state.min(max_state)] += 1.0;
            } else {
                let delta = nxt.state.saturating_sub(cur.state).min(max_state);
                keep_deltas[delta] += 1.0;
            }
        }

        if keep_deltas.iter().all(|x| *x == 0.0) {
            keep_deltas[0] = 1.0;
        }

        if replace_next.iter().all(|x| *x == 0.0) {
            replace_next[1.min(max_state)] = 1.0;
        }

        normalize(&mut keep_deltas);
        normalize(&mut replace_next);

        let mut keep_transition = vec![vec![0.0_f64; n_states]; n_states];
        for (s, row) in keep_transition.iter_mut().enumerate().take(n_states) {
            for (d, p) in keep_deltas.iter().enumerate().take(n_states) {
                let s_next = (s + d).min(max_state);
                row[s_next] += p;
            }
            normalize(row);
        }

        let mut replace_transition = vec![vec![0.0_f64; n_states]; n_states];
        for row in replace_transition.iter_mut().take(n_states) {
            row.clone_from_slice(&replace_next);
        }

        Self {
            beta,
            max_state,
            keep_transition,
            replace_transition,
        }
    }

    pub fn from_transition_kernels(
        beta: f64,
        max_state: usize,
        keep_delta_prob: &[f64],
        replace_next_prob: &[f64],
    ) -> Self {
        let n_states = max_state + 1;
        assert_eq!(replace_next_prob.len(), n_states);

        let mut keep_deltas = vec![0.0; n_states];
        for (d, p) in keep_delta_prob.iter().enumerate().take(n_states) {
            keep_deltas[d] = *p;
        }
        normalize(&mut keep_deltas);

        let mut replace_next = replace_next_prob.to_vec();
        normalize(&mut replace_next);

        let mut keep_transition = vec![vec![0.0_f64; n_states]; n_states];
        for (s, row) in keep_transition.iter_mut().enumerate().take(n_states) {
            for (d, p) in keep_deltas.iter().enumerate().take(n_states) {
                let s_next = (s + d).min(max_state);
                row[s_next] += p;
            }
            normalize(row);
        }

        let mut replace_transition = vec![vec![0.0_f64; n_states]; n_states];
        for row in replace_transition.iter_mut().take(n_states) {
            row.clone_from_slice(&replace_next);
        }

        Self {
            beta,
            max_state,
            keep_transition,
            replace_transition,
        }
    }
}

fn normalize(v: &mut [f64]) {
    let s: f64 = v.iter().sum();
    if s <= 0.0 {
        return;
    }
    for x in v {
        *x /= s;
    }
}

#[cfg(test)]
mod tests {
    use approx::assert_abs_diff_eq;

    use super::RustModel;
    use crate::data::Record;

    #[test]
    fn transitions_rows_sum_to_one() {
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
        for row in &model.keep_transition {
            assert_abs_diff_eq!(row.iter().sum::<f64>(), 1.0, epsilon = 1e-10);
        }
        for row in &model.replace_transition {
            assert_abs_diff_eq!(row.iter().sum::<f64>(), 1.0, epsilon = 1e-10);
        }
    }
}
