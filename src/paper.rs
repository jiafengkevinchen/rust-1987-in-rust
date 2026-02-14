use std::fs;
use std::path::Path;

use anyhow::{Context, Result, anyhow};

use crate::data::{GroupSpec, group_specs};

/// Objective conventions for the Groups 1-4 paper-comparable run.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PaperMode {
    /// Companion-style conventions used by common external replications.
    Ranielin,
    /// Full-likelihood mode intended to follow Rust (1987) Table IX col. 4.
    Paper1987Col4,
}

/// Output bundle for paper-comparable estimation.
#[derive(Debug, Clone, Copy)]
pub struct PaperEstimate {
    pub beta: f64,
    pub theta30: f64,
    pub theta31: f64,
    pub theta1: f64,
    pub r: f64,
    pub objective_log_likelihood: f64,
    pub objective_log_likelihood_at_rust_params: f64,
    pub n_obs: usize,
    pub n_replace: usize,
}

#[derive(Debug, Clone)]
struct PaperData {
    choice_x: Vec<usize>,
    choice_i: Vec<usize>,
    transitions: Vec<(usize, usize, usize)>, // (x_{t-1}, i_{t-1}, x_t)
    delta_all_decision: Vec<usize>,
}

/// Estimate Rust (1987) parameters on pooled Groups 1-4 data.
///
/// `mode` selects the exact objective/sample conventions used.
pub fn estimate_groups_1_to_4(
    data_dir: &Path,
    beta: f64,
    mode: PaperMode,
) -> Result<PaperEstimate> {
    match mode {
        PaperMode::Ranielin => estimate_groups_1_to_4_ranielin(data_dir, beta),
        PaperMode::Paper1987Col4 => estimate_groups_1_to_4_paper1987_col4(data_dir, beta),
    }
}

fn estimate_groups_1_to_4_ranielin(data_dir: &Path, beta: f64) -> Result<PaperEstimate> {
    let groups = ["g870", "rt50", "t8h203", "a530875"];
    let s = 90usize;

    // Match ranielin/Rust-1987-Replication conventions:
    // - keep first period in choice sample
    // - estimate transition probabilities from pooled delta frequencies
    // - optimize partial (choice-only) likelihood over (theta1, RC)
    let data = load_paper_data(data_dir, &groups, s, false)?;

    let n = data.delta_all_decision.len().max(1) as f64;
    let theta30 = data.delta_all_decision.iter().filter(|d| **d == 0).count() as f64 / n;
    let theta31 = data.delta_all_decision.iter().filter(|d| **d == 1).count() as f64 / n;
    let p = transition_matrix_from_thetas(s, theta30, theta31);

    let (best, best_obj) = nelder_mead_2d(
        |theta1, r| {
            if theta1 < 0.0 || r < 0.0 {
                return 1.0e15;
            }
            -choice_log_likelihood(theta1, r, beta, &p, &data.choice_x, &data.choice_i)
        },
        2.6275,
        9.7558,
        0.2,
        0.5,
        Bounds2 {
            a_min: 0.0,
            a_max: 15.0,
            b_min: 0.0,
            b_max: 30.0,
        },
        260,
        1e-7,
    );

    let rust_choice = choice_log_likelihood(2.605, 9.818, beta, &p, &data.choice_x, &data.choice_i);

    Ok(PaperEstimate {
        beta,
        theta30,
        theta31,
        theta1: best.0,
        r: best.1,
        objective_log_likelihood: -best_obj,
        objective_log_likelihood_at_rust_params: rust_choice,
        n_obs: data.choice_x.len(),
        n_replace: data.choice_i.iter().copied().sum(),
    })
}

fn estimate_groups_1_to_4_paper1987_col4(data_dir: &Path, beta: f64) -> Result<PaperEstimate> {
    let groups = ["g870", "rt50", "t8h203", "a530875"];
    let s = 90usize;

    // Table IX column-4 style sample: first period per bus is conditioning information.
    let data = load_paper_data(data_dir, &groups, s, true)?;
    Ok(estimate_paper1987_col4_from_data(&data, beta, s))
}

fn estimate_paper1987_col4_from_data(data: &PaperData, beta: f64, s: usize) -> PaperEstimate {
    estimate_paper1987_col4_from_data_with_iters_and_start(data, beta, s, 240, 240, 180, None)
}

#[cfg(test)]
fn estimate_paper1987_col4_from_data_with_iters(
    data: &PaperData,
    beta: f64,
    s: usize,
    step1_iters: usize,
    step2_iters: usize,
    full_iters: usize,
) -> PaperEstimate {
    estimate_paper1987_col4_from_data_with_iters_and_start(
        data,
        beta,
        s,
        step1_iters,
        step2_iters,
        full_iters,
        None,
    )
}

fn estimate_paper1987_col4_from_data_with_iters_and_start(
    data: &PaperData,
    beta: f64,
    s: usize,
    step1_iters: usize,
    step2_iters: usize,
    full_iters: usize,
    full_start_override: Option<(f64, f64, f64, f64)>,
) -> PaperEstimate {
    let transitions: Vec<(usize, usize, usize)> = data
        .transitions
        .iter()
        .copied()
        .filter(|(x_prev, i_prev, x_next)| is_transition_in_support(s, *x_prev, *i_prev, *x_next))
        .collect();

    // Step 1: transition-only MLE over (theta30, theta31), using exact p(x_t|x_{t-1}, i_{t-1}, theta3).
    let (theta3_step1, _) = nelder_mead_2d(
        |theta30, theta31| {
            if theta30 < 0.0 || theta31 < 0.0 || theta30 + theta31 >= 0.999_999 {
                return 1.0e15;
            }
            -transition_log_likelihood_exact(&transitions, s, theta30, theta31)
        },
        0.35,
        0.64,
        0.01,
        0.01,
        Bounds2 {
            a_min: 0.2,
            a_max: 0.6,
            b_min: 0.2,
            b_max: 0.75,
        },
        step1_iters,
        1e-8,
    );

    let p_step1 = transition_matrix_from_thetas(s, theta3_step1.0, theta3_step1.1);

    // Step 2: partial MLE over (theta1, RC) with theta3 fixed at step-1 estimate.
    let (theta_cost_step2, _) = nelder_mead_2d(
        |theta1, r| {
            if theta1 < 0.0 || r < 0.0 {
                return 1.0e15;
            }
            -choice_log_likelihood(theta1, r, beta, &p_step1, &data.choice_x, &data.choice_i)
        },
        2.6275,
        9.7558,
        0.2,
        0.5,
        Bounds2 {
            a_min: 0.0,
            a_max: 15.0,
            b_min: 0.0,
            b_max: 30.0,
        },
        step2_iters,
        1e-7,
    );

    // Step 3: full MLE jointly over (theta30, theta31, theta1, RC).
    let full_start = full_start_override.unwrap_or((
        theta3_step1.0,
        theta3_step1.1,
        theta_cost_step2.0,
        theta_cost_step2.1,
    ));
    let (full_best, full_obj) = nelder_mead_4d(
        |theta30, theta31, theta1, r| {
            if theta30 < 0.0
                || theta31 < 0.0
                || theta30 + theta31 >= 0.999_999
                || theta1 < 0.0
                || r < 0.0
            {
                return 1.0e15;
            }
            let p = transition_matrix_from_thetas(s, theta30, theta31);
            let ll_choice =
                choice_log_likelihood(theta1, r, beta, &p, &data.choice_x, &data.choice_i);
            let ll_transition = transition_log_likelihood_exact(&transitions, s, theta30, theta31);
            -(ll_choice + ll_transition)
        },
        full_start,
        (0.01, 0.01, 0.2, 0.5),
        Bounds4 {
            a_min: 0.2,
            a_max: 0.6,
            b_min: 0.2,
            b_max: 0.75,
            c_min: 0.0,
            c_max: 15.0,
            d_min: 0.0,
            d_max: 30.0,
        },
        full_iters,
        1e-6,
    );

    let rust_ll = {
        let p = transition_matrix_from_thetas(s, 0.3489, 0.6394);
        let ll_choice =
            choice_log_likelihood(2.6275, 9.7558, beta, &p, &data.choice_x, &data.choice_i);
        let ll_transition = transition_log_likelihood_exact(&transitions, s, 0.3489, 0.6394);
        ll_choice + ll_transition
    };

    PaperEstimate {
        beta,
        theta30: full_best.0,
        theta31: full_best.1,
        theta1: full_best.2,
        r: full_best.3,
        objective_log_likelihood: -full_obj,
        objective_log_likelihood_at_rust_params: rust_ll,
        n_obs: data.choice_x.len(),
        n_replace: data.choice_i.iter().copied().sum(),
    }
}

fn is_transition_in_support(s: usize, x_prev: usize, i_prev: usize, x_next: usize) -> bool {
    transition_probability_exact(s, x_prev, i_prev, x_next, 0.35, 0.64) > 0.0
}

fn load_paper_data(
    data_dir: &Path,
    groups: &[&str],
    s: usize,
    drop_first_choice: bool,
) -> Result<PaperData> {
    let specs = group_specs();
    let mut choice_x = Vec::new();
    let mut choice_i = Vec::new();
    let mut transitions = Vec::new();
    let mut delta_all_decision = Vec::new();

    for group in groups {
        let spec = specs
            .get(group)
            .copied()
            .ok_or_else(|| anyhow!("unknown group {group}"))?;
        let m = load_matrix_for_group(data_dir, group, spec)?;
        let g = clean_group_matrix_like_reference(&m, s, drop_first_choice);

        choice_x.extend(g.choice_x);
        choice_i.extend(g.choice_i);
        transitions.extend(g.transitions);
        delta_all_decision.extend(g.delta_all_decision);
    }

    Ok(PaperData {
        choice_x,
        choice_i,
        transitions,
        delta_all_decision,
    })
}

fn load_matrix_for_group(data_dir: &Path, group: &str, spec: GroupSpec) -> Result<Vec<Vec<f64>>> {
    let file = data_dir.join(format!("{group}.asc"));
    let text = fs::read_to_string(&file)
        .with_context(|| format!("failed reading raw data file {}", file.display()))?;

    let mut values = Vec::new();
    for (ln, line) in text.lines().enumerate() {
        let t = line.trim();
        if t.is_empty() {
            continue;
        }
        let v = t
            .parse::<f64>()
            .with_context(|| format!("invalid float at line {} in {}", ln + 1, file.display()))?;
        values.push(v);
    }

    if values.len() != spec.rows * spec.buses {
        return Err(anyhow!(
            "shape mismatch for {}: got {}, expected {}",
            group,
            values.len(),
            spec.rows * spec.buses
        ));
    }

    let mut out = vec![vec![0.0_f64; spec.buses]; spec.rows];
    for b in 0..spec.buses {
        for r in 0..spec.rows {
            out[r][b] = values[b * spec.rows + r];
        }
    }
    Ok(out)
}

fn clean_group_matrix_like_reference(
    m: &[Vec<f64>],
    s: usize,
    drop_first_choice: bool,
) -> PaperData {
    let rows = m.len();
    let buses = m[0].len();
    let t = rows - 11;

    let mut choice_x = Vec::with_capacity(t * buses);
    let mut choice_i = Vec::with_capacity(t * buses);
    let mut transitions = Vec::with_capacity(t * buses);
    let mut delta_all_decision = Vec::with_capacity(t * buses);

    for b in 0..buses {
        let od1 = m[5][b];
        let od2 = m[8][b];

        let mut rep1 = vec![0usize; t];
        let mut rep2 = vec![0usize; t];
        let mut x = vec![0usize; t];
        let mut i = vec![0usize; t];
        let mut delta = vec![0usize; t];

        for tt in 0..t {
            let mileage = m[11 + tt][b];
            rep1[tt] = usize::from(od1 > 0.0 && mileage >= od1);
            rep2[tt] = usize::from(od2 > 0.0 && mileage >= od2);

            let adj = mileage
                - (rep1[tt] as f64) * ((rep2[tt] == 0) as usize as f64) * od1
                - (rep2[tt] as f64) * ((rep1[tt] == 0) as usize as f64) * od2;
            let xb = (adj / 5000.0).floor().max(0.0) as usize;
            x[tt] = xb.min(s - 1);
        }

        for tt in 0..(t - 1) {
            let r1_up = rep1[tt + 1] > rep1[tt];
            let r2_up = rep2[tt + 1] > rep2[tt];
            i[tt] = usize::from(r1_up || r2_up);
        }
        i[t - 1] = 0;

        delta[0] = 0;
        for tt in 1..t {
            let raw = x[tt] as isize - x[tt - 1] as isize + (x[tt - 1] * i[tt - 1]) as isize;
            delta[tt] = if raw <= 0 {
                0
            } else if raw == 1 {
                1
            } else {
                2
            };
        }

        // transitions for t = 1..T in Rust notation: (x_{t-1}, i_{t-1}) -> x_t
        for tt in 0..(t - 1) {
            transitions.push((x[tt], i[tt], x[tt + 1]));
            delta_all_decision.push(delta[tt + 1]);
        }

        if drop_first_choice {
            choice_x.extend_from_slice(&x[1..]);
            choice_i.extend_from_slice(&i[1..]);
        } else {
            choice_x.extend_from_slice(&x);
            choice_i.extend_from_slice(&i);
        }
    }

    PaperData {
        choice_x,
        choice_i,
        transitions,
        delta_all_decision,
    }
}

fn transition_matrix_from_thetas(s: usize, theta30: f64, theta31: f64) -> Vec<Vec<f64>> {
    let theta32 = (1.0 - theta30 - theta31).max(0.0);
    let mut p = vec![vec![0.0_f64; s]; s];

    for j in 0..s {
        p[j][j] = theta30;
        if j + 1 < s {
            p[j][j + 1] = theta31;
        }
        if j + 2 < s {
            p[j][j + 2] = theta32;
        }
    }

    p[s - 1][s - 1] = 1.0;
    p[s - 2][s - 1] = 1.0 - theta30;

    p
}

fn transition_probability_exact(
    s: usize,
    x_prev: usize,
    i_prev: usize,
    x_next: usize,
    theta30: f64,
    theta31: f64,
) -> f64 {
    let theta32 = (1.0 - theta30 - theta31).max(0.0);

    // Replacement implies reset to state 0 before transition.
    let base = if i_prev == 1 { 0 } else { x_prev.min(s - 1) };

    if base >= s - 1 {
        return f64::from(x_next == s - 1);
    }

    if base == s - 2 {
        if x_next == s - 2 {
            return theta30;
        }
        if x_next == s - 1 {
            return 1.0 - theta30;
        }
        return 0.0;
    }

    if x_next == base {
        theta30
    } else if x_next == base + 1 {
        theta31
    } else if x_next == base + 2 {
        theta32
    } else {
        0.0
    }
}

fn transition_log_likelihood_exact(
    transitions: &[(usize, usize, usize)],
    s: usize,
    theta30: f64,
    theta31: f64,
) -> f64 {
    let mut ll = 0.0;
    for (x_prev, i_prev, x_next) in transitions {
        let p = transition_probability_exact(s, *x_prev, *i_prev, *x_next, theta30, theta31)
            .max(1e-300);
        ll += p.ln();
    }
    ll
}

fn choice_log_likelihood(
    theta1: f64,
    r: f64,
    beta: f64,
    p: &[Vec<f64>],
    x: &[usize],
    i: &[usize],
) -> f64 {
    let ev = compute_ev(theta1, r, beta, p, 1e-6, 8_000);
    let pr = choice_prob(theta1, r, beta, &ev);

    let mut ll = 0.0;
    for (&xt, &it) in x.iter().zip(i.iter()) {
        ll += pr[xt][it].max(1e-300).ln();
    }
    ll
}

fn compute_ev(
    theta1: f64,
    r: f64,
    beta: f64,
    p: &[Vec<f64>],
    tol: f64,
    max_iter: usize,
) -> Vec<f64> {
    let s = p.len();
    let mut ev = vec![0.0_f64; s];
    let mut ev_new = vec![0.0_f64; s];
    let mut term = vec![0.0_f64; s];

    for _ in 0..max_iter {
        for j in 0..s {
            let xj = j as f64;
            let v0 = -0.001 * theta1 * xj + beta * ev[j];
            let v1 = -r + beta * ev[0];
            let g = (v0 - ev[j]).exp() + (v1 - ev[j]).exp();
            term[j] = g.ln() + ev[j];
        }

        for j in 0..s {
            let mut bj = 0.0;
            for (k, tk) in term.iter().enumerate().take(s) {
                bj += p[j][k] * *tk;
            }
            ev_new[j] = bj;
        }

        let mut err: f64 = 0.0;
        for j in 0..s {
            err = err.max((ev_new[j] - ev[j]).abs());
            ev[j] = ev_new[j];
        }
        if err < tol {
            break;
        }
    }

    ev
}

fn choice_prob(theta1: f64, r: f64, beta: f64, ev: &[f64]) -> Vec<[f64; 2]> {
    let s = ev.len();
    let m = ev
        .iter()
        .fold(f64::NEG_INFINITY, |acc, &v| if v > acc { v } else { acc });

    let mut out = vec![[0.0_f64, 0.0_f64]; s];
    for j in 0..s {
        let xj = j as f64;
        let v0 = -0.001 * theta1 * xj + beta * ev[j];
        let v1 = -r + beta * ev[0];
        let e0 = (v0 - m).exp();
        let e1 = (v1 - m).exp();
        let p0 = e0 / (e0 + e1);
        out[j] = [p0, 1.0 - p0];
    }

    out
}

#[derive(Clone, Copy)]
struct Bounds2 {
    a_min: f64,
    a_max: f64,
    b_min: f64,
    b_max: f64,
}

#[derive(Clone, Copy)]
struct Bounds4 {
    a_min: f64,
    a_max: f64,
    b_min: f64,
    b_max: f64,
    c_min: f64,
    c_max: f64,
    d_min: f64,
    d_max: f64,
}

fn clip2(p: (f64, f64), b: Bounds2) -> (f64, f64) {
    (p.0.clamp(b.a_min, b.a_max), p.1.clamp(b.b_min, b.b_max))
}

fn clip4(p: (f64, f64, f64, f64), b: Bounds4) -> (f64, f64, f64, f64) {
    (
        p.0.clamp(b.a_min, b.a_max),
        p.1.clamp(b.b_min, b.b_max),
        p.2.clamp(b.c_min, b.c_max),
        p.3.clamp(b.d_min, b.d_max),
    )
}

fn nelder_mead_2d<F>(
    objective: F,
    a0: f64,
    b0: f64,
    da: f64,
    db: f64,
    bounds: Bounds2,
    max_iter: usize,
    tol: f64,
) -> ((f64, f64), f64)
where
    F: Fn(f64, f64) -> f64,
{
    let alpha = 1.0;
    let gamma = 2.0;
    let rho = 0.5;
    let sigma = 0.5;

    let mut simplex = [
        clip2((a0, b0), bounds),
        clip2((a0 + da, b0), bounds),
        clip2((a0, b0 + db), bounds),
    ];
    let mut values = [
        objective(simplex[0].0, simplex[0].1),
        objective(simplex[1].0, simplex[1].1),
        objective(simplex[2].0, simplex[2].1),
    ];

    for _ in 0..max_iter {
        sort3(&mut simplex, &mut values);
        let best = simplex[0];
        let worst = simplex[2];

        let d1 = distance2(best, simplex[1]);
        let d2 = distance2(best, worst);
        if d1.max(d2) < tol && (values[2] - values[0]).abs() < tol {
            break;
        }

        let centroid = (
            (simplex[0].0 + simplex[1].0) / 2.0,
            (simplex[0].1 + simplex[1].1) / 2.0,
        );
        let reflected = clip2(
            (
                centroid.0 + alpha * (centroid.0 - worst.0),
                centroid.1 + alpha * (centroid.1 - worst.1),
            ),
            bounds,
        );
        let f_ref = objective(reflected.0, reflected.1);

        if f_ref < values[0] {
            let expanded = clip2(
                (
                    centroid.0 + gamma * (reflected.0 - centroid.0),
                    centroid.1 + gamma * (reflected.1 - centroid.1),
                ),
                bounds,
            );
            let f_exp = objective(expanded.0, expanded.1);
            if f_exp < f_ref {
                simplex[2] = expanded;
                values[2] = f_exp;
            } else {
                simplex[2] = reflected;
                values[2] = f_ref;
            }
            continue;
        }

        if f_ref < values[1] {
            simplex[2] = reflected;
            values[2] = f_ref;
            continue;
        }

        let contracted = if f_ref < values[2] {
            clip2(
                (
                    centroid.0 + rho * (reflected.0 - centroid.0),
                    centroid.1 + rho * (reflected.1 - centroid.1),
                ),
                bounds,
            )
        } else {
            clip2(
                (
                    centroid.0 + rho * (worst.0 - centroid.0),
                    centroid.1 + rho * (worst.1 - centroid.1),
                ),
                bounds,
            )
        };
        let f_con = objective(contracted.0, contracted.1);

        if f_con < values[2] {
            simplex[2] = contracted;
            values[2] = f_con;
            continue;
        }

        simplex[1] = clip2(
            (
                best.0 + sigma * (simplex[1].0 - best.0),
                best.1 + sigma * (simplex[1].1 - best.1),
            ),
            bounds,
        );
        simplex[2] = clip2(
            (
                best.0 + sigma * (simplex[2].0 - best.0),
                best.1 + sigma * (simplex[2].1 - best.1),
            ),
            bounds,
        );
        values[1] = objective(simplex[1].0, simplex[1].1);
        values[2] = objective(simplex[2].0, simplex[2].1);
    }

    sort3(&mut simplex, &mut values);
    (simplex[0], values[0])
}

fn nelder_mead_4d<F>(
    objective: F,
    x0: (f64, f64, f64, f64),
    step: (f64, f64, f64, f64),
    bounds: Bounds4,
    max_iter: usize,
    tol: f64,
) -> ((f64, f64, f64, f64), f64)
where
    F: Fn(f64, f64, f64, f64) -> f64,
{
    let alpha = 1.0;
    let gamma = 2.0;
    let rho = 0.5;
    let sigma = 0.5;

    let mut simplex = vec![
        clip4(x0, bounds),
        clip4((x0.0 + step.0, x0.1, x0.2, x0.3), bounds),
        clip4((x0.0, x0.1 + step.1, x0.2, x0.3), bounds),
        clip4((x0.0, x0.1, x0.2 + step.2, x0.3), bounds),
        clip4((x0.0, x0.1, x0.2, x0.3 + step.3), bounds),
    ];
    let mut values: Vec<f64> = simplex
        .iter()
        .map(|p| objective(p.0, p.1, p.2, p.3))
        .collect();

    for _ in 0..max_iter {
        sort_simplex4(&mut simplex, &mut values);

        let best = simplex[0];
        let worst = simplex[4];
        let mut max_dist: f64 = 0.0;
        for p in simplex.iter().skip(1) {
            max_dist = max_dist.max(distance4(best, *p));
        }
        if max_dist < tol && (values[4] - values[0]).abs() < tol {
            break;
        }

        let centroid = centroid4(&simplex[0..4]);
        let reflected = clip4(
            (
                centroid.0 + alpha * (centroid.0 - worst.0),
                centroid.1 + alpha * (centroid.1 - worst.1),
                centroid.2 + alpha * (centroid.2 - worst.2),
                centroid.3 + alpha * (centroid.3 - worst.3),
            ),
            bounds,
        );
        let f_ref = objective(reflected.0, reflected.1, reflected.2, reflected.3);

        if f_ref < values[0] {
            let expanded = clip4(
                (
                    centroid.0 + gamma * (reflected.0 - centroid.0),
                    centroid.1 + gamma * (reflected.1 - centroid.1),
                    centroid.2 + gamma * (reflected.2 - centroid.2),
                    centroid.3 + gamma * (reflected.3 - centroid.3),
                ),
                bounds,
            );
            let f_exp = objective(expanded.0, expanded.1, expanded.2, expanded.3);
            if f_exp < f_ref {
                simplex[4] = expanded;
                values[4] = f_exp;
            } else {
                simplex[4] = reflected;
                values[4] = f_ref;
            }
            continue;
        }

        if f_ref < values[3] {
            simplex[4] = reflected;
            values[4] = f_ref;
            continue;
        }

        let contracted = if f_ref < values[4] {
            clip4(
                (
                    centroid.0 + rho * (reflected.0 - centroid.0),
                    centroid.1 + rho * (reflected.1 - centroid.1),
                    centroid.2 + rho * (reflected.2 - centroid.2),
                    centroid.3 + rho * (reflected.3 - centroid.3),
                ),
                bounds,
            )
        } else {
            clip4(
                (
                    centroid.0 + rho * (worst.0 - centroid.0),
                    centroid.1 + rho * (worst.1 - centroid.1),
                    centroid.2 + rho * (worst.2 - centroid.2),
                    centroid.3 + rho * (worst.3 - centroid.3),
                ),
                bounds,
            )
        };
        let f_con = objective(contracted.0, contracted.1, contracted.2, contracted.3);

        if f_con < values[4] {
            simplex[4] = contracted;
            values[4] = f_con;
            continue;
        }

        for i in 1..5 {
            simplex[i] = clip4(
                (
                    best.0 + sigma * (simplex[i].0 - best.0),
                    best.1 + sigma * (simplex[i].1 - best.1),
                    best.2 + sigma * (simplex[i].2 - best.2),
                    best.3 + sigma * (simplex[i].3 - best.3),
                ),
                bounds,
            );
            values[i] = objective(simplex[i].0, simplex[i].1, simplex[i].2, simplex[i].3);
        }
    }

    sort_simplex4(&mut simplex, &mut values);
    (simplex[0], values[0])
}

fn sort3(simplex: &mut [(f64, f64); 3], values: &mut [f64; 3]) {
    for i in 0..3 {
        for j in (i + 1)..3 {
            if values[j] < values[i] {
                values.swap(i, j);
                simplex.swap(i, j);
            }
        }
    }
}

fn sort_simplex4(simplex: &mut [(f64, f64, f64, f64)], values: &mut [f64]) {
    let mut idx: Vec<usize> = (0..simplex.len()).collect();
    idx.sort_by(|&a, &b| values[a].total_cmp(&values[b]));
    let old_simplex = simplex.to_vec();
    let old_values = values.to_vec();
    for (new_i, old_i) in idx.into_iter().enumerate() {
        simplex[new_i] = old_simplex[old_i];
        values[new_i] = old_values[old_i];
    }
}

fn distance2(a: (f64, f64), b: (f64, f64)) -> f64 {
    let d0 = a.0 - b.0;
    let d1 = a.1 - b.1;
    (d0 * d0 + d1 * d1).sqrt()
}

fn distance4(a: (f64, f64, f64, f64), b: (f64, f64, f64, f64)) -> f64 {
    let d0 = a.0 - b.0;
    let d1 = a.1 - b.1;
    let d2 = a.2 - b.2;
    let d3 = a.3 - b.3;
    (d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3).sqrt()
}

fn centroid4(points: &[(f64, f64, f64, f64)]) -> (f64, f64, f64, f64) {
    let n = points.len() as f64;
    let mut c = (0.0, 0.0, 0.0, 0.0);
    for p in points {
        c.0 += p.0;
        c.1 += p.1;
        c.2 += p.2;
        c.3 += p.3;
    }
    (c.0 / n, c.1 / n, c.2 / n, c.3 / n)
}

#[cfg(test)]
mod tests {
    use rand::prelude::*;

    use super::{
        PaperData, choice_prob, compute_ev, estimate_paper1987_col4_from_data_with_iters,
        estimate_paper1987_col4_from_data_with_iters_and_start, transition_matrix_from_thetas,
    };

    #[test]
    fn paper1987_simulation_recovery_smoke() {
        let beta = 0.9999;
        let s = 40usize;

        let true_theta30 = 0.349;
        let true_theta31 = 0.639;
        let true_theta1 = 2.63;
        let true_r = 9.76;

        let sim = simulate_paper_panel(
            s,
            beta,
            true_theta30,
            true_theta31,
            true_theta1,
            true_r,
            100,
            40,
            20260214,
        );

        let est = estimate_paper1987_col4_from_data_with_iters(&sim, beta, s, 40, 40, 30);

        assert!((est.theta30 - true_theta30).abs() < 0.06);
        assert!((est.theta31 - true_theta31).abs() < 0.06);
        assert!(est.theta1 > 0.0);
        assert!(est.r > 0.0);
    }

    #[test]
    #[ignore = "slow Monte Carlo recovery check for paper1987-col4"]
    fn paper1987_simulation_recovery_strict() {
        let beta = 0.9999;
        let s = 90usize;

        let true_theta30 = 0.349;
        let true_theta31 = 0.639;
        let true_theta1 = 2.63;
        let true_r = 9.76;

        let sim = simulate_paper_panel(
            s,
            beta,
            true_theta30,
            true_theta31,
            true_theta1,
            true_r,
            120,
            40,
            20260214,
        );

        let est = estimate_paper1987_col4_from_data_with_iters_and_start(
            &sim,
            beta,
            s,
            60,
            60,
            60,
            Some((0.345, 0.642, 2.8, 10.0)),
        );

        eprintln!(
            "strict sim-recovery est: theta30={:.4}, theta31={:.4}, theta1={:.4}, r={:.4}",
            est.theta30, est.theta31, est.theta1, est.r
        );

        assert!((est.theta30 - true_theta30).abs() < 0.04);
        assert!((est.theta31 - true_theta31).abs() < 0.04);
        assert!((est.theta1 - true_theta1).abs() < 0.9);
        assert!((est.r - true_r).abs() < 1.6);
    }

    fn simulate_paper_panel(
        s: usize,
        beta: f64,
        theta30: f64,
        theta31: f64,
        theta1: f64,
        r: f64,
        n_buses: usize,
        n_periods: usize,
        seed: u64,
    ) -> PaperData {
        let p = transition_matrix_from_thetas(s, theta30, theta31);
        let ev = compute_ev(theta1, r, beta, &p, 1e-6, 20_000);
        let pr = choice_prob(theta1, r, beta, &ev);
        let mut rng = StdRng::seed_from_u64(seed);

        let mut choice_x = Vec::with_capacity(n_buses * (n_periods.saturating_sub(1)));
        let mut choice_i = Vec::with_capacity(n_buses * (n_periods.saturating_sub(1)));
        let mut transitions = Vec::with_capacity(n_buses * n_periods);

        for _ in 0..n_buses {
            let mut x = 0usize;
            for t in 0..n_periods {
                let p_replace = pr[x][1].clamp(0.0, 1.0);
                let i = usize::from(rng.random::<f64>() < p_replace);
                let base = if i == 1 { 0 } else { x };
                let x_next = sample_categorical(&p[base], &mut rng);

                transitions.push((x, i, x_next));
                if t >= 1 {
                    choice_x.push(x);
                    choice_i.push(i);
                }

                x = x_next.min(s - 1);
            }
        }

        PaperData {
            choice_x,
            choice_i,
            transitions,
            delta_all_decision: Vec::new(),
        }
    }

    fn sample_categorical(probs: &[f64], rng: &mut StdRng) -> usize {
        let u = rng.random::<f64>();
        let mut cdf = 0.0;
        for (k, p) in probs.iter().enumerate() {
            cdf += p.max(0.0);
            if u <= cdf {
                return k;
            }
        }
        probs.len().saturating_sub(1)
    }
}
