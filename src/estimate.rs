use crate::data::Record;
use crate::model::RustModel;
use crate::solver::{CostSpec, solve};

#[derive(Debug, Clone, Copy)]
pub struct ParamVector {
    pub replacement_cost: f64,
    pub maintenance_linear: f64,
    pub maintenance_quadratic: f64,
}

#[derive(Debug, Clone, Copy)]
pub struct ParamBounds {
    pub lower: ParamVector,
    pub upper: ParamVector,
}

#[derive(Debug, Clone, Copy)]
pub struct ParamSteps {
    pub replacement_cost: f64,
    pub maintenance_linear: f64,
    pub maintenance_quadratic: f64,
}

#[derive(Debug, Clone, Copy)]
pub struct WarmStartGrid {
    pub rc_min: f64,
    pub rc_max: f64,
    pub rc_points: usize,
    pub m1_min: f64,
    pub m1_max: f64,
    pub m1_points: usize,
    pub m2_min: f64,
    pub m2_max: f64,
    pub m2_points: usize,
}

#[derive(Debug, Clone, Copy)]
pub struct EstimationConfig {
    pub init: ParamVector,
    pub bounds: ParamBounds,
    pub simplex_steps: ParamSteps,
    pub max_iter: usize,
    pub tol: f64,
    pub maintenance_intercept: f64,
    pub mileage_scale_thousands: f64,
    pub warm_start: Option<WarmStartGrid>,
}

#[derive(Debug, Clone, Copy)]
pub struct EstimateResult {
    pub params: ParamVector,
    pub log_likelihood: f64,
    pub iterations: usize,
}

pub fn params_to_cost(params: ParamVector, config: &EstimationConfig) -> CostSpec {
    CostSpec {
        replacement_cost: params.replacement_cost,
        maintenance_intercept: config.maintenance_intercept,
        maintenance_linear: params.maintenance_linear,
        maintenance_quadratic: params.maintenance_quadratic,
        mileage_scale_thousands: config.mileage_scale_thousands,
    }
}

pub fn log_likelihood(records: &[Record], model: &RustModel, cost: CostSpec) -> f64 {
    let solution = solve(model, cost, 1e-6, 8_000);
    let mut ll = 0.0_f64;
    for r in records {
        let s = r.state.min(model.max_state);
        let p = if r.decision_replace {
            solution.p_replace[s]
        } else {
            solution.p_keep[s]
        };
        ll += p.max(1e-300).ln();
    }
    ll
}

pub fn estimate_nfxp(
    records: &[Record],
    model: &RustModel,
    config: EstimationConfig,
) -> EstimateResult {
    let mut start = clip(config.init, config.bounds);
    if let Some(grid) = config.warm_start {
        start = warm_start(records, model, &config, grid);
    }

    let (best, best_obj, iterations) = nelder_mead(
        |p| {
            let pp = clip(p, config.bounds);
            let ll = log_likelihood(records, model, params_to_cost(pp, &config));
            -ll
        },
        start,
        config.simplex_steps,
        config.bounds,
        config.max_iter,
        config.tol,
    );

    EstimateResult {
        params: best,
        log_likelihood: -best_obj,
        iterations,
    }
}

fn warm_start(
    records: &[Record],
    model: &RustModel,
    config: &EstimationConfig,
    grid: WarmStartGrid,
) -> ParamVector {
    let mut best = clip(config.init, config.bounds);
    let mut best_ll = f64::NEG_INFINITY;

    for i in 0..grid.rc_points {
        for j in 0..grid.m1_points {
            for k in 0..grid.m2_points {
                let candidate = ParamVector {
                    replacement_cost: linspace_point(grid.rc_min, grid.rc_max, grid.rc_points, i),
                    maintenance_linear: linspace_point(grid.m1_min, grid.m1_max, grid.m1_points, j),
                    maintenance_quadratic: linspace_point(
                        grid.m2_min,
                        grid.m2_max,
                        grid.m2_points,
                        k,
                    ),
                };
                let c = clip(candidate, config.bounds);
                let ll = log_likelihood(records, model, params_to_cost(c, config));
                if ll > best_ll {
                    best_ll = ll;
                    best = c;
                }
            }
        }
    }
    best
}

fn linspace_point(min: f64, max: f64, points: usize, idx: usize) -> f64 {
    if points <= 1 {
        return min;
    }
    let w = idx as f64 / (points - 1) as f64;
    min * (1.0 - w) + max * w
}

fn nelder_mead<F>(
    objective: F,
    start: ParamVector,
    steps: ParamSteps,
    bounds: ParamBounds,
    max_iter: usize,
    tol: f64,
) -> (ParamVector, f64, usize)
where
    F: Fn(ParamVector) -> f64,
{
    let n = 3usize;
    let alpha = 1.0;
    let gamma = 2.0;
    let rho = 0.5;
    let sigma = 0.5;

    let mut simplex = vec![start; n + 1];
    simplex[1].replacement_cost += steps.replacement_cost;
    simplex[2].maintenance_linear += steps.maintenance_linear;
    simplex[3].maintenance_quadratic += steps.maintenance_quadratic;
    for p in &mut simplex {
        *p = clip(*p, bounds);
    }

    let mut values: Vec<f64> = simplex.iter().copied().map(&objective).collect();

    let mut iter = 0usize;
    while iter < max_iter {
        iter += 1;

        sort_simplex(&mut simplex, &mut values);

        let best = simplex[0];
        let worst = simplex[n];

        let mut max_dist: f64 = 0.0;
        for p in simplex.iter().skip(1) {
            max_dist = max_dist.max(distance(best, *p));
        }
        if max_dist < tol && (values[n] - values[0]).abs() < tol {
            break;
        }

        let centroid = centroid_of_best(&simplex, n);

        let reflected = clip(add_scaled(centroid, sub(centroid, worst), alpha), bounds);
        let f_reflect = objective(reflected);

        if f_reflect < values[0] {
            let expanded = clip(
                add_scaled(centroid, sub(reflected, centroid), gamma),
                bounds,
            );
            let f_expand = objective(expanded);
            if f_expand < f_reflect {
                simplex[n] = expanded;
                values[n] = f_expand;
            } else {
                simplex[n] = reflected;
                values[n] = f_reflect;
            }
            continue;
        }

        if f_reflect < values[n - 1] {
            simplex[n] = reflected;
            values[n] = f_reflect;
            continue;
        }

        let contracted = if f_reflect < values[n] {
            clip(add_scaled(centroid, sub(reflected, centroid), rho), bounds)
        } else {
            clip(add_scaled(centroid, sub(worst, centroid), rho), bounds)
        };
        let f_contract = objective(contracted);

        if f_contract < values[n] {
            simplex[n] = contracted;
            values[n] = f_contract;
            continue;
        }

        for i in 1..=n {
            simplex[i] = clip(add_scaled(best, sub(simplex[i], best), sigma), bounds);
            values[i] = objective(simplex[i]);
        }
    }

    sort_simplex(&mut simplex, &mut values);
    (simplex[0], values[0], iter)
}

fn sort_simplex(simplex: &mut [ParamVector], values: &mut [f64]) {
    let mut idx: Vec<usize> = (0..simplex.len()).collect();
    idx.sort_by(|&a, &b| values[a].total_cmp(&values[b]));

    let old_simplex = simplex.to_vec();
    let old_values = values.to_vec();
    for (new_i, old_i) in idx.into_iter().enumerate() {
        simplex[new_i] = old_simplex[old_i];
        values[new_i] = old_values[old_i];
    }
}

fn centroid_of_best(simplex: &[ParamVector], n: usize) -> ParamVector {
    let mut c = ParamVector {
        replacement_cost: 0.0,
        maintenance_linear: 0.0,
        maintenance_quadratic: 0.0,
    };
    for p in simplex.iter().take(n) {
        c.replacement_cost += p.replacement_cost;
        c.maintenance_linear += p.maintenance_linear;
        c.maintenance_quadratic += p.maintenance_quadratic;
    }
    c.replacement_cost /= n as f64;
    c.maintenance_linear /= n as f64;
    c.maintenance_quadratic /= n as f64;
    c
}

fn add_scaled(base: ParamVector, delta: ParamVector, weight: f64) -> ParamVector {
    ParamVector {
        replacement_cost: base.replacement_cost + weight * delta.replacement_cost,
        maintenance_linear: base.maintenance_linear + weight * delta.maintenance_linear,
        maintenance_quadratic: base.maintenance_quadratic + weight * delta.maintenance_quadratic,
    }
}

fn sub(a: ParamVector, b: ParamVector) -> ParamVector {
    ParamVector {
        replacement_cost: a.replacement_cost - b.replacement_cost,
        maintenance_linear: a.maintenance_linear - b.maintenance_linear,
        maintenance_quadratic: a.maintenance_quadratic - b.maintenance_quadratic,
    }
}

fn distance(a: ParamVector, b: ParamVector) -> f64 {
    let d0 = a.replacement_cost - b.replacement_cost;
    let d1 = a.maintenance_linear - b.maintenance_linear;
    let d2 = a.maintenance_quadratic - b.maintenance_quadratic;
    (d0 * d0 + d1 * d1 + d2 * d2).sqrt()
}

fn clip(p: ParamVector, bounds: ParamBounds) -> ParamVector {
    ParamVector {
        replacement_cost: p
            .replacement_cost
            .clamp(bounds.lower.replacement_cost, bounds.upper.replacement_cost),
        maintenance_linear: p.maintenance_linear.clamp(
            bounds.lower.maintenance_linear,
            bounds.upper.maintenance_linear,
        ),
        maintenance_quadratic: p.maintenance_quadratic.clamp(
            bounds.lower.maintenance_quadratic,
            bounds.upper.maintenance_quadratic,
        ),
    }
}

#[cfg(test)]
mod tests {
    use crate::model::RustModel;
    use crate::simulate::simulate_panel;

    use super::{
        EstimationConfig, ParamBounds, ParamSteps, ParamVector, WarmStartGrid, estimate_nfxp,
        params_to_cost,
    };

    #[test]
    fn simulation_recovery_is_reasonable() {
        let max_state = 20;
        let beta = 0.9999;

        let keep_delta = vec![0.15, 0.55, 0.23, 0.07];
        let mut replace_next = vec![0.0; max_state + 1];
        replace_next[0] = 0.10;
        replace_next[1] = 0.75;
        replace_next[2] = 0.15;

        let model = RustModel::from_transition_kernels(beta, max_state, &keep_delta, &replace_next);

        let true_params = ParamVector {
            replacement_cost: 12.0,
            maintenance_linear: 0.08,
            maintenance_quadratic: 0.001,
        };

        let true_config = EstimationConfig {
            init: true_params,
            bounds: ParamBounds {
                lower: ParamVector {
                    replacement_cost: 1.0,
                    maintenance_linear: 0.001,
                    maintenance_quadratic: 0.0,
                },
                upper: ParamVector {
                    replacement_cost: 25.0,
                    maintenance_linear: 0.20,
                    maintenance_quadratic: 0.01,
                },
            },
            simplex_steps: ParamSteps {
                replacement_cost: 0.5,
                maintenance_linear: 0.01,
                maintenance_quadratic: 0.001,
            },
            max_iter: 40,
            tol: 1e-4,
            maintenance_intercept: 0.0,
            mileage_scale_thousands: 5.0,
            warm_start: None,
        };

        let sim_data = simulate_panel(&model, params_to_cost(true_params, &true_config), 80, 40, 7);

        let est = estimate_nfxp(
            &sim_data,
            &model,
            EstimationConfig {
                init: ParamVector {
                    replacement_cost: 8.0,
                    maintenance_linear: 0.03,
                    maintenance_quadratic: 0.002,
                },
                bounds: true_config.bounds,
                simplex_steps: ParamSteps {
                    replacement_cost: 1.0,
                    maintenance_linear: 0.02,
                    maintenance_quadratic: 0.001,
                },
                max_iter: 60,
                tol: 1e-4,
                maintenance_intercept: 0.0,
                mileage_scale_thousands: 5.0,
                warm_start: Some(WarmStartGrid {
                    rc_min: 6.0,
                    rc_max: 18.0,
                    rc_points: 3,
                    m1_min: 0.03,
                    m1_max: 0.12,
                    m1_points: 3,
                    m2_min: 0.0,
                    m2_max: 0.003,
                    m2_points: 2,
                }),
            },
        );

        assert!((est.params.replacement_cost - true_params.replacement_cost).abs() < 5.0);
        assert!((est.params.maintenance_linear - true_params.maintenance_linear).abs() < 0.08);
    }
}
