use std::fs;
use std::path::Path;

use anyhow::Result;

use crate::data::load_group_records;
use crate::estimate::{
    EstimateResult, EstimationConfig, ParamBounds, ParamSteps, ParamVector, WarmStartGrid,
    estimate_nfxp,
};
use crate::model::RustModel;

#[derive(Debug, Clone)]
pub struct ReplicationTarget {
    pub group: String,
    pub binsize: f64,
    pub max_state: usize,
}

#[derive(Debug, Clone)]
pub struct ReplicationRow {
    pub group: String,
    pub binsize: f64,
    pub max_state: usize,
    pub records: usize,
    pub replacement_cost: f64,
    pub maintenance_linear: f64,
    pub maintenance_quadratic: f64,
    pub log_likelihood: f64,
    pub iterations: usize,
}

pub fn default_targets() -> Vec<ReplicationTarget> {
    vec![
        ReplicationTarget {
            group: "t8h203".to_string(),
            binsize: 5_000.0,
            max_state: 90,
        },
        ReplicationTarget {
            group: "a530875".to_string(),
            binsize: 5_000.0,
            max_state: 110,
        },
        ReplicationTarget {
            group: "g870".to_string(),
            binsize: 5_000.0,
            max_state: 80,
        },
    ]
}

pub fn run_replication(
    data_dir: &Path,
    beta: f64,
    targets: &[ReplicationTarget],
) -> Result<Vec<ReplicationRow>> {
    let mut rows = Vec::new();

    for target in targets {
        let records =
            load_group_records(data_dir, &target.group, target.binsize, target.max_state)?;
        let model = RustModel::from_records(&records, beta, target.max_state);

        let config = EstimationConfig {
            init: ParamVector {
                replacement_cost: 10.0,
                maintenance_linear: 0.05,
                maintenance_quadratic: 0.001,
            },
            bounds: ParamBounds {
                lower: ParamVector {
                    replacement_cost: 1.0,
                    maintenance_linear: 0.0001,
                    maintenance_quadratic: 0.0,
                },
                upper: ParamVector {
                    replacement_cost: 80.0,
                    maintenance_linear: 1.0,
                    maintenance_quadratic: 0.05,
                },
            },
            simplex_steps: ParamSteps {
                replacement_cost: 2.0,
                maintenance_linear: 0.03,
                maintenance_quadratic: 0.002,
            },
            max_iter: 150,
            tol: 1e-4,
            maintenance_intercept: 0.0,
            mileage_scale_thousands: target.binsize / 1000.0,
            warm_start: Some(WarmStartGrid {
                rc_min: 2.0,
                rc_max: 60.0,
                rc_points: 8,
                m1_min: 0.001,
                m1_max: 0.2,
                m1_points: 8,
                m2_min: 0.0,
                m2_max: 0.01,
                m2_points: 5,
            }),
        };

        let est: EstimateResult = estimate_nfxp(&records, &model, config);
        rows.push(ReplicationRow {
            group: target.group.clone(),
            binsize: target.binsize,
            max_state: target.max_state,
            records: records.len(),
            replacement_cost: est.params.replacement_cost,
            maintenance_linear: est.params.maintenance_linear,
            maintenance_quadratic: est.params.maintenance_quadratic,
            log_likelihood: est.log_likelihood,
            iterations: est.iterations,
        });
    }

    Ok(rows)
}

pub fn format_table(rows: &[ReplicationRow]) -> String {
    let mut out = String::new();
    out.push_str("group,binsize,max_state,records,replacement_cost,maintenance_linear,maintenance_quadratic,log_likelihood,iterations\n");
    for r in rows {
        out.push_str(&format!(
            "{},{:.0},{},{},{:.6},{:.6},{:.6},{:.6},{}\n",
            r.group,
            r.binsize,
            r.max_state,
            r.records,
            r.replacement_cost,
            r.maintenance_linear,
            r.maintenance_quadratic,
            r.log_likelihood,
            r.iterations
        ));
    }
    out
}

pub fn write_csv(path: &Path, rows: &[ReplicationRow]) -> Result<()> {
    fs::write(path, format_table(rows))?;
    Ok(())
}
