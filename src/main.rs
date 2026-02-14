use std::path::PathBuf;

use anyhow::{Context, Result};
use clap::{Parser, ValueEnum};
use rust_1987::data::load_group_records;
use rust_1987::estimate::{
    EstimationConfig, ParamBounds, ParamSteps, ParamVector, WarmStartGrid, estimate_nfxp,
};
use rust_1987::model::RustModel;
use rust_1987::paper::{PaperMode, estimate_groups_1_to_4};
use rust_1987::replicate::{default_targets, format_table, run_replication, write_csv};

#[derive(Debug, Parser)]
#[command(name = "rust_1987")]
#[command(about = "Rust (1987) engine replacement model in Rust")]
struct Cli {
    #[arg(long, default_value = "t8h203")]
    group: String,

    #[arg(long, default_value = "5000.0")]
    binsize: f64,

    #[arg(long, default_value = "90")]
    max_state: usize,

    #[arg(long, default_value = "0.9999")]
    beta: f64,

    #[arg(long, default_value = "data/original_data")]
    data_dir: PathBuf,

    #[arg(long, default_value = "8.0")]
    rc_init: f64,

    #[arg(long, default_value = "0.03")]
    m1_init: f64,

    #[arg(long, default_value = "0.001")]
    m2_init: f64,

    #[arg(long, default_value = "0.0")]
    m0_fixed: f64,

    #[arg(long, default_value = "1.0")]
    rc_min: f64,

    #[arg(long, default_value = "80.0")]
    rc_max: f64,

    #[arg(long, default_value = "0.0001")]
    m1_min: f64,

    #[arg(long, default_value = "1.0")]
    m1_max: f64,

    #[arg(long, default_value = "0.0")]
    m2_min: f64,

    #[arg(long, default_value = "0.05")]
    m2_max: f64,

    #[arg(long, default_value = "2.0")]
    rc_step: f64,

    #[arg(long, default_value = "0.02")]
    m1_step: f64,

    #[arg(long, default_value = "0.001")]
    m2_step: f64,

    #[arg(long, default_value = "200")]
    max_iter: usize,

    #[arg(long, default_value = "0.0001")]
    tol: f64,

    #[arg(long, default_value_t = true)]
    warm_start: bool,

    #[arg(long, default_value = "8")]
    warm_rc_points: usize,

    #[arg(long, default_value = "8")]
    warm_m1_points: usize,

    #[arg(long, default_value = "5")]
    warm_m2_points: usize,

    #[arg(long, default_value_t = false)]
    replicate: bool,

    #[arg(long)]
    replicate_csv: Option<PathBuf>,

    #[arg(long, default_value_t = false)]
    paper_groups_1_4: bool,

    #[arg(long, value_enum, default_value_t = PaperModeCli::Paper1987Col4)]
    paper_mode: PaperModeCli,
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum PaperModeCli {
    Ranielin,
    Paper1987Col4,
}

impl From<PaperModeCli> for PaperMode {
    fn from(value: PaperModeCli) -> Self {
        match value {
            PaperModeCli::Ranielin => PaperMode::Ranielin,
            PaperModeCli::Paper1987Col4 => PaperMode::Paper1987Col4,
        }
    }
}

fn main() -> Result<()> {
    let cli = Cli::parse();

    if cli.paper_groups_1_4 {
        let est = estimate_groups_1_to_4(&cli.data_dir, cli.beta, cli.paper_mode.into())
            .with_context(|| {
                format!(
                    "failed paper-comparable run using {}",
                    cli.data_dir.display()
                )
            })?;
        println!("beta {:.4}", est.beta);
        println!("theta30 {:.3}", est.theta30);
        println!("theta31 {:.3}", est.theta31);
        println!("theta1 {:.3}", est.theta1);
        println!("R {:.3}", est.r);
        println!("N {}", est.n_obs);
        println!("N_replacements {}", est.n_replace);
        println!(
            "objective_log_likelihood {:.3}",
            est.objective_log_likelihood
        );
        println!(
            "objective_log_likelihood_at_rust_col4_params(theta30=0.3489,theta31=0.6394,theta11=2.6275,R=9.7558) {:.3}",
            est.objective_log_likelihood_at_rust_params
        );
        return Ok(());
    }

    if cli.replicate {
        let targets = default_targets();
        let rows = run_replication(&cli.data_dir, cli.beta, &targets)
            .with_context(|| format!("failed replication using {}", cli.data_dir.display()))?;
        let table = format_table(&rows);
        print!("{}", table);

        if let Some(path) = cli.replicate_csv.as_ref() {
            write_csv(path, &rows)?;
            eprintln!("wrote replication CSV to {}", path.display());
        }

        return Ok(());
    }

    let records = load_group_records(&cli.data_dir, &cli.group, cli.binsize, cli.max_state)
        .with_context(|| {
            format!(
                "failed loading group {} from {}",
                cli.group,
                cli.data_dir.display()
            )
        })?;

    let model = RustModel::from_records(&records, cli.beta, cli.max_state);
    let config = EstimationConfig {
        init: ParamVector {
            replacement_cost: cli.rc_init,
            maintenance_linear: cli.m1_init,
            maintenance_quadratic: cli.m2_init,
        },
        bounds: ParamBounds {
            lower: ParamVector {
                replacement_cost: cli.rc_min,
                maintenance_linear: cli.m1_min,
                maintenance_quadratic: cli.m2_min,
            },
            upper: ParamVector {
                replacement_cost: cli.rc_max,
                maintenance_linear: cli.m1_max,
                maintenance_quadratic: cli.m2_max,
            },
        },
        simplex_steps: ParamSteps {
            replacement_cost: cli.rc_step,
            maintenance_linear: cli.m1_step,
            maintenance_quadratic: cli.m2_step,
        },
        max_iter: cli.max_iter,
        tol: cli.tol,
        maintenance_intercept: cli.m0_fixed,
        mileage_scale_thousands: cli.binsize / 1000.0,
        warm_start: if cli.warm_start {
            Some(WarmStartGrid {
                rc_min: cli.rc_min,
                rc_max: cli.rc_max,
                rc_points: cli.warm_rc_points,
                m1_min: cli.m1_min,
                m1_max: cli.m1_max,
                m1_points: cli.warm_m1_points,
                m2_min: cli.m2_min,
                m2_max: cli.m2_max,
                m2_points: cli.warm_m2_points,
            })
        } else {
            None
        },
    };

    let result = estimate_nfxp(&records, &model, config);

    println!("records: {}", records.len());
    println!("group: {}", cli.group);
    println!("beta: {:.6}", cli.beta);
    println!("max_state: {}", cli.max_state);
    println!("maintenance_intercept (fixed): {:.6}", cli.m0_fixed);
    println!(
        "best replacement_cost: {:.6}",
        result.params.replacement_cost
    );
    println!(
        "best maintenance_linear: {:.6}",
        result.params.maintenance_linear
    );
    println!(
        "best maintenance_quadratic: {:.6}",
        result.params.maintenance_quadratic
    );
    println!("log_likelihood: {:.6}", result.log_likelihood);
    println!("optimizer_iterations: {}", result.iterations);

    Ok(())
}
