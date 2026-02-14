use std::collections::HashMap;
use std::fs;
use std::path::Path;

use anyhow::{Context, Result, anyhow};

#[derive(Debug, Clone, Copy)]
pub struct GroupSpec {
    pub rows: usize,
    pub buses: usize,
}

#[derive(Debug, Clone)]
pub struct Record {
    pub bus_id: i32,
    pub period: usize,
    pub state: usize,
    pub decision_replace: bool,
}

pub fn group_specs() -> HashMap<&'static str, GroupSpec> {
    [
        (
            "g870",
            GroupSpec {
                rows: 36,
                buses: 15,
            },
        ),
        ("rt50", GroupSpec { rows: 60, buses: 4 }),
        (
            "t8h203",
            GroupSpec {
                rows: 81,
                buses: 48,
            },
        ),
        (
            "a452372",
            GroupSpec {
                rows: 137,
                buses: 18,
            },
        ),
        (
            "a452374",
            GroupSpec {
                rows: 137,
                buses: 10,
            },
        ),
        (
            "a530872",
            GroupSpec {
                rows: 137,
                buses: 18,
            },
        ),
        (
            "a530874",
            GroupSpec {
                rows: 137,
                buses: 12,
            },
        ),
        (
            "a530875",
            GroupSpec {
                rows: 128,
                buses: 37,
            },
        ),
    ]
    .into_iter()
    .collect()
}

pub fn load_group_records(
    data_dir: &Path,
    group: &str,
    binsize: f64,
    max_state: usize,
) -> Result<Vec<Record>> {
    load_group_records_with_bus_offset(data_dir, group, binsize, max_state, 0)
}

pub fn load_pooled_group_records(
    data_dir: &Path,
    groups: &[&str],
    binsize: f64,
    max_state: usize,
) -> Result<Vec<Record>> {
    let mut all = Vec::new();
    for (i, group) in groups.iter().enumerate() {
        let offset = ((i + 1) as i32) * 100_000;
        let mut g =
            load_group_records_with_bus_offset(data_dir, group, binsize, max_state, offset)?;
        all.append(&mut g);
    }
    all.sort_by_key(|r| (r.bus_id, r.period));
    Ok(all)
}

fn load_group_records_with_bus_offset(
    data_dir: &Path,
    group: &str,
    binsize: f64,
    max_state: usize,
    bus_offset: i32,
) -> Result<Vec<Record>> {
    let specs = group_specs();
    let spec = specs
        .get(group)
        .ok_or_else(|| anyhow!("unknown group {group}"))?;
    let file = data_dir.join(format!("{group}.asc"));

    let vector = read_vectorized_file(&file)?;
    let matrix = reshape_column_major(&vector, spec.rows, spec.buses)?;

    let mut records = Vec::new();
    for bus_col in 0..spec.buses {
        let mut row = vec![0.0; spec.rows];
        for (r, dst) in row.iter_mut().enumerate() {
            *dst = matrix[r][bus_col];
        }

        let bus_id = row[0] as i32 + bus_offset;
        let repl_1 = row[5];
        let repl_2 = row[8];

        let mut mileage_series = row[11..].to_vec();
        let mut replacement_periods = Vec::<usize>::new();

        if repl_1 > 0.0 {
            if let Some(rep_idx_1) = max_index_lt(&mileage_series, repl_1) {
                replacement_periods.push(rep_idx_1);

                if repl_2 > 0.0 {
                    for v in &mut mileage_series {
                        if *v > repl_1 && *v < repl_2 {
                            *v -= repl_1;
                        }
                    }
                    if let Some(rep_idx_2) = max_index_lt(&mileage_series, repl_2) {
                        replacement_periods.push(rep_idx_2);
                        for v in &mut mileage_series {
                            if *v > repl_2 {
                                *v -= repl_2;
                            }
                        }
                    }
                } else {
                    for v in &mut mileage_series {
                        if *v > repl_1 {
                            *v -= repl_1;
                        }
                    }
                }
            }
        }

        let states: Vec<usize> = mileage_series
            .iter()
            .map(|m| ((m / binsize).floor() as usize).min(max_state))
            .collect();

        for (period, state) in states.into_iter().enumerate() {
            let decision_replace = replacement_periods.contains(&period);
            records.push(Record {
                bus_id,
                period,
                state,
                decision_replace,
            });
        }
    }

    records.sort_by_key(|r| (r.bus_id, r.period));
    Ok(records)
}

fn read_vectorized_file(path: &Path) -> Result<Vec<f64>> {
    let text = fs::read_to_string(path)
        .with_context(|| format!("failed reading raw data file {}", path.display()))?;
    let mut values = Vec::new();
    for (i, line) in text.lines().enumerate() {
        let t = line.trim();
        if t.is_empty() {
            continue;
        }
        let v = t
            .parse::<f64>()
            .with_context(|| format!("invalid float at line {} in {}", i + 1, path.display()))?;
        values.push(v);
    }
    Ok(values)
}

fn reshape_column_major(values: &[f64], rows: usize, cols: usize) -> Result<Vec<Vec<f64>>> {
    if values.len() != rows * cols {
        return Err(anyhow!(
            "shape mismatch: got {} values, expected {}",
            values.len(),
            rows * cols
        ));
    }

    let mut out = vec![vec![0.0_f64; cols]; rows];
    for col in 0..cols {
        for row in 0..rows {
            out[row][col] = values[col * rows + row];
        }
    }
    Ok(out)
}

fn max_index_lt(values: &[f64], threshold: f64) -> Option<usize> {
    let mut idx = None;
    for (i, v) in values.iter().enumerate() {
        if *v < threshold {
            idx = Some(i);
        }
    }
    idx
}

#[cfg(test)]
mod tests {
    use super::reshape_column_major;

    #[test]
    fn column_major_reshape_works() {
        let values = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let m = reshape_column_major(&values, 3, 2).expect("shape should match");
        assert_eq!(m[0][0], 1.0);
        assert_eq!(m[1][0], 2.0);
        assert_eq!(m[2][0], 3.0);
        assert_eq!(m[0][1], 4.0);
        assert_eq!(m[1][1], 5.0);
        assert_eq!(m[2][1], 6.0);
    }
}
