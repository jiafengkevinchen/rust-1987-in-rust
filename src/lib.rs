//! Rust (1987) bus engine replacement model implementation.
//!
//! This crate provides data loading, model primitives, dynamic programming
//! solution code, and estimators (including a paper-focused replication path).

pub mod data;
pub mod estimate;
pub mod model;
pub mod paper;
pub mod replicate;
pub mod simulate;
pub mod solver;
