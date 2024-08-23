//! # Neural-Drift
//!
//! A Rust library for detecting and measuring concept drift in machine learning
//! model predictions over time.
//!
//! ## Overview
//!
//! This library provides tools for monitoring ML model performance degradation
//! due to changing data distributions. It implements various statistical tests
//! and sliding window techniques for real-time drift detection.
//!
//! ## Example
//!
//! ```rust
//! use neural_drift::{KolmogorovSmirnovDetector, DriftDetector};
//!
//! let mut detector = KolmogorovSmirnovDetector::new(0.05);
//! let baseline = vec![0.8, 0.7, 0.9, 0.6, 0.85];
//! detector.set_baseline(&baseline);
//!
//! let new_data = vec![0.3, 0.4, 0.2, 0.5, 0.1];
//! if detector.detect_drift(&new_data) {
//!     println!("Drift detected with severity: {:.3}", detector.drift_severity());
//! }
//! ```

pub mod detectors;
pub mod sliding_window;
pub mod error;

// Re-export main types for convenience
pub use detectors::{
    DriftDetector,
    KolmogorovSmirnovDetector,
    PopulationStabilityDetector,
};
pub use sliding_window::SlidingWindow;
pub use error::{DriftError, Result};

/// Configuration for drift detection sensitivity
#[derive(Debug, Clone)]
pub struct DriftConfig {
    /// Statistical significance level (e.g., 0.05 for 95% confidence)
    pub significance_level: f64,
    /// Minimum sample size required for detection
    pub min_sample_size: usize,
    /// Alert threshold for drift severity
    pub alert_threshold: f64,
}

impl Default for DriftConfig {
    fn default() -> Self {
        Self {
            significance_level: 0.05,
            min_sample_size: 30,
            alert_threshold: 0.1,
        }
    }
}