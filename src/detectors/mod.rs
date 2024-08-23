//! Drift detection algorithms module
//!
//! This module provides various statistical tests for detecting concept drift
//! in machine learning model predictions.

mod kolmogorov_smirnov;
mod population_stability;

pub use kolmogorov_smirnov::KolmogorovSmirnovDetector;
pub use population_stability::PopulationStabilityDetector;

use crate::error::Result;

/// Trait defining the interface for drift detection algorithms
pub trait DriftDetector {
    /// Set the baseline distribution for comparison
    fn set_baseline(&mut self, baseline: &[f64]) -> Result<()>;
    
    /// Detect if drift has occurred in the given data
    fn detect_drift(&mut self, current_data: &[f64]) -> bool;
    
    /// Get the severity score of the last detected drift (0.0 = no drift, 1.0 = maximum drift)
    fn drift_severity(&self) -> f64;
    
    /// Get the p-value or confidence score of the last test
    fn confidence_score(&self) -> f64;
    
    /// Reset the detector state
    fn reset(&mut self);
}

/// Helper function to validate input data
pub(crate) fn validate_data(data: &[f64], min_size: usize) -> Result<()> {
    if data.is_empty() {
        return Err(crate::error::DriftError::EmptyData);
    }
    
    if data.len() < min_size {
        return Err(crate::error::DriftError::InsufficientData {
            required: min_size,
            provided: data.len(),
        });
    }
    
    if data.iter().any(|&x| x.is_nan() || x.is_infinite()) {
        return Err(crate::error::DriftError::InvalidData("Data contains NaN or infinite values".to_string()));
    }
    
    Ok(())
}