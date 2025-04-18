//! Drift detection algorithms
//!
//! This module contains various statistical algorithms for detecting concept drift
//! in streaming data.

pub mod adwin;

pub use adwin::{AdwinDetector, AdwinConfig};

/// Trait for drift detection algorithms
pub trait DriftDetector {
    /// Update the detector with a new data point
    /// Returns true if drift is detected
    fn update(&mut self, value: f64) -> crate::error::DriftResult<bool>;
    
    /// Check if drift was detected in the last update
    fn drift_detected(&self) -> bool;
    
    /// Reset the detector to initial state
    fn reset(&mut self);
    
    /// Get the current window size (if applicable)
    fn window_size(&self) -> usize;
}

/// Implement the trait for AdwinDetector
impl DriftDetector for AdwinDetector {
    fn update(&mut self, value: f64) -> crate::error::DriftResult<bool> {
        self.update(value)
    }
    
    fn drift_detected(&self) -> bool {
        self.drift_detected()
    }
    
    fn reset(&mut self) {
        self.reset()
    }
    
    fn window_size(&self) -> usize {
        self.window_size()
    }
}