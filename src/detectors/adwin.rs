//! ADWIN (Adaptive Windowing) drift detection algorithm
//!
//! The ADWIN algorithm maintains a variable-length window that automatically grows
//! and shrinks to detect changes in data distribution. It provides theoretical
//! guarantees about false positive rates.
//!
//! ## Algorithm Overview
//!
//! ADWIN maintains a window of recent observations and uses statistical tests
//! to determine if the data distribution has changed. When a change is detected,
//! it drops older observations from the window.
//!
//! ## References
//!
//! - Bifet, A., & Gavaldà, R. (2007). Learning from time-changing data with adaptive windowing.

use crate::{DriftDetector, DriftError, Result, SlidingWindow, WindowConfig};
use std::collections::VecDeque;

/// ADWIN drift detector
///
/// Implements the Adaptive Windowing algorithm for concept drift detection.
/// The algorithm maintains a variable-size window and detects distribution changes
/// using statistical hypothesis testing.
///
/// # Parameters
///
/// - `delta`: Confidence parameter (0 < delta < 1). Lower values increase sensitivity.
///   Typical values: 0.002 (high sensitivity) to 0.1 (low sensitivity).
///
/// # Example
///
/// ```rust
/// use neural_drift::{AdwinDetector, DriftDetector};
///
/// let mut detector = AdwinDetector::new(0.002);
///
/// // Process a stream of values
/// let values = vec![0.1, 0.12, 0.11, 0.9, 0.88, 0.91];
/// for value in values {
///     match detector.update(value) {
///         Ok(true) => println!("Drift detected at value: {}", value),
///         Ok(false) => println!("No drift detected"),
///         Err(e) => eprintln!("Error: {}", e),
///     }
/// }
/// ```
#[derive(Debug, Clone)]
pub struct AdwinDetector {
    /// Confidence parameter for drift detection
    delta: f64,
    /// Window of recent observations
    window: VecDeque<f64>,
    /// Sum of all values in the window
    total_sum: f64,
    /// Sum of squared values in the window
    variance_sum: f64,
    /// Minimum window size before detection is active
    min_window_size: usize,
}

impl AdwinDetector {
    /// Create a new ADWIN detector
    ///
    /// # Arguments
    ///
    /// * `delta` - Confidence parameter (0 < delta < 1)
    ///             Lower values make the detector more sensitive to changes
    ///
    /// # Panics
    ///
    /// Panics if delta is not between 0 and 1
    ///
    /// # Example
    ///
    /// ```rust
    /// use neural_drift::AdwinDetector;
    ///
    /// let detector = AdwinDetector::new(0.002);  // High sensitivity
    /// let detector = AdwinDetector::new(0.05);   // Medium sensitivity
    /// let detector = AdwinDetector::new(0.1);    // Low sensitivity
    /// ```
    pub fn new(delta: f64) -> Self {
        if delta <= 0.0 || delta >= 1.0 {
            panic!("Delta must be between 0 and 1, got: {}", delta);
        }

        Self {
            delta,
            window: VecDeque::new(),
            total_sum: 0.0,
            variance_sum: 0.0,
            min_window_size: 5, // Minimum samples needed for reliable detection
        }
    }

    /// Set the minimum window size required before drift detection becomes active
    ///
    /// # Arguments
    ///
    /// * `size` - Minimum number of samples needed before detection starts
    ///
    /// # Example
    ///
    /// ```rust
    /// use neural_drift::AdwinDetector;
    ///
    /// let mut detector = AdwinDetector::new(0.002)
    ///     .with_min_window_size(10);
    /// ```
    pub fn with_min_window_size(mut self, size: usize) -> Self {
        self.min_window_size = size;
        self
    }

    /// Calculate the cut threshold for the given window size
    fn calculate_cut_threshold(&self, n: usize) -> f64 {
        if n < 2 {
            return f64::INFINITY;
        }

        let n_f = n as f64;
        let variance = (self.variance_sum - (self.total_sum * self.total_sum) / n_f) / (n_f - 1.0);
        let variance = variance.max(0.0); // Ensure non-negative variance

        let harmonic_mean = 1.0 / ((1.0 / n_f) + (1.0 / n_f));
        let ln_term = (2.0 * (1.0 / self.delta).ln() / n_f).max(0.0);

        (2.0 * variance * ln_term / harmonic_mean + 2.0 * ln_term / (3.0 * harmonic_mean)).sqrt()
    }

    /// Check if drift has occurred by testing different window cuts
    fn detect_drift(&mut self) -> Result<bool> {
        let n = self.window.len();
        if n < self.min_window_size {
            return Ok(false);
        }

        let window_mean = self.total_sum / n as f64;
        let mut cut_sum = 0.0;

        for i in 1..n {
            cut_sum += self.window[i - 1];
            let cut_mean = cut_sum / i as f64;
            let remaining_mean = (self.total_sum - cut_sum) / (n - i) as f64;
            
            let mean_diff = (cut_mean - remaining_mean).abs();
            let threshold = self.calculate_cut_threshold(i) + self.calculate_cut_threshold(n - i);
            
            if mean_diff > threshold {
                // Drift detected, remove old data
                for _ in 0..i {
                    if let Some(removed) = self.window.pop_front() {
                        self.total_sum -= removed;
                        self.variance_sum -= removed * removed;
                    }
                }
                return Ok(true);
            }
        }

        Ok(false)
    }
}

impl DriftDetector for AdwinDetector {
    fn update(&mut self, value: f64) -> Result<bool> {
        if !value.is_finite() {
            return Err(DriftError::InvalidInput(format!("Value must be finite, got: {}", value)));
        }

        // Add new value to window
        self.window.push_back(value);
        self.total_sum += value;
        self.variance_sum += value * value;

        // Check for drift
        self.detect_drift()
    }

    fn reset(&mut self) {
        self.window.clear();
        self.total_sum = 0.0;
        self.variance_sum = 0.0;
    }

    fn window_size(&self) -> usize {
        self.window.len()
    }

    fn is_ready(&self) -> bool {
        self.window.len() >= self.min_window_size
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_adwin_creation() {
        let detector = AdwinDetector::new(0.002);
        assert_eq!(detector.window_size(), 0);
        assert!(!detector.is_ready());
    }

    #[test]
    #[should_panic(expected = "Delta must be between 0 and 1")]
    fn test_invalid_delta() {
        AdwinDetector::new(-0.1);
    }

    #[test]
    fn test_stable_data() {
        let mut detector = AdwinDetector::new(0.002);
        
        // Add stable data
        for _ in 0..20 {
            let drift = detector.update(0.5).unwrap();
            assert!(!drift);
        }
    }

    #[test]
    fn test_drift_detection() {
        let mut detector = AdwinDetector::new(0.002);
        
        // Add stable data
        for _ in 0..10 {
            detector.update(0.1).unwrap();
        }
        
        // Add different data that should trigger drift
        let mut drift_detected = false;
        for _ in 0..10 {
            if detector.update(0.9).unwrap() {
                drift_detected = true;
                break;
            }
        }
        
        assert!(drift_detected);
    }
}