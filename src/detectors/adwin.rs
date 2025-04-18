//! ADWIN (Adaptive Windowing) drift detection algorithm
//!
//! ADWIN maintains a variable-length window that automatically grows when
//! data is stationary and shrinks when concept drift is detected.

use crate::error::{DriftResult, DriftError};
use std::collections::VecDeque;

/// ADWIN drift detector configuration
#[derive(Debug, Clone)]
pub struct AdwinConfig {
    /// Confidence parameter (default: 0.002)
    pub delta: f64,
    /// Maximum window size (default: 1000)
    pub max_window_size: usize,
    /// Minimum window size before detection (default: 30)
    pub min_window_size: usize,
}

impl Default for AdwinConfig {
    fn default() -> Self {
        Self {
            delta: 0.002,
            max_window_size: 1000,
            min_window_size: 30,
        }
    }
}

/// ADWIN drift detector
#[derive(Debug)]
pub struct AdwinDetector {
    config: AdwinConfig,
    window: VecDeque<f64>,
    sum: f64,
    variance: f64,
    drift_detected: bool,
}

impl AdwinDetector {
    /// Create a new ADWIN detector with default configuration
    pub fn new() -> Self {
        Self::with_config(AdwinConfig::default())
    }

    /// Create a new ADWIN detector with custom configuration
    pub fn with_config(config: AdwinConfig) -> Self {
        Self {
            config,
            window: VecDeque::new(),
            sum: 0.0,
            variance: 0.0,
            drift_detected: false,
        }
    }

    /// Add a new data point and check for drift
    pub fn update(&mut self, value: f64) -> DriftResult<bool> {
        if !value.is_finite() {
            return Err(DriftError::InvalidInput("Value must be finite".to_string()));
        }

        // Add new value to window
        self.window.push_back(value);
        self.sum += value;

        // Maintain maximum window size
        if self.window.len() > self.config.max_window_size {
            if let Some(old_value) = self.window.pop_front() {
                self.sum -= old_value;
            }
        }

        self.drift_detected = false;

        // Only check for drift if we have minimum window size
        if self.window.len() >= self.config.min_window_size {
            self.drift_detected = self.detect_drift()?;
        }

        Ok(self.drift_detected)
    }

    /// Check if drift was detected in the last update
    pub fn drift_detected(&self) -> bool {
        self.drift_detected
    }

    /// Get current window size
    pub fn window_size(&self) -> usize {
        self.window.len()
    }

    /// Get current window mean
    pub fn window_mean(&self) -> f64 {
        if self.window.is_empty() {
            0.0
        } else {
            self.sum / self.window.len() as f64
        }
    }

    /// Reset the detector
    pub fn reset(&mut self) {
        self.window.clear();
        self.sum = 0.0;
        self.variance = 0.0;
        self.drift_detected = false;
    }

    /// Detect drift using ADWIN algorithm
    fn detect_drift(&self) -> DriftResult<bool> {
        let n = self.window.len();
        if n < 2 {
            return Ok(false);
        }

        let window: Vec<f64> = self.window.iter().copied().collect();
        
        // Check all possible splits of the window
        for i in self.config.min_window_size / 2..n - self.config.min_window_size / 2 {
            let n0 = i;
            let n1 = n - i;
            
            if n0 < 1 || n1 < 1 {
                continue;
            }

            // Calculate means for both sub-windows
            let mean0: f64 = window[..i].iter().sum::<f64>() / n0 as f64;
            let mean1: f64 = window[i..].iter().sum::<f64>() / n1 as f64;
            
            // Calculate variances for both sub-windows
            let var0 = window[..i].iter()
                .map(|&x| (x - mean0).powi(2))
                .sum::<f64>() / n0 as f64;
            let var1 = window[i..].iter()
                .map(|&x| (x - mean1).powi(2))
                .sum::<f64>() / n1 as f64;

            // Calculate cut value (threshold for detecting significant difference)
            let harmonic_mean = 1.0 / ((1.0 / n0 as f64) + (1.0 / n1 as f64));
            let cut_value = (2.0 * (2.0 / self.config.delta).ln() / harmonic_mean).sqrt();
            
            // Add variance term for more robust detection
            let variance_term = ((var0 / n0 as f64) + (var1 / n1 as f64)).sqrt();
            let threshold = cut_value + variance_term;

            // Check if difference exceeds threshold
            if (mean0 - mean1).abs() > threshold {
                return Ok(true);
            }
        }

        Ok(false)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_adwin_creation() {
        let detector = AdwinDetector::new();
        assert_eq!(detector.window_size(), 0);
        assert!(!detector.drift_detected());
    }

    #[test]
    fn test_adwin_update() {
        let mut detector = AdwinDetector::new();
        
        // Add stable data - should not detect drift
        for i in 0..50 {
            let result = detector.update(1.0 + (i as f64) * 0.01);
            assert!(result.is_ok());
        }
        
        assert_eq!(detector.window_size(), 50);
    }

    #[test]
    fn test_adwin_drift_detection() {
        let mut detector = AdwinDetector::with_config(AdwinConfig {
            delta: 0.1,
            max_window_size: 100,
            min_window_size: 10,
        });
        
        // Add stable data
        for _ in 0..20 {
            detector.update(1.0).unwrap();
        }
        
        // Add data with significant shift
        for _ in 0..20 {
            let drift = detector.update(5.0).unwrap();
            if drift {
                assert!(detector.drift_detected());
                return;
            }
        }
        
        // Should have detected drift by now
        assert!(detector.drift_detected());
    }

    #[test]
    fn test_invalid_input() {
        let mut detector = AdwinDetector::new();
        let result = detector.update(f64::NAN);
        assert!(result.is_err());
    }

    #[test]
    fn test_window_size_limit() {
        let mut detector = AdwinDetector::with_config(AdwinConfig {
            max_window_size: 5,
            ..Default::default()
        });
        
        for i in 0..10 {
            detector.update(i as f64).unwrap();
        }
        
        assert_eq!(detector.window_size(), 5);
    }
}