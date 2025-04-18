//! Neural Drift - A Rust library for detecting concept drift in machine learning models
//!
//! This library provides statistical algorithms for detecting when the underlying
//! distribution of data changes over time, which can indicate that a machine learning
//! model needs to be retrained or updated.
//!
//! # Features
//!
//! - **Statistical drift detection algorithms**: Implementation of proven algorithms
//!   like ADWIN (Adaptive Windowing) for robust drift detection
//! - **Sliding window analysis**: Efficient processing of streaming data with
//!   configurable window sizes
//! - **Configurable sensitivity**: Adjustable thresholds and parameters for
//!   different use cases and data characteristics
//!
//! # Quick Start
//!
//! ```rust
//! use neural_drift::detectors::AdwinDetector;
//!
//! let mut detector = AdwinDetector::new();
//!
//! // Process streaming data
//! for value in data_stream {
//!     match detector.update(value) {
//!         Ok(drift_detected) => {
//!             if drift_detected {
//!                 println!("Concept drift detected!");
//!                 // Take action: retrain model, alert system, etc.
//!             }
//!         }
//!         Err(e) => eprintln!("Error processing data: {}", e),
//!     }
//! }
//! ```

pub mod detectors;
pub mod error;
pub mod window;

pub use detectors::{AdwinDetector, AdwinConfig, DriftDetector};
pub use error::{DriftError, DriftResult};
pub use window::SlidingWindow;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_library_integration() {
        let mut detector = AdwinDetector::new();
        
        // Test basic functionality
        assert_eq!(detector.window_size(), 0);
        assert!(!detector.drift_detected());
        
        // Add some data points
        for i in 0..10 {
            let result = detector.update(i as f64);
            assert!(result.is_ok());
        }
        
        assert_eq!(detector.window_size(), 10);
    }
}