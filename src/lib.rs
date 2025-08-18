//! # Neural Drift
//!
//! A Rust library for detecting and measuring concept drift in machine learning 
//! model predictions over time.
//!
//! This library provides statistical algorithms for detecting when the underlying
//! data distribution changes in streaming scenarios, which is crucial for maintaining
//! machine learning model performance over time.
//!
//! ## Features
//!
//! - **Statistical drift detection algorithms** - Implements ADWIN and other proven methods
//! - **Sliding window analysis for streaming data** - Efficient memory-bounded analysis  
//! - **Configurable sensitivity thresholds and alerts** - Customizable detection parameters
//!
//! ## Quick Start
//!
//! ```rust
//! use neural_drift::{detectors::AdwinDetector, DriftResult};
//!
//! # fn main() -> DriftResult<()> {
//! // Create a new ADWIN detector with default confidence
//! let mut detector = AdwinDetector::new(0.002)?;
//!
//! // Process streaming predictions  
//! let predictions = vec![0.8, 0.7, 0.9, 0.3, 0.2, 0.1];
//!
//! for prediction in predictions {
//!     if detector.add_element(prediction)? {
//!         println!("Concept drift detected!");
//!     }
//! }
//! # Ok(())
//! # }
//! ```
//!
//! ## Sliding Window Analysis
//!
//! ```rust
//! use neural_drift::window::SlidingWindow;
//!
//! // Create a sliding window with capacity of 100 elements
//! let mut window = SlidingWindow::new(100);
//!
//! // Add elements to the window
//! window.push(0.85);
//! window.push(0.82);
//!
//! // Get statistics
//! let mean = window.mean();
//! let variance = window.variance();
//!
//! println!("Window mean: {:.3}, variance: {:.3}", mean, variance);
//! ```

pub mod detectors;
pub mod error;
pub mod window;

/// Re-export commonly used types for convenience
pub use error::{DriftError, DriftResult};
pub use window::SlidingWindow;

/// Trait for all drift detection algorithms
/// 
/// This trait defines the common interface that all drift detectors must implement.
/// It provides a standardized way to add new data points and check for concept drift.
pub trait DriftDetector {
    /// Add a new data element to the detector
    /// 
    /// Returns `true` if concept drift is detected, `false` otherwise.
    /// 
    /// # Arguments
    /// 
    /// * `value` - The new data point to analyze
    /// 
    /// # Returns
    /// 
    /// A `DriftResult<bool>` indicating whether drift was detected
    fn add_element(&mut self, value: f64) -> DriftResult<bool>;
    
    /// Get the total number of elements processed
    fn total_elements(&self) -> usize;
    
    /// Reset the detector to its initial state
    fn reset(&mut self);
}