//! # Neural Drift
//!
//! A Rust library for detecting and measuring concept drift in machine learning model predictions over time.
//!
//! This library provides statistical algorithms to detect when the underlying data distribution
//! of your machine learning models changes, helping you maintain model performance in production.
//!
//! ## Features
//!
//! - **Statistical drift detection algorithms**: Implementation of proven drift detection methods
//! - **Sliding window analysis**: Efficient streaming data analysis with configurable windows
//! - **Configurable sensitivity thresholds**: Customizable alerting and detection parameters
//!
//! ## Quick Start
//!
//! ```rust
//! use neural_drift::{AdwinDetector, DriftDetector, WindowConfig};
//!
//! // Create a detector with default configuration
//! let mut detector = AdwinDetector::new(0.002);
//!
//! // Process streaming predictions
//! let predictions = vec![0.1, 0.2, 0.15, 0.8, 0.9, 0.85]; // Example predictions
//! for prediction in predictions {
//!     if let Ok(drift_detected) = detector.update(prediction) {
//!         if drift_detected {
//!             println!("Concept drift detected!");
//!         }
//!     }
//! }
//! ```
//!
//! ## Algorithms
//!
//! ### ADWIN (Adaptive Windowing)
//!
//! The ADWIN algorithm maintains a variable-length window of recent data points and
//! automatically detects changes in the data distribution. It's particularly effective
//! for detecting gradual drift.
//!
//! ```rust
//! use neural_drift::AdwinDetector;
//!
//! let mut detector = AdwinDetector::new(0.001); // Lower delta = higher sensitivity
//! ```

pub mod detectors;
pub mod error;
pub mod window;

pub use detectors::AdwinDetector;
pub use error::{DriftError, Result};
pub use window::{SlidingWindow, WindowConfig};

/// Trait for drift detection algorithms
///
/// All drift detectors implement this trait, providing a consistent interface
/// for detecting concept drift in streaming data.
pub trait DriftDetector {
    /// Update the detector with a new data point
    ///
    /// # Arguments
    ///
    /// * `value` - The new data point (typically a prediction error or model output)
    ///
    /// # Returns
    ///
    /// * `Ok(true)` if drift is detected
    /// * `Ok(false)` if no drift is detected
    /// * `Err(DriftError)` if an error occurs during processing
    ///
    /// # Example
    ///
    /// ```rust
    /// use neural_drift::{AdwinDetector, DriftDetector};
    ///
    /// let mut detector = AdwinDetector::new(0.002);
    /// let drift_detected = detector.update(0.5)?;
    /// # Ok::<(), neural_drift::DriftError>(())
    /// ```
    fn update(&mut self, value: f64) -> Result<bool>;

    /// Reset the detector to its initial state
    ///
    /// This clears all accumulated data and resets internal state.
    fn reset(&mut self);

    /// Get the current window size (if applicable)
    ///
    /// Returns the number of data points currently being considered by the detector.
    fn window_size(&self) -> usize;

    /// Check if the detector has enough data to make reliable predictions
    ///
    /// Some detectors require a minimum number of data points before they can
    /// reliably detect drift.
    fn is_ready(&self) -> bool;
}