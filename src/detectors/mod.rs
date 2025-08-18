//! Drift detection algorithms
//!
//! This module contains implementations of various concept drift detection algorithms.
//! Each detector implements the `DriftDetector` trait, providing a consistent interface
//! for detecting changes in data distributions over time.
//!
//! ## Available Detectors
//!
//! ### ADWIN (Adaptive Windowing)
//!
//! ADWIN is a parameter-free sliding window algorithm that automatically adjusts
//! its window size based on the rate of change detected in the data stream.
//!
//! ```rust
//! use neural_drift::detectors::AdwinDetector;
//! use neural_drift::DriftResult;
//!
//! # fn main() -> DriftResult<()> {
//! let mut detector = AdwinDetector::new(0.002)?;
//! 
//! // Simulate a data stream with a distribution shift
//! let stable_data = vec![0.8, 0.7, 0.9, 0.8, 0.7];
//! let shifted_data = vec![0.3, 0.2, 0.1, 0.2, 0.3];
//! 
//! // Process stable period
//! for value in stable_data {
//!     detector.add_element(value)?;
//! }
//! 
//! // Process shifted data - should detect drift
//! for value in shifted_data {
//!     if detector.add_element(value)? {
//!         println!("Drift detected!");
//!         break;
//!     }
//! }
//! # Ok(())
//! # }
//! ```

pub mod adwin;

pub use adwin::AdwinDetector;