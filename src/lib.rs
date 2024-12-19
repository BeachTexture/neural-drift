//! # Neural Drift
//!
//! A Rust library for detecting and measuring concept drift in machine learning 
//! model predictions over time.
//!
//! ## Features
//!
//! - Statistical drift detection algorithms
//! - Sliding window analysis for streaming data  
//! - Configurable sensitivity thresholds and alerts
//!
//! ## Quick Start
//!
//! ```rust
//! use neural_drift::window::SlidingWindow;
//!
//! // Create a sliding window for recent predictions
//! let mut window: SlidingWindow<f64> = SlidingWindow::new(1000);
//! 
//! // Add new predictions as they arrive
//! window.push(0.85);
//! window.push(0.92);
//! ```

pub mod detectors;
pub mod error;
pub mod window;

pub use error::{DriftError, Result};
pub use window::SlidingWindow;