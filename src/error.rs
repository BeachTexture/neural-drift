//! Error types for the neural-drift library

use thiserror::Error;

/// Result type alias for neural-drift operations
pub type Result<T> = std::result::Result<T, DriftError>;

/// Errors that can occur during drift detection
#[derive(Error, Debug, Clone)]
pub enum DriftError {
    /// No baseline data has been set
    #[error("No baseline data has been set for drift detection")]
    NoBaseline,
    
    /// Provided data is empty
    #[error("Input data is empty")]
    EmptyData,
    
    /// Insufficient data for reliable detection
    #[error("Insufficient data: required {required}, provided {provided}")]
    InsufficientData {
        /// Minimum required sample size
        required: usize,
        /// Actual provided sample size
        provided: usize,
    },
    
    /// Invalid configuration parameters
    #[error("Invalid configuration: {0}")]
    InvalidConfig(String),
    
    /// Invalid data values
    #[error("Invalid data: {0}")]
    InvalidData(String),
    
    /// Statistical computation error
    #[error("Statistical computation failed: {0}")]
    StatisticalError(String),
    
    /// Window operation error
    #[error("Window operation failed: {0}")]
    WindowError(String),
}

impl DriftError {
    /// Create a new statistical error
    pub fn statistical<S: Into<String>>(msg: S) -> Self {
        DriftError::StatisticalError(msg.into())
    }
    
    /// Create a new invalid config error
    pub fn invalid_config<S: Into<String>>(msg: S) -> Self {
        DriftError::InvalidConfig(msg.into())
    }
    
    /// Create a new window error
    pub fn window_error<S: Into<String>>(msg: S) -> Self {
        DriftError::WindowError(msg.into())
    }
}