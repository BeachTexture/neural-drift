# Neural-Drift

A Rust library for detecting and measuring concept drift in machine learning model predictions over time. Helps ML engineers monitor when their deployed models start performing poorly due to changing data distributions.

## Installation

Add this to your `Cargo.toml`:

```toml
[dependencies]
neural-drift = "0.1.0"
```

## Usage

```rust
use neural_drift::{DriftDetector, KolmogorovSmirnovDetector, SlidingWindow};

// Create a drift detector with KS test
let mut detector = KolmogorovSmirnovDetector::new(0.05); // 5% significance level

// Create sliding window for streaming data
let mut window = SlidingWindow::new(1000); // Keep last 1000 predictions

// Add baseline predictions (training distribution)
let baseline = vec![0.8, 0.7, 0.9, 0.6, 0.85];
detector.set_baseline(&baseline);

// Monitor new predictions
let new_predictions = vec![0.3, 0.4, 0.2, 0.5, 0.1]; // Potential drift
window.add_batch(&new_predictions);

// Check for drift
if detector.detect_drift(window.current_window()) {
    println!("Concept drift detected!");
    let severity = detector.drift_severity();
    println!("Drift severity: {:.3}", severity);
}
```

## Features

- Statistical drift detection algorithms (KS test, Population Stability Index)
- Sliding window analysis for streaming data
- Configurable sensitivity thresholds and alerts
- Real-time drift monitoring capabilities

## Examples

See the `examples/` directory for complete usage examples:

```bash
cargo run --example basic_drift_detection
cargo run --example streaming_monitor
```

## License

MIT License - see LICENSE file for details.