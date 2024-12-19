//! Sliding window implementation for streaming data analysis.
//!
//! This module provides a circular buffer-based sliding window that maintains
//! a fixed-size collection of the most recent data points for drift detection.

use std::collections::VecDeque;

/// A sliding window data structure for maintaining recent data points.
/// 
/// Uses a circular buffer approach to efficiently store the most recent `capacity`
/// data points while discarding older ones.
#[derive(Debug, Clone)]
pub struct SlidingWindow<T> {
    data: VecDeque<T>,
    capacity: usize,
}

impl<T> SlidingWindow<T> {
    /// Creates a new sliding window with the specified capacity.
    ///
    /// # Arguments
    ///
    /// * `capacity` - Maximum number of elements to store in the window
    ///
    /// # Examples
    ///
    /// ```
    /// use neural_drift::window::SlidingWindow;
    ///
    /// let window: SlidingWindow<f64> = SlidingWindow::new(100);
    /// assert_eq!(window.len(), 0);
    /// assert_eq!(window.capacity(), 100);
    /// ```
    pub fn new(capacity: usize) -> Self {
        Self {
            data: VecDeque::with_capacity(capacity),
            capacity,
        }
    }

    /// Adds a new data point to the window.
    ///
    /// If the window is at capacity, the oldest element is removed.
    ///
    /// # Arguments
    ///
    /// * `value` - The value to add to the window
    pub fn push(&mut self, value: T) {
        if self.data.len() >= self.capacity {
            self.data.pop_front();
        }
        self.data.push_back(value);
    }

    /// Returns the number of elements currently in the window.
    pub fn len(&self) -> usize {
        self.data.len()
    }

    /// Returns true if the window contains no elements.
    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }

    /// Returns the maximum capacity of the window.
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Returns true if the window is at full capacity.
    pub fn is_full(&self) -> bool {
        self.data.len() >= self.capacity
    }

    /// Returns an iterator over the elements in the window.
    pub fn iter(&self) -> impl Iterator<Item = &T> {
        self.data.iter()
    }

    /// Clears all elements from the window.
    pub fn clear(&mut self) {
        self.data.clear();
    }

    /// Returns a slice view of the current window contents.
    pub fn as_slices(&self) -> (&[T], &[T]) {
        self.data.as_slices()
    }
}

impl<T> Default for SlidingWindow<T> {
    fn default() -> Self {
        Self::new(1000) // Default capacity of 1000 elements
    }
}

impl<T> FromIterator<T> for SlidingWindow<T> {
    fn from_iter<I: IntoIterator<Item = T>>(iter: I) -> Self {
        let iter = iter.into_iter();
        let (lower, _) = iter.size_hint();
        let mut window = Self::new(lower.max(100)); // Minimum capacity of 100
        
        for item in iter {
            window.push(item);
        }
        
        window
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_new_window() {
        let window: SlidingWindow<i32> = SlidingWindow::new(5);
        assert_eq!(window.len(), 0);
        assert_eq!(window.capacity(), 5);
        assert!(window.is_empty());
        assert!(!window.is_full());
    }

    #[test]
    fn test_push_and_capacity() {
        let mut window = SlidingWindow::new(3);
        
        window.push(1);
        assert_eq!(window.len(), 1);
        assert!(!window.is_full());
        
        window.push(2);
        window.push(3);
        assert_eq!(window.len(), 3);
        assert!(window.is_full());
        
        // Adding fourth element should remove first
        window.push(4);
        assert_eq!(window.len(), 3);
        let values: Vec<_> = window.iter().cloned().collect();
        assert_eq!(values, vec![2, 3, 4]);
    }

    #[test]
    fn test_clear() {
        let mut window = SlidingWindow::new(3);
        window.push(1);
        window.push(2);
        
        assert_eq!(window.len(), 2);
        window.clear();
        assert_eq!(window.len(), 0);
        assert!(window.is_empty());
    }

    #[test]
    fn test_from_iterator() {
        let data = vec![1, 2, 3, 4, 5];
        let window: SlidingWindow<i32> = data.into_iter().collect();
        
        assert_eq!(window.len(), 5);
        let values: Vec<_> = window.iter().cloned().collect();
        assert_eq!(values, vec![1, 2, 3, 4, 5]);
    }
}