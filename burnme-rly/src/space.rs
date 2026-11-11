//! Space definitions for environments

/// A discrete space with n possible actions.
///
/// Similar to OpenAI Gym's Discrete space, this represents a set of n discrete actions
/// indexed from 0 to n-1.
///
/// # Purpose
///
/// `DiscreteSpace` is used to define:
/// - Action spaces with discrete choices
/// - Classification output spaces
/// - Discrete control problems
///
/// # Key Characteristics
///
/// - **Indexed**: Actions are 0-indexed integers
/// - **Fixed Count**: Exact number of available actions
/// - **Simple Sampling**: Uniform random selection
///
/// # Example
///
/// ```
/// use burnme_rly::space::DiscreteSpace;
///
/// // Create a discrete space with 5 actions
/// let space = DiscreteSpace::new(5);
///
/// // Sample random action
/// let action = space.sample_action();
/// assert!(action < 5);
///
/// // Validate action
/// assert!(space.contains_action(action));
/// ```
///
/// # Use Cases
///
/// - **Multi-tier storage**: [tier_0, tier_1, tier_2, tier_3, tier_4]
/// - **Operation selection**: [read, write, delete, copy, move]
/// - **Classification**: [class_0, class_1, ..., class_n-1]
///
/// # Panics
///
/// - No panics - all methods safely handle edge cases
/// - Contains validation rejects out-of-range values
// Unification D2 (plan P04a, 2026-11-11): canonical DiscreteSpace lives in burnme-rly; eris re-exports.
#[derive(Debug, Clone, Copy)]
pub struct DiscreteSpace {
    /// Number of possible actions
    pub n: usize,
}

impl DiscreteSpace {
    /// Creates a new DiscreteSpace with n actions.
    ///
    /// # Arguments
    ///
    /// * `n` - Number of discrete actions (valid indices: 0 to n-1)
    ///
    /// # Example
    ///
    /// ```
    /// use burnme_rly::space::DiscreteSpace;
    ///
    /// let space = DiscreteSpace::new(3);
    /// assert_eq!(space.n, 3);
    /// ```
    pub fn new(n: usize) -> Self {
        Self { n }
    }

    /// Get number of actions.
    pub fn n(&self) -> usize {
        self.n
    }

    /// Samples a random action and returns the action index.
    ///
    /// This method is more convenient when working with discrete actions
    /// as it returns a `usize` directly rather than a `Vec<f64>`.
    ///
    /// # Returns
    ///
    /// A random action index in the range [0, n).
    ///
    /// # Example
    ///
    /// ```
    /// use burnme_rly::space::DiscreteSpace;
    ///
    /// let space = DiscreteSpace::new(10);
    /// let action = space.sample_action();
    /// assert!(action < 10);
    /// ```
    pub fn sample_action(&self) -> usize {
        use rand::prelude::*;
        use rand::rng;

        let mut rng = rng();
        rng.random_range(0..self.n)
    }

    /// Checks if an action index is valid.
    ///
    /// # Arguments
    ///
    /// * `action` - The action index to check
    ///
    /// # Returns
    ///
    /// `true` if the action is in the range [0, n), `false` otherwise.
    ///
    /// # Example
    ///
    /// ```
    /// use burnme_rly::space::DiscreteSpace;
    ///
    /// let space = DiscreteSpace::new(5);
    /// assert!(space.contains_action(0));
    /// assert!(space.contains_action(4));
    /// assert!(!space.contains_action(5));
    /// ```
    pub fn contains_action(&self, action: usize) -> bool {
        action < self.n
    }
}

impl Default for DiscreteSpace {
    fn default() -> Self {
        Self { n: 10 } // Default: 10 actions
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_discrete_space() {
        let space = DiscreteSpace::new(5);
        assert_eq!(space.n(), 5);

        // A3 resolution: burnme's inherent sample() -> usize is removed; its
        // only caller now uses the eris-compatible sample_action().
        let action = space.sample_action();
        assert!(action < 5);
    }
}
