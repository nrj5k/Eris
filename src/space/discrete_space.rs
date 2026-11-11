use super::Space;

pub use burnme_rly::space::DiscreteSpace;

impl Space for DiscreteSpace {
    fn dim(&self) -> usize {
        // Discrete space has dimension 1 (single action index)
        1
    }

    fn sample(&self) -> Vec<f64> {
        // Returns a single-element vector with the action index as f64
        vec![self.sample_action() as f64]
    }

    fn contains(&self, value: &[f64]) -> bool {
        if value.len() != 1 {
            return false;
        }

        // Check if the value is a valid integer within bounds
        let action = value[0];

        // Invariant-suite finding 2 (2026-11-11): reject non-finite actions
        // (NaN as usize saturates to 0 and slipped through the fractional check;
        // BoxSpace already rejects NaN).
        if !action.is_finite() {
            return false;
        }

        // Action must be non-negative
        if action < 0.0 {
            return false;
        }

        // Action must be an integer (with tolerance for floating point)
        let action_int = action as usize;
        if (action - action_int as f64).abs() > 1e-10 {
            return false;
        }

        // Action must be within bounds
        action_int < self.n
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Invariant: contains() accepts every in-range integer-valued action and
    /// rejects out-of-range, negative, fractional, and wrong-dimension inputs.
    #[test]
    fn test_contains_bounds_and_rejects_invalid() {
        let space = DiscreteSpace::new(5);
        assert_eq!(space.dim(), 1, "discrete space is single-dimensional");
        for action in 0..5 {
            assert!(
                space.contains_action(action),
                "action {} must be valid",
                action
            );
            assert!(
                space.contains(&[action as f64]),
                "action {} must be contained",
                action
            );
        }
        assert!(!space.contains_action(5), "n itself must be out of range");
        assert!(!space.contains(&[5.0]));
        assert!(!space.contains(&[-1.0]), "negative actions are invalid");
        assert!(!space.contains(&[4.5]), "fractional actions are invalid");
        assert!(!space.contains(&[]), "wrong dimension is invalid");
        assert!(!space.contains(&[2.0, 3.0]), "wrong dimension is invalid");
    }

    /// Invariant: sampled actions are always valid members of the space.
    #[test]
    fn test_sample_action_valid_over_many_draws() {
        let space = DiscreteSpace::new(7);
        for _ in 0..1000 {
            let action = space.sample_action();
            assert!(
                space.contains_action(action),
                "sampled action {} out of range",
                action
            );
            let sample = space.sample();
            assert_eq!(sample.len(), 1);
            assert!(
                space.contains(&sample),
                "Space::sample must satisfy contains"
            );
        }
    }

    // Invariant-suite finding 2 (2026-11-11): non-finite actions are now rejected.
    #[test]
    fn test_contains_rejects_nan() {
        let space = DiscreteSpace::new(5);
        assert!(
            !space.contains(&[f64::NAN]),
            "NaN must not be a valid action"
        );
    }
}
