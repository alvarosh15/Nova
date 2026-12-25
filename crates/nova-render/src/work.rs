//! Deterministic work accounting.

use nova_core::{NovaError, NovaResult};
use std::sync::atomic::{AtomicU64, Ordering};

/// Units charged for interpreting one operator, on a scale where one unit is about one pixel.
pub(crate) const OPERATOR_COST: u64 = 64;

/// Bounds the total work of a page, whatever mix of nested forms, tiles and meshes produces it.
///
/// Nesting depth alone does not stop a file whose forms each invoke the next one several times.
/// The limit counts work instead of time so that results never depend on the speed of the machine.
#[derive(Debug)]
pub struct WorkMeter {
    used: AtomicU64,
    limit: u64,
}

impl WorkMeter {
    /// About 270 million operators or 17 gigapixels, far beyond any useful page.
    pub const DEFAULT_LIMIT: u64 = 1 << 34;

    pub const fn new(limit: u64) -> Self {
        Self {
            used: AtomicU64::new(0),
            limit,
        }
    }

    /// Fails if the page does not have `units` left. Whether some charge fails depends only on the
    /// sum of them all, not on the order in which several threads make them.
    pub fn charge(&self, units: u64) -> NovaResult<()> {
        let used = self.used.fetch_add(units.min(1 << 40), Ordering::Relaxed);
        if used.saturating_add(units) > self.limit {
            return Err(NovaError::LimitExceeded(
                "page needs more work than allowed".into(),
            ));
        }
        Ok(())
    }
}

impl WorkMeter {
    /// Units charged so far.
    pub(crate) fn used(&self) -> u64 {
        self.used.load(Ordering::Relaxed)
    }
}

impl Default for WorkMeter {
    fn default() -> Self {
        Self::new(Self::DEFAULT_LIMIT)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stops_after_the_limit_without_overflowing() {
        let meter = WorkMeter::new(100);
        assert!(meter.charge(60).is_ok());
        assert!(meter.charge(40).is_ok());
        assert!(meter.charge(1).is_err());
        // A single charge cannot exceed the limit either.
        assert!(WorkMeter::new(100).charge(101).is_err());
        for _ in 0..1000 {
            assert!(meter.charge(u64::MAX).is_err());
        }
    }
}
