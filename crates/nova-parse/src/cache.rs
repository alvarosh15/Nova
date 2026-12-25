//! Weight-bounded two-generation cache.

use std::collections::HashMap;
use std::hash::Hash;

/// Approximate LRU with O(1) operations: entries are inserted in the young generation, and when
/// it fills up it becomes the old generation, dropping whatever was not used since.
///
/// Holds at most `capacity` weight plus the most recently inserted entry of each generation.
pub(crate) struct GenCache<K, V> {
    young: HashMap<K, (V, usize)>,
    old: HashMap<K, (V, usize)>,
    young_weight: usize,
    half_capacity: usize,
}

impl<K: Eq + Hash + Copy, V: Clone> GenCache<K, V> {
    pub(crate) fn new(capacity: usize) -> Self {
        Self {
            young: HashMap::new(),
            old: HashMap::new(),
            young_weight: 0,
            half_capacity: (capacity / 2).max(1),
        }
    }

    pub(crate) fn get(&mut self, key: &K) -> Option<V> {
        if let Some((value, _)) = self.young.get(key) {
            return Some(value.clone());
        }
        let (value, weight) = self.old.remove(key)?;
        self.insert(*key, value.clone(), weight);
        Some(value)
    }

    pub(crate) fn insert(&mut self, key: K, value: V, weight: usize) {
        if !self.young.is_empty() && self.young_weight.saturating_add(weight) > self.half_capacity {
            self.old = std::mem::take(&mut self.young);
            self.young_weight = 0;
        }
        if let Some((_, previous)) = self.young.insert(key, (value, weight)) {
            self.young_weight = self.young_weight.saturating_sub(previous);
        }
        self.young_weight = self.young_weight.saturating_add(weight);
    }

    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        self.young.len() + self.old.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stays_bounded_and_keeps_hot_entries() {
        let mut cache = GenCache::new(100);
        cache.insert(0u32, 0u32, 1);
        for i in 1..10_000u32 {
            cache.insert(i, i, 1);
            assert_eq!(cache.get(&0), Some(0));
        }
        assert!(cache.len() <= 101);
        assert_eq!(cache.get(&1), None);
    }

    #[test]
    fn oversized_entry_is_still_served() {
        let mut cache = GenCache::new(10);
        cache.insert(1u32, 'a', 1_000_000);
        assert_eq!(cache.get(&1), Some('a'));
    }
}
