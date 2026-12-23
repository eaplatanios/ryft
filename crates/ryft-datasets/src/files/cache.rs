use std::collections::HashMap;
use std::hash::Hash;
use std::sync::{Arc, Mutex, PoisonError};

use lru::LruCache;

use crate::errors::DatasetError;

/// Values of type `V` that were used recently, up to a total size in bytes.
///
/// Threads that request the same missing value at the same time share a single load. The value that was used last
/// always stays in the cache, even if it exceeds the limit alone. Loading would otherwise start over for each of its
/// examples.
pub(super) struct Cache<K, V> {
    /// Loaded values and the loads in progress.
    state: Mutex<CacheState<K, V>>,

    /// Total size that the values may have.
    maximum_size: usize,
}

/// Contents of a [`Cache`].
struct CacheState<K, V> {
    /// Loaded values with their sizes.
    values: LruCache<K, (Arc<V>, usize)>,

    /// Total size of `values`.
    size: usize,

    /// Values that are being loaded. The loading thread holds the lock of the value until it is available.
    loads: HashMap<K, Arc<Mutex<Option<Arc<V>>>>>,
}

impl<K: Copy + Eq + Hash, V> Cache<K, V> {
    /// Creates an empty cache whose values may have a total size of `maximum_size` bytes.
    pub(super) fn new(maximum_size: usize) -> Self {
        let state = CacheState { values: LruCache::unbounded(), size: 0, loads: HashMap::new() };
        Self { state: Mutex::new(state), maximum_size }
    }

    /// Returns the value for `key`. If it is not in the cache, calls `load`, which returns the value and its size.
    ///
    /// After a failure, the next thread that waits for the value tries to load it again.
    pub(super) fn get_or_load<F: FnOnce() -> Result<(V, usize), DatasetError>>(
        &self,
        key: K,
        load: F,
    ) -> Result<Arc<V>, DatasetError> {
        let pending = {
            let mut state = self.state.lock().unwrap();
            if let Some((value, _)) = state.values.get(&key) {
                return Ok(Arc::clone(value));
            }
            Arc::clone(state.loads.entry(key).or_default())
        };

        // A panic while loading leaves no value behind, so the next thread can simply try again.
        let mut pending = pending.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(value) = &*pending {
            return Ok(Arc::clone(value));
        }

        let (value, size) = load()?;
        let value = Arc::new(value);
        *pending = Some(Arc::clone(&value));

        let mut state = self.state.lock().unwrap();
        state.loads.remove(&key);
        state.values.put(key, (Arc::clone(&value), size));
        state.size += size;
        while state.size > self.maximum_size && state.values.len() > 1 {
            let (_, (_, size)) = state.values.pop_lru().unwrap();
            state.size -= size;
        }

        Ok(value)
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Barrier;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::thread;

    use pretty_assertions::assert_eq;

    use super::*;

    #[test]
    fn test_cache_get_or_load() {
        let cache = Cache::new(10);
        let load_count = AtomicUsize::new(0);
        let get = |key: usize, size| {
            let load = || {
                load_count.fetch_add(1, Ordering::Relaxed);
                Ok((key * 10, size))
            };
            assert_eq!(cache.get_or_load(key, load), Ok(Arc::new(key * 10)));
            load_count.load(Ordering::Relaxed)
        };

        // Using the first value again makes the second one the oldest, so the third value replaces it.
        assert_eq!(get(1, 4), 1);
        assert_eq!(get(2, 4), 2);
        assert_eq!(get(1, 4), 2);
        assert_eq!(get(3, 4), 3);
        assert_eq!(get(1, 4), 3);
        assert_eq!(get(2, 4), 4);

        // A value that is larger than the limit replaces all others and stays until the next one arrives.
        assert_eq!(get(4, 11), 5);
        assert_eq!(get(4, 11), 5);
        assert_eq!(get(1, 4), 6);
        assert_eq!(get(4, 11), 7);
    }

    #[test]
    fn test_cache_get_or_load_concurrent_requests() {
        let cache = Cache::new(1);
        let barrier = Barrier::new(8);
        let load_count = AtomicUsize::new(0);
        thread::scope(|scope| {
            for _ in 0..8 {
                scope.spawn(|| {
                    barrier.wait();
                    let value = cache.get_or_load(0, || {
                        load_count.fetch_add(1, Ordering::Relaxed);
                        Ok(("value", 1))
                    });
                    assert_eq!(value, Ok(Arc::new("value")));
                });
            }
        });
        assert_eq!(load_count.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn test_cache_get_or_load_failures() {
        let cache = Cache::new(1);
        let error = DatasetError::InvalidArgument { message: "no value".to_string() };
        assert_eq!(cache.get_or_load(0, || Err(error.clone())), Err(error));
        thread::scope(|scope| {
            let load = || cache.get_or_load(0, || panic!("no value"));
            assert!(scope.spawn(load).join().is_err());
        });
        assert_eq!(cache.get_or_load(0, || Ok(("value", 1))), Ok(Arc::new("value")));
    }
}
