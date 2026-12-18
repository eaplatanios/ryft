//! Encode and validate the index at the end of each [Zarr shard][spec]. The index lists the offset and length of each
//! inner chunk in row-major grid order. The chunks can appear in a different order in storage.
//!
//! [spec]: https://zarr-specs.readthedocs.io/en/latest/v3/codecs/sharding-indexed/

use std::ops::Range;

/// A pair of `u64::MAX` values marks an absent chunk. Edge shards still have a full grid of index entries.
const MISSING: [u8; 16] = [u8::MAX; 16];

/// The offset table for one storage object. Keeping the original bytes lets a reader validate the checksum and look up
/// ranges without copying the table.
#[derive(Debug)]
pub(super) struct ShardIndex {
    /// Little-endian pairs. The allocation also has space for the trailing CRC32C checksum.
    bytes: Vec<u8>,
}

impl ShardIndex {
    /// Reserves the index for `count` inner chunks after the writer has checked [`Self::byte_count`] and its budget.
    pub(super) fn new(count: usize) -> Self {
        Self { bytes: Vec::with_capacity(Self::byte_count(count).unwrap()) }
    }

    /// Returns the full encoded size, including the checksum, or an error if it cannot fit in a single buffer.
    pub(super) fn byte_count(count: usize) -> Result<usize, String> {
        count
            .checked_mul(16)
            .and_then(|length| length.checked_add(4))
            .filter(|&length| length <= isize::MAX as usize)
            .ok_or_else(|| "the Zarr shard index is too large".to_string())
    }

    /// Resolves an inner chunk to the bytes required from storage. Reject a missing chunk only when requested so
    /// padding outside the array can remain absent without silently filling missing checkpoint data.
    pub(super) fn range(&self, index: usize) -> Result<Range<u64>, String> {
        let entries = self.bytes.as_chunks::<16>().0;
        let entry = entries.get(index).ok_or_else(|| format!("inner chunk {index} is outside the Zarr shard index"))?;
        if *entry == MISSING {
            return Err(format!("inner chunk {index} is missing from the Zarr shard"));
        }
        entry_range(entry)
    }

    /// Appends a chunk in grid order. The offset is relative to the beginning of the shard.
    pub(super) fn push(&mut self, offset: u64, length: u64) {
        self.bytes.extend_from_slice(&offset.to_le_bytes());
        self.bytes.extend_from_slice(&length.to_le_bytes());
    }

    /// Appends the [CRC32C checksum](https://zarr-specs.readthedocs.io/en/latest/v3/codecs/crc32c/) of the index.
    pub(super) fn encode(mut self) -> Vec<u8> {
        let checksum = crc32c(&self.bytes);
        self.bytes.extend_from_slice(&checksum.to_le_bytes());
        self.bytes
    }

    /// Validates the index against the `data_length` bytes preceding it. For chunks stored out of grid order,
    /// allow one temporary pointer per entry in the read budget. An ordered shard needs no extra allocation.
    pub(super) fn decode(mut bytes: Vec<u8>, data_length: u64) -> Result<Self, String> {
        let Some((table, checksum)) = bytes.split_last_chunk::<4>() else {
            return Err("missing Zarr shard index checksum".to_string());
        };

        let (entries, remainder) = table.as_chunks::<16>();

        if !remainder.is_empty() {
            return Err("incomplete Zarr shard index entry".to_string());
        }

        if crc32c(table) != u32::from_le_bytes(*checksum) {
            return Err("invalid Zarr shard index checksum".to_string());
        }

        let present = entries.iter().filter(|entry| **entry != MISSING);
        if present.clone().is_sorted_by_key(offset) {
            validate_ranges(present, data_length)?;
        } else {
            // Sort references so lookups still use the original grid order.
            let mut order = Vec::<&[u8; 16]>::new();
            order
                .try_reserve_exact(entries.len())
                .map_err(|error| format!("cannot validate Zarr shard index: {error}"))?;
            order.extend(present);
            order.sort_unstable_by_key(|entry| offset(entry));
            validate_ranges(order.into_iter(), data_length)?;
        }

        bytes.truncate(table.len());

        Ok(Self { bytes })
    }
}

/// Checks disjointness in physical order. Gaps are valid, but no chunk may share data or extend into the index.
fn validate_ranges<'o>(entries: impl Iterator<Item = &'o [u8; 16]>, data_length: u64) -> Result<(), String> {
    let mut previous_end = 0;
    for entry in entries {
        let range = entry_range(entry)?;
        if range.end > data_length {
            return Err("inner chunk extends past the Zarr shard data".to_string());
        }
        if range.start < previous_end {
            return Err("overlapping inner chunks in the Zarr shard".to_string());
        }
        previous_end = range.end;
    }
    Ok(())
}

/// Reads the first integer in an index entry.
fn offset(entry: &[u8; 16]) -> u64 {
    u64::from_le_bytes(entry[..8].try_into().unwrap())
}

/// Checks the offset and size of a present chunk before forming its range.
fn entry_range(entry: &[u8; 16]) -> Result<Range<u64>, String> {
    let start = offset(entry);
    let length = u64::from_le_bytes(entry[8..].try_into().unwrap());
    if start == u64::MAX || length == u64::MAX || length == 0 {
        return Err("invalid offset or length in the Zarr shard index".to_string());
    }
    let end = start.checked_add(length).ok_or_else(|| "the Zarr shard range overflows `u64`".to_string())?;
    Ok(start..end)
}

/// Computes CRC32C over the encoded index using the reflected Castagnoli polynomial.
fn crc32c(bytes: &[u8]) -> u32 {
    const TABLE: [u32; 256] = {
        let mut table = [0; 256];
        let mut index = 0;
        while index < table.len() {
            let mut value = index as u32;
            let mut bit = 0;
            while bit < 8 {
                value = (value >> 1) ^ if value & 1 == 0 { 0 } else { 0x82f6_3b78 };
                bit += 1;
            }
            table[index] = value;
            index += 1;
        }
        table
    };

    let mut checksum = u32::MAX;
    for &byte in bytes {
        checksum = (checksum >> 8) ^ TABLE[(checksum as u8 ^ byte) as usize];
    }
    !checksum
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;

    use super::*;

    /// Encodes the supplied pairs with a valid checksum so a malformed entry reaches the range checks.
    fn encoded(entries: &[(u64, u64)]) -> Vec<u8> {
        let mut index = ShardIndex::new(entries.len());
        for &(offset, length) in entries {
            index.push(offset, length);
        }
        index.encode()
    }

    #[test]
    fn test_shard_index_new() {
        let index = ShardIndex::new(4);
        assert!(index.bytes.is_empty());
        assert!(index.bytes.capacity() >= 68);
    }

    #[test]
    fn test_shard_index_byte_count() {
        assert_eq!(ShardIndex::byte_count(4), Ok(68));
        let too_large = Err("the Zarr shard index is too large".to_string());
        assert_eq!(ShardIndex::byte_count(isize::MAX as usize / 16 + 1), too_large);
        assert_eq!(ShardIndex::byte_count(usize::MAX), too_large);
    }

    #[test]
    fn test_shard_index_range() {
        let bytes = encoded(&[(1, 3), (u64::MAX, u64::MAX), (8, 2)]);
        let index = ShardIndex::decode(bytes, 10).unwrap();
        assert_eq!(index.range(0), Ok(1..4));
        assert_eq!(index.range(1), Err("inner chunk 1 is missing from the Zarr shard".to_string()));
        assert_eq!(index.range(2), Ok(8..10));
        assert_eq!(index.range(3), Err("inner chunk 3 is outside the Zarr shard index".to_string()));
    }

    #[test]
    fn test_shard_index_push() {
        let mut index = ShardIndex::new(2);
        index.push(0, 3);
        index.push(3, 8);
        assert_eq!(index.range(0), Ok(0..3));
        assert_eq!(index.range(1), Ok(3..11));
    }

    #[test]
    fn test_shard_index_encode() {
        // Both values exceed 32 bits. Go's Castagnoli table produced the checksum independently.
        assert_eq!(
            encoded(&[(0x1_0000_0003, 0x2_0000_0004)]),
            vec![3, 0, 0, 0, 1, 0, 0, 0, 4, 0, 0, 0, 2, 0, 0, 0, 0xc5, 0x8f, 0x83, 0xfe],
        );
    }

    #[test]
    fn test_shard_index_decode() {
        // The second chunk precedes the first in storage. Sorting for validation must preserve their logical order.
        let bytes = encoded(&[(2, 4), (0, 2)]);
        let index = ShardIndex::decode(bytes.clone(), 6).unwrap();
        assert_eq!(index.range(0), Ok(2..6));
        assert_eq!(index.range(1), Ok(0..2));
        assert_eq!(index.encode(), bytes);
    }

    #[test]
    fn test_shard_index_decode_invalid_bytes() {
        assert_eq!(ShardIndex::decode(vec![0; 3], 0).unwrap_err(), "missing Zarr shard index checksum");
        assert_eq!(ShardIndex::decode(vec![0; 19], 0).unwrap_err(), "incomplete Zarr shard index entry");

        let mut corrupt = encoded(&[(0, 3)]);
        corrupt[0] ^= 1;
        assert_eq!(ShardIndex::decode(corrupt, 4).unwrap_err(), "invalid Zarr shard index checksum");
    }

    #[test]
    fn test_shard_index_decode_invalid_ranges() {
        for entry in [(u64::MAX, 1), (0, u64::MAX), (2, 0)] {
            assert_eq!(
                ShardIndex::decode(encoded(&[entry]), u64::MAX).unwrap_err(),
                "invalid offset or length in the Zarr shard index",
            );
        }
        assert_eq!(
            ShardIndex::decode(encoded(&[(u64::MAX - 1, 2)]), u64::MAX).unwrap_err(),
            "the Zarr shard range overflows `u64`",
        );
        assert_eq!(
            ShardIndex::decode(encoded(&[(3, 2)]), 4).unwrap_err(),
            "inner chunk extends past the Zarr shard data",
        );

        // The range checks must reject both sorted and unsorted overlaps.
        for entries in [[(0, 3), (2, 1)], [(2, 1), (0, 3)], [(0, 2), (0, 2)]] {
            assert_eq!(
                ShardIndex::decode(encoded(&entries), 3).unwrap_err(),
                "overlapping inner chunks in the Zarr shard",
            );
        }
    }

    #[test]
    fn test_crc32c() {
        assert_eq!(crc32c(b"123456789"), 0xe306_9283);
    }
}
