//! Encode each Zarr chunk as one Zstandard frame. The chunk grid determines how many bytes to restore,
//! even when a streaming encoder omitted the size from the frame header.

use zstd::bulk::Compressor;
use zstd::compress_bound;
use zstd::zstd_safe::zstd_sys::ZSTD_ErrorCode;
use zstd::zstd_safe::{
    CONTENTSIZE_UNKNOWN, FrameHeaderStatus, FrameType, decompress, find_frame_compressed_size, get_error_name,
    get_frame_header, is_error_kind,
};

/// Checks the level against the [Zarr codec specification](https://extensions.zarr.dev/codecs/zstd/).
/// Level zero selects the library default.
///
/// # Errors
///
/// Rejects levels outside the specified range before the compressor can silently clamp them.
pub(super) fn validate_level(level: i32) -> Result<(), String> {
    if !(-131_072..=22).contains(&level) {
        return Err(format!("expected a Zstandard compression level in `-131072..=22`, got `{level}`"));
    }
    Ok(())
}

/// Returns the output capacity reserved by [`Compressor::compress`] for a chunk of `size` bytes. An unrepresentable
/// capacity saturates at [`usize::MAX`] so adding the input size to the reservation fails.
#[inline]
pub(super) fn encoded_bound(size: usize) -> usize {
    let bound = compress_bound(size);
    if bound > isize::MAX as usize { usize::MAX } else { bound }
}

/// Creates a compressor for all chunks written by one writer. Each call to [`Compressor::compress`] starts a new frame
/// with its own content checksum.
///
/// # Errors
///
/// Returns an error if the level is invalid or the compressor cannot be configured.
pub(super) fn compressor(level: i32) -> Result<Compressor<'static>, String> {
    validate_level(level)?;
    let mut compressor =
        Compressor::new(level).map_err(|error| format!("cannot create Zstandard compressor: {error}"))?;
    compressor
        .include_checksum(true)
        .map_err(|error| format!("cannot enable Zstandard checksums: {error}"))?;
    Ok(compressor)
}

/// Restores exactly `size` bytes from one frame. The decoder verifies any checksum present in the frame.
/// When `checksum` is true, the array metadata also requires the frame to contain one.
///
/// # Errors
///
/// Rejects truncated, concatenated, skippable or corrupt frames, trailing bytes, missing required checksums,
/// excessive window sizes and any mismatch with the decoded chunk size.
pub(super) fn decode(bytes: &[u8], size: usize, checksum: bool) -> Result<Vec<u8>, String> {
    let Ok(FrameHeaderStatus::Complete(header)) = get_frame_header(bytes) else {
        return Err("invalid or incomplete Zstandard frame header".to_string());
    };

    if header.frameType != FrameType::ZSTD_frame || find_frame_compressed_size(bytes) != Ok(bytes.len()) {
        return Err("expected exactly one complete Zstandard frame per chunk".to_string());
    }

    if checksum && header.checksumFlag == 0 {
        return Err("missing required Zstandard checksum".to_string());
    }

    if header.frameContentSize != CONTENTSIZE_UNKNOWN && header.frameContentSize != size as u64 {
        return Err(format!("the Zstandard frame declares {} bytes, expected {}", header.frameContentSize, size));
    }

    // Streaming encoders can advertise a larger window than a small chunk needs. Allow the 8 MiB recommended by RFC
    // 8878, section 3.1.1.1.2. Bulk decoding uses the output buffer itself as history, even for these frames.
    let limit = size.max(8 * 1024 * 1024);
    if header.windowSize > limit as u64 {
        return Err(format!("the Zstandard window of {} bytes exceeds the {}-byte limit", header.windowSize, limit));
    }

    // Neither the grid nor a matching frame header proves how much output the frame contains. For large chunks, grow
    // only when decoding fills the buffer. Drop the old buffer before retrying so the read budget still covers just one
    // decoded chunk.
    let mut capacity = size.min(bytes.len().max(8 << 20));
    loop {
        let mut decoded = Vec::new();
        decoded
            .try_reserve_exact(capacity)
            .map_err(|error| format!("cannot allocate Zstandard output: {error}"))?;
        match decompress(&mut decoded, bytes) {
            Ok(count) if count == size => return Ok(decoded),
            Ok(count) => return Err(format!("the Zstandard chunk decoded to {count} bytes, expected {size}")),
            Err(error) if capacity < size && is_error_kind(error, ZSTD_ErrorCode::ZSTD_error_dstSize_tooSmall) => {
                capacity = capacity.saturating_mul(2).min(size);
            }
            Err(error) => return Err(format!("cannot decompress Zstandard chunk: {}", get_error_name(error))),
        }
    }
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;

    use super::*;

    #[test]
    fn test_validate_level() {
        assert_eq!(
            validate_level(-131_073),
            Err("expected a Zstandard compression level in `-131072..=22`, got `-131073`".to_string()),
        );
        assert_eq!(validate_level(-131_072), Ok(()));
        assert_eq!(validate_level(0), Ok(()));
        assert_eq!(validate_level(22), Ok(()));
        assert_eq!(
            validate_level(23),
            Err("expected a Zstandard compression level in `-131072..=22`, got `23`".to_string()),
        );
    }

    #[test]
    fn test_encoded_bound() {
        let bytes = (0..=255).collect::<Vec<u8>>();
        let encoded = compressor(-1).unwrap().compress(&bytes).unwrap();
        assert!(encoded.len() > bytes.len());
        assert!(encoded.capacity() <= encoded_bound(bytes.len()));
        assert_eq!(encoded_bound(usize::MAX), usize::MAX);
    }

    #[test]
    fn test_compressor() {
        let bytes = [7; 4096];
        let mut encoder = compressor(0).unwrap();
        let encoded = encoder.compress(&bytes).unwrap();
        assert!(encoded.len() < bytes.len());
        assert_eq!(decode(&encoded, bytes.len(), true), Ok(bytes.to_vec()));
        assert_eq!(decode(&encoder.compress(&[]).unwrap(), 0, true), Ok(vec![]));
        assert!(matches!(compressor(23), Err(message) if message == validate_level(23).unwrap_err()));
    }

    #[test]
    fn test_decode() {
        // A single raw block with the last-block bit set, an 8 MiB window and no content size or checksum.
        let mut frame = [0x28, 0xb5, 0x2f, 0xfd, 0, 13 << 3, (3 << 3) | 1, 0, 0, 1, 2, 3];
        assert_eq!(decode(&frame, 3, false), Ok(vec![1, 2, 3]));
        assert_eq!(decode(&frame, 3, true), Err("missing required Zstandard checksum".to_string()));
        assert!(decode(&frame, 2, false).unwrap_err().starts_with("cannot decompress Zstandard chunk: "));
        assert_eq!(decode(&frame, 4, false), Err("the Zstandard chunk decoded to 3 bytes, expected 4".to_string()));
        assert_eq!(
            decode(&frame, usize::MAX, false),
            Err(format!("the Zstandard chunk decoded to 3 bytes, expected {}", usize::MAX)),
        );

        frame[5] = 14 << 3;
        assert_eq!(
            decode(&frame, 3, false),
            Err("the Zstandard window of 16777216 bytes exceeds the 8388608-byte limit".to_string()),
        );
    }

    #[test]
    fn test_decode_large_chunk() {
        // A well-compressed frame can require more output than the first allocation.
        let size = (8 << 20) + 1;
        let frame = compressor(1).unwrap().compress(&vec![7; size]).unwrap();
        let decoded = decode(&frame, size, true).unwrap();
        assert_eq!(decoded.len(), size);
        assert!(decoded.iter().all(|&value| value == 7));
    }

    #[test]
    fn test_decode_invalid_frame() {
        let mut frame = compressor(1).unwrap().compress(b"data").unwrap();
        assert_eq!(decode(&frame, 3, true), Err("the Zstandard frame declares 4 bytes, expected 3".to_string()));
        assert_eq!(decode(&frame[..2], 4, true), Err("invalid or incomplete Zstandard frame header".to_string()));
        let invalid = Err("expected exactly one complete Zstandard frame per chunk".to_string());
        assert_eq!(decode(&frame[..frame.len() - 1], 4, true), invalid);
        assert_eq!(decode(&frame.repeat(2), 8, true), invalid);
        assert_eq!(decode(&[0x50, 0x2a, 0x4d, 0x18, 0, 0, 0, 0], 0, false), invalid);

        // The last four bytes hold the checksum. Verify it even when the array metadata did not require one.
        *frame.last_mut().unwrap() ^= 1;
        assert!(decode(&frame, 4, false).unwrap_err().starts_with("cannot decompress Zstandard chunk: "));
        frame.push(0);
        assert_eq!(decode(&frame, 4, true), invalid);
    }
}
