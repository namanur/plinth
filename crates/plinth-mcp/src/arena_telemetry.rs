//! Spec 11I — TigerStyle Static Startup Arena, Compact Telemetry & 64x64 `/dev/shm` Diffs.
//!
//! Pure-Rust, zero-external-crate implementation (edition 2021, `std` only).

use std::fmt::Write as _;
use std::fs::{self, File};
use std::io::{self, Write as _};
use std::mem::{align_of, size_of};
use std::path::{Path, PathBuf};

/// Pre-allocated fixed-capacity bump arena allocated once at startup.
///
/// Never reallocates on the hot path and resets in O(1).
pub struct StaticArena {
    buffer: Vec<u8>,
    offset: usize,
    capacity: usize,
}

impl StaticArena {
    /// Allocate a fixed-capacity arena buffer once at startup.
    pub fn new(bytes: usize) -> Self {
        let mut buffer = Vec::with_capacity(bytes);
        buffer.resize(bytes, 0);
        Self {
            buffer,
            offset: 0,
            capacity: bytes,
        }
    }

    /// Allocate a properly aligned mutable slice of `count` elements of `T`.
    ///
    /// Returns `None` if the arena does not have sufficient remaining capacity
    /// or if size arithmetic overflows. Never reallocates.
    pub fn alloc_slice<T: Copy + Default>(&mut self, count: usize) -> Option<&mut [T]> {
        let align = align_of::<T>();
        let elem_size = size_of::<T>();
        let base_addr = self.buffer.as_ptr() as usize;
        let current_addr = base_addr.checked_add(self.offset)?;
        let misalign = current_addr % align;
        let padding = if misalign == 0 { 0 } else { align - misalign };

        let aligned_offset = self.offset.checked_add(padding)?;
        let byte_len = elem_size.checked_mul(count)?;
        let end_offset = aligned_offset.checked_add(byte_len)?;

        if end_offset > self.capacity {
            return None;
        }

        let ptr = unsafe { self.buffer.as_mut_ptr().add(aligned_offset) as *mut T };
        debug_assert_eq!((ptr as usize) % align, 0);

        let default_val = T::default();
        for i in 0..count {
            unsafe {
                ptr.add(i).write(default_val);
            }
        }

        self.offset = end_offset;
        Some(unsafe { std::slice::from_raw_parts_mut(ptr, count) })
    }

    /// Reset the arena allocation cursor to 0 in O(1) without freeing memory.
    #[inline]
    pub fn reset(&mut self) {
        self.offset = 0;
    }

    /// Bytes currently consumed since startup or the last [`StaticArena::reset`].
    #[inline]
    pub fn used_bytes(&self) -> usize {
        self.offset
    }

    /// Fixed total capacity in bytes.
    #[inline]
    pub fn capacity_bytes(&self) -> usize {
        self.capacity
    }

    /// Raw base pointer of the backing allocation (useful for verifying zero reallocation).
    #[inline]
    pub fn base_ptr(&self) -> *const u8 {
        self.buffer.as_ptr()
    }
}

/// Compact per-anchor telemetry record emitted per rendered frame.
#[derive(Debug, Clone, PartialEq)]
pub struct AnchorTelemetry {
    pub name: String,
    pub ndc: [f32; 3],
    pub visible: bool,
    pub occluder_part_id: Option<u32>,
}

/// Compact per-frame telemetry snapshot designed to serialize into 2–4 KiB JSON.
#[derive(Debug, Clone, PartialEq)]
pub struct FrameTelemetry {
    pub frame_hash: u128,
    pub width: u32,
    pub height: u32,
    pub changed_pixel_count: u32,
    pub dirty_bbox: [u32; 4],
    pub screen_coverage_pct: f32,
    pub anchors: Vec<AnchorTelemetry>,
}

impl FrameTelemetry {
    /// Zero-crate compact JSON serializer (no pretty-printing whitespace).
    ///
    /// Formats `frame_hash` as a 32-character lowercase hex string so 128-bit
    /// Merkle digests survive JSON parsers without IEEE-754 precision loss.
    pub fn to_compact_json(&self) -> String {
        let mut out = String::with_capacity(256 + self.anchors.len() * 96);
        let _ = write!(
            out,
            "{{\"frame_hash\":\"{:032x}\",\"width\":{},\"height\":{},\"changed_pixel_count\":{},\"dirty_bbox\":[{},{},{},{}],\"screen_coverage_pct\":{:.2},\"anchors\":[",
            self.frame_hash,
            self.width,
            self.height,
            self.changed_pixel_count,
            self.dirty_bbox[0],
            self.dirty_bbox[1],
            self.dirty_bbox[2],
            self.dirty_bbox[3],
            self.screen_coverage_pct
        );

        for (i, a) in self.anchors.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            out.push_str("{\"name\":");
            push_json_escaped_str(&mut out, &a.name);
            let _ = write!(
                out,
                ",\"ndc\":[{:.4},{:.4},{:.4}],\"visible\":{},\"occluder_part_id\":",
                a.ndc[0], a.ndc[1], a.ndc[2], a.visible
            );
            match a.occluder_part_id {
                Some(id) => {
                    let _ = write!(out, "{id}");
                }
                None => out.push_str("null"),
            }
            out.push('}');
        }

        out.push_str("]}");
        out
    }
}

/// Escape a UTF-8 string as a quoted JSON string literal.
fn push_json_escaped_str(out: &mut String, s: &str) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0C}' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

/// `64×64` RGBA preview buffer diff and atomic `/dev/shm` writer.
pub struct PreviewDiff64;

impl PreviewDiff64 {
    pub const WIDTH: usize = 64;
    pub const HEIGHT: usize = 64;
    pub const BYTE_LEN: usize = Self::WIDTH * Self::HEIGHT * 4; // 16,384 bytes

    /// Compare two `64×64` RGBA frames and return `(changed_pixel_count, dirty_bbox)`.
    ///
    /// `dirty_bbox` is `[min_x, min_y, max_x, max_y]` (inclusive pixel coordinates),
    /// or `[0, 0, 0, 0]` when `changed_pixel_count == 0`.
    pub fn diff_from(
        prev: &[u8; Self::BYTE_LEN],
        curr: &[u8; Self::BYTE_LEN],
    ) -> (u32, [u32; 4]) {
        let mut changed: u32 = 0;
        let mut min_x: u32 = u32::MAX;
        let mut min_y: u32 = u32::MAX;
        let mut max_x: u32 = 0;
        let mut max_y: u32 = 0;

        for y in 0..Self::HEIGHT {
            let row_start = y * Self::WIDTH * 4;
            for x in 0..Self::WIDTH {
                let p = row_start + x * 4;
                if prev[p..p + 4] != curr[p..p + 4] {
                    changed += 1;
                    let xu = x as u32;
                    let yu = y as u32;
                    if xu < min_x {
                        min_x = xu;
                    }
                    if yu < min_y {
                        min_y = yu;
                    }
                    if xu > max_x {
                        max_x = xu;
                    }
                    if yu > max_y {
                        max_y = yu;
                    }
                }
            }
        }

        if changed == 0 {
            (0, [0, 0, 0, 0])
        } else {
            (changed, [min_x, min_y, max_x, max_y])
        }
    }

    /// Atomically write a `64×64` RGBA preview (`16,384` bytes) to `/dev/shm/<name>`,
    /// falling back to `/tmp/<name>` if `/dev/shm` is unavailable.
    ///
    /// Rejects path separators and `..` traversal in `name`.
    pub fn write_shm_preview(name: &str, rgba: &[u8; Self::BYTE_LEN]) -> io::Result<String> {
        if name.is_empty()
            || name.contains('/')
            || name.contains('\\')
            || name.contains("..")
            || name.contains('\0')
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "invalid shm preview name",
            ));
        }

        let shm_dir = Path::new("/dev/shm");
        let base_dir: PathBuf = if shm_dir.is_dir() {
            shm_dir.to_path_buf()
        } else {
            PathBuf::from("/tmp")
        };

        let final_path = base_dir.join(name);
        let tmp_name = format!(".{name}.tmp.{}", std::process::id());
        let tmp_path = base_dir.join(tmp_name);

        let write_result = (|| -> io::Result<()> {
            let mut file = File::create(&tmp_path)?;
            file.write_all(rgba)?;
            file.flush()?;
            drop(file);
            fs::rename(&tmp_path, &final_path)?;
            Ok(())
        })();

        if let Err(err) = write_result {
            let _ = fs::remove_file(&tmp_path);
            return Err(err);
        }

        Ok(final_path.to_string_lossy().into_owned())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn static_arena_pointer_stability_and_alignment() {
        let mut arena = StaticArena::new(1024);
        let initial_ptr = arena.base_ptr();
        assert_eq!(arena.capacity_bytes(), 1024);
        assert_eq!(arena.used_bytes(), 0);

        // Mixed alignments: u8 -> u32 -> u64 -> [f32; 4]
        let bytes = arena.alloc_slice::<u8>(3).expect("u8 slice");
        bytes.copy_from_slice(&[1, 2, 3]);
        assert_eq!(arena.base_ptr(), initial_ptr);

        let ints = arena.alloc_slice::<u32>(4).expect("u32 slice");
        assert_eq!((ints.as_ptr() as usize) % align_of::<u32>(), 0);
        ints.copy_from_slice(&[10, 20, 30, 40]);

        let longs = arena.alloc_slice::<u64>(2).expect("u64 slice");
        assert_eq!((longs.as_ptr() as usize) % align_of::<u64>(), 0);
        longs.copy_from_slice(&[0xDEAD_BEEF, 0xCAFE_BABE]);

        let used_first = arena.used_bytes();
        assert!(used_first > 0 && used_first <= 1024);
        assert_eq!(arena.base_ptr(), initial_ptr);

        // Over-capacity allocation must fail cleanly with None and NOT reallocate.
        assert!(arena.alloc_slice::<u8>(2048).is_none());
        assert_eq!(arena.base_ptr(), initial_ptr);
        assert_eq!(arena.used_bytes(), used_first);

        // O(1) reset restores offset without reallocating.
        arena.reset();
        assert_eq!(arena.used_bytes(), 0);
        assert_eq!(arena.base_ptr(), initial_ptr);

        let reused = arena.alloc_slice::<u64>(4).expect("reused u64 slice");
        assert_eq!(reused.len(), 4);
        assert!(reused.iter().all(|&v| v == 0));
        assert_eq!(arena.base_ptr(), initial_ptr);
    }

    #[test]
    fn compact_json_telemetry_22_anchors_under_4kib() {
        let anchors: Vec<AnchorTelemetry> = (0..22)
            .map(|i| AnchorTelemetry {
                name: format!("anchor_{i:02}"),
                ndc: [
                    (i as f32 / 22.0) * 2.0 - 1.0,
                    (i as f32 * 0.1).sin(),
                    0.25 + i as f32 * 0.01,
                ],
                visible: i % 3 != 0,
                occluder_part_id: if i % 3 == 0 { Some(i + 10) } else { None },
            })
            .collect();

        let telemetry = FrameTelemetry {
            frame_hash: 0x0123_4567_89ab_cdef_fedc_ba98_7654_3210,
            width: 1280,
            height: 720,
            changed_pixel_count: 142,
            dirty_bbox: [10, 12, 48, 52],
            screen_coverage_pct: 64.25,
            anchors,
        };

        let json = telemetry.to_compact_json();
        assert!(
            json.len() < 4096,
            "telemetry JSON ({} B) exceeded 4 KiB budget",
            json.len()
        );
        assert!(!json.contains('\n'));
        assert!(json.starts_with('{') && json.ends_with('}'));
        assert!(json.contains("\"frame_hash\":\"0123456789abcdeffedcba9876543210\""));
        assert!(json.contains("\"anchor_00\""));
        assert!(json.contains("\"anchor_21\""));
        assert!(json.contains("\"occluder_part_id\":10"));
        assert!(json.contains("\"occluder_part_id\":null"));
    }

    #[test]
    fn preview_diff64_accuracy_and_shm_roundtrip() {
        let prev = [0u8; PreviewDiff64::BYTE_LEN];
        let mut curr = prev;

        // Identical frames -> 0 diff.
        assert_eq!(PreviewDiff64::diff_from(&prev, &curr), (0, [0, 0, 0, 0]));

        // Flip a 3x2 rectangle at x in 10..=12, y in 20..=21.
        for y in 20..=21_usize {
            for x in 10..=12_usize {
                let p = (y * PreviewDiff64::WIDTH + x) * 4;
                curr[p] = 255;
                curr[p + 1] = 128;
                curr[p + 2] = 64;
                curr[p + 3] = 255;
            }
        }
        assert_eq!(
            PreviewDiff64::diff_from(&prev, &curr),
            (6, [10, 20, 12, 21])
        );

        // Atomic /dev/shm write/read round-trip + cleanup.
        let shm_name = format!("plinth_test_preview_{}.rgba", std::process::id());
        let written_path = PreviewDiff64::write_shm_preview(&shm_name, &curr)
            .expect("write_shm_preview failed");
        let read_back = fs::read(&written_path).expect("read shm preview failed");
        assert_eq!(read_back.len(), PreviewDiff64::BYTE_LEN);
        assert_eq!(read_back.as_slice(), &curr[..]);

        fs::remove_file(&written_path).expect("cleanup shm preview failed");

        // Reject traversal names.
        assert!(PreviewDiff64::write_shm_preview("../evil", &curr).is_err());
        assert!(PreviewDiff64::write_shm_preview("a/b", &curr).is_err());
    }
}
