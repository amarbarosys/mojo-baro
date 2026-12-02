//! Per-session audit directory: `audit.jsonl` (one event per line), `results/<step>.txt` (the full fenced text of
//! each call) and `blobs/<id>` (images a tool returned, `<id>.mime` beside them). Directories 0700, files 0600.

use serde_json::Value;
use std::io::{Read, Write};
use std::os::unix::fs::{DirBuilderExt, OpenOptionsExt, PermissionsExt};
use std::path::{Path, PathBuf};

pub struct Audit {
    dir: PathBuf,
}

fn private_dir(p: &Path) -> std::io::Result<()> {
    std::fs::DirBuilder::new().recursive(true).mode(0o700).create(p)?;
    std::fs::set_permissions(p, std::fs::Permissions::from_mode(0o700))
}

fn private_write(p: &Path, bytes: &[u8], append: bool) -> std::io::Result<()> {
    let mut o = std::fs::OpenOptions::new();
    o.create(true).mode(0o600);
    if append {
        o.append(true);
    } else {
        o.write(true).truncate(true);
    }
    let mut f = o.open(p)?;
    f.write_all(bytes)
}

/// A blob id or session id is a short word of `[a-z0-9-]`: nothing else reaches a path.
pub fn safe_id(s: &str) -> bool {
    !s.is_empty() && s.len() <= 64 && s.bytes().all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-')
}

/// A media type of letters, digits and `/.+-` only.
pub fn safe_mime(m: &str) -> bool {
    !m.is_empty() && m.len() <= 100 && m.bytes().all(|b| b.is_ascii_alphanumeric() || b"/.+-".contains(&b))
}

impl Audit {
    pub fn create(base: &Path, id: &str) -> std::io::Result<Audit> {
        if !safe_id(id) {
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidInput, "unsafe session id"));
        }
        private_dir(base)?;
        let dir = base.join("sessions").join(id);
        private_dir(&base.join("sessions"))?;
        private_dir(&dir)?;
        private_dir(&dir.join("results"))?;
        private_dir(&dir.join("blobs"))?;
        Ok(Audit { dir })
    }

    #[cfg(test)]
    pub fn dir(&self) -> &Path {
        &self.dir
    }

    pub fn append(&self, line: &str) -> std::io::Result<()> {
        private_write(&self.dir.join("audit.jsonl"), format!("{line}\n").as_bytes(), true)
    }

    /// The audit lines with `seq` greater than `since`, as text and parsed.
    pub fn lines_since(&self, since: u64) -> Vec<(u64, String)> {
        let Ok(text) = std::fs::read_to_string(self.dir.join("audit.jsonl")) else { return Vec::new() };
        text.lines()
            .filter_map(|l| {
                let seq = serde_json::from_str::<Value>(l).ok()?.get("seq")?.as_u64()?;
                (seq > since).then(|| (seq, l.to_string()))
            })
            .collect()
    }

    pub fn put_result(&self, step: u64, text: &str) -> std::io::Result<()> {
        private_write(&self.dir.join("results").join(format!("{step}.txt")), text.as_bytes(), false)
    }

    pub fn put_blob(&self, bid: &str, mime: &str, bytes: &[u8]) -> std::io::Result<()> {
        if !safe_id(bid) {
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidInput, "unsafe blob id"));
        }
        private_write(&self.dir.join("blobs").join(bid), bytes, false)?;
        private_write(&self.dir.join("blobs").join(format!("{bid}.mime")), mime.as_bytes(), false)
    }

    pub fn get_blob(&self, bid: &str) -> Option<(String, Vec<u8>)> {
        if !safe_id(bid) {
            return None;
        }
        let mut bytes = Vec::new();
        std::fs::File::open(self.dir.join("blobs").join(bid)).ok()?.read_to_end(&mut bytes).ok()?;
        let mime = std::fs::read_to_string(self.dir.join("blobs").join(format!("{bid}.mime"))).unwrap_or_default();
        Some((mime, bytes))
    }
}

/// Standard base64 (RFC 4648, padding optional, whitespace ignored). None on any other byte.
pub fn b64_decode(s: &str) -> Option<Vec<u8>> {
    let mut out = Vec::with_capacity(s.len() * 3 / 4);
    let (mut acc, mut bits) = (0u32, 0u32);
    for b in s.bytes() {
        let v = match b {
            b'A'..=b'Z' => b - b'A',
            b'a'..=b'z' => b - b'a' + 26,
            b'0'..=b'9' => b - b'0' + 52,
            b'+' | b'-' => 62,
            b'/' | b'_' => 63,
            b'=' | b'\n' | b'\r' | b' ' | b'\t' => continue,
            _ => return None,
        };
        acc = (acc << 6) | v as u32;
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push((acc >> bits) as u8);
            acc &= (1 << bits) - 1;
        }
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scratch(tag: &str) -> PathBuf {
        let p = std::env::temp_dir().join(format!("baro-audit-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&p);
        p
    }

    #[test]
    fn modes_are_private_and_lines_replay_by_seq() {
        let base = scratch("modes");
        let a = Audit::create(&base, "s-abc").unwrap();
        a.append(r#"{"seq":1,"type":"run_start"}"#).unwrap();
        a.append(r#"{"seq":2,"type":"run_end"}"#).unwrap();
        a.put_result(1, "fenced").unwrap();
        a.put_blob("b1", "image/png", &[1, 2, 3]).unwrap();
        let mode = |p: &Path| std::fs::metadata(p).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode(&base), 0o700);
        assert_eq!(mode(a.dir()), 0o700);
        assert_eq!(mode(&a.dir().join("audit.jsonl")), 0o600);
        assert_eq!(mode(&a.dir().join("results/1.txt")), 0o600);
        assert_eq!(mode(&a.dir().join("blobs/b1")), 0o600);
        let all = a.lines_since(0);
        assert_eq!(all.len(), 2);
        assert_eq!(a.lines_since(1).len(), 1);
        assert_eq!(a.get_blob("b1"), Some(("image/png".into(), vec![1, 2, 3])));
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn ids_that_could_leave_the_directory_are_refused() {
        let base = scratch("ids");
        assert!(Audit::create(&base, "../x").is_err());
        let a = Audit::create(&base, "s-ok").unwrap();
        assert!(a.put_blob("../b", "image/png", &[0]).is_err());
        assert!(a.get_blob("..").is_none());
        assert!(!safe_id("a/b") && !safe_id("") && !safe_id("A") && safe_id("b12"));
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn base64_matches_a_known_png() {
        let png = b64_decode("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR4nGP4z8DwHwAFAAH/q842iQAAAABJRU5ErkJggg==").unwrap();
        assert_eq!(&png[..8], b"\x89PNG\r\n\x1a\n");
        assert_eq!(b64_decode("TWE").unwrap(), b"Ma");
        assert!(b64_decode("a$b").is_none());
    }
}
