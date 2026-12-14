//! Item 13: the disk prefix cache. The checkpoint registry already reloads its sidecars from disk on every lookup and
//! `chat_once` already restores the longest stored prefix; what was missing is a writer. With `BARO_DISK_CACHE=1`, a
//! chat request whose prompt reaches `BARO_DISK_CACHE_MIN` tokens saves its last role boundary as a checkpoint in the
//! background (`checkpoints::create_from_tokens`), at most once per `BARO_DISK_CACHE_EVERY_S`. Entries are keyed by the
//! pack identity (directory name) and checked against it again on load, so another pack ignores the files.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use super::*;
use checkpoints::{Identity, Registry};

pub fn enabled() -> bool {
    std::env::var("BARO_DISK_CACHE").as_deref() == Ok("1")
}

fn knob(value: Result<String, std::env::VarError>, default: u64) -> u64 {
    value.ok().and_then(|s| s.parse().ok()).unwrap_or(default)
}

/// `$HOME/.cache/baro/prefix/<first 16 hex of the pack identity>`.
pub fn default_dir(id: &Identity) -> PathBuf {
    let mut hex: String = id.pack.chars().filter(char::is_ascii_hexdigit).take(16).collect();
    if hex.len() < 16 {
        hex = checkpoints::hex(&checkpoints::sha256(id.pack.as_bytes()))[..16].to_string();
    }
    PathBuf::from(std::env::var("HOME").unwrap_or_default()).join(".cache/baro/prefix").join(hex)
}

/// With the cache on: the default directory (when `BARO_CKPT_DIR` is unset), a 20 GiB disk cap (when
/// `BARO_CKPT_DISK_BYTES` is unset) and room for 64 entries (when `BARO_CKPT_API` is unset).
pub fn apply(reg: &mut Registry, id: &Identity) {
    if !enabled() {
        return;
    }
    if std::env::var_os("BARO_CKPT_DIR").is_none() {
        reg.dir = default_dir(id);
    }
    if std::env::var_os("BARO_CKPT_DISK_BYTES").is_none() {
        reg.disk_cap = Some(20 << 30);
    }
    if std::env::var_os("BARO_CKPT_API").is_none() {
        reg.cap = 64;
    }
}

static LAST_SAVE: AtomicU64 = AtomicU64::new(0);

fn auto_file(dir: &Path) -> PathBuf {
    dir.join("auto.ids")
}

fn read_auto(dir: &Path) -> Vec<String> {
    std::fs::read_to_string(auto_file(dir)).map(|s| s.lines().map(str::to_string).collect()).unwrap_or_default()
}

fn write_auto(dir: &Path, ids: &[String]) {
    let _ = std::fs::write(auto_file(dir), ids.join("\n"));
}

fn is_prefix(short: &[u32], long: &[u32]) -> bool {
    short.len() < long.len() && long[..short.len()] == short[..]
}

/// Called right after a chat request was queued: the save request lines up behind it. `boundaries` are the
/// request's role boundaries; the last one is the prefix worth keeping.
pub fn after_submit(app: &Shared, full_prompt: &[u32], boundaries: &[u32]) {
    let Some(&b) = boundaries.last() else { return };
    let len = b as usize + 1;
    if !enabled() || len > full_prompt.len() || (len as u64) < knob(std::env::var("BARO_DISK_CACHE_MIN"), 1024) {
        return;
    }
    let tokens = full_prompt[..len].to_vec();
    if app.ckpts.get(&Registry::id_for(&tokens), now()).is_some() {
        return;
    }
    let every = knob(std::env::var("BARO_DISK_CACHE_EVERY_S"), 60);
    let t = now();
    let last = LAST_SAVE.load(Ordering::SeqCst);
    if last != 0 && t.saturating_sub(last) < every || LAST_SAVE.compare_exchange(last, t, Ordering::SeqCst, Ordering::SeqCst).is_err() {
        return;
    }
    let (app, ttl) = (app.clone(), knob(std::env::var("BARO_DISK_CACHE_TTL_S"), 604800));
    tokio::spawn(async move {
        let mut done = checkpoints::create_from_tokens(&app, tokens.clone(), Some(ttl), false).await;
        if matches!(&done, Err(ApiError::Plain(StatusCode::INSUFFICIENT_STORAGE, _))) {
            // The registry is full: drop the oldest auto-saved entry, never one a client asked for.
            let mut ids = read_auto(&app.ckpts.dir);
            if let Some(oldest) = ids.iter().filter_map(|i| app.ckpts.get(i, now())).min_by_key(|c| c.created) {
                app.ckpts.remove(&oldest.id);
                ids.retain(|i| *i != oldest.id);
                write_auto(&app.ckpts.dir, &ids);
                done = checkpoints::create_from_tokens(&app, tokens.clone(), Some(ttl), false).await;
            }
        }
        match done {
            Ok(c) => {
                let mut ids = read_auto(&app.ckpts.dir);
                // An auto-saved entry that is a strict prefix of this one is superseded.
                if app.engine.queue_depth() == 0 {
                    ids.retain(|i| match app.ckpts.get(i, now()) {
                        Some(o) if is_prefix(&o.tokens, &c.tokens) => {
                            app.ckpts.remove(i);
                            false
                        }
                        Some(_) => true,
                        None => false,
                    });
                }
                if !ids.contains(&c.id) {
                    ids.push(c.id.clone());
                }
                write_auto(&app.ckpts.dir, &ids);
                eprintln!("diskcache: saved {} ({} tokens, {} bytes) in {}", c.id, c.tokens.len(), c.bytes, app.ckpts.dir.display());
            }
            Err(_) => eprintln!("diskcache: save of {} tokens failed", tokens.len()),
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dir_is_keyed_by_sixteen_hex_of_the_pack_identity() {
        let id = Identity { pack: "0123456789abcdef0123".into(), runtime: "r".into(), tokenizer_sha: None, weights_uuid: None, portable: true };
        assert!(default_dir(&id).ends_with(".cache/baro/prefix/0123456789abcdef"));
        let odd = Identity { pack: "not hex!".into(), ..id };
        assert_eq!(default_dir(&odd).file_name().map(|s| s.len()), Some(16));
    }

    #[test]
    fn only_a_strict_prefix_is_superseded() {
        assert!(is_prefix(&[1, 2], &[1, 2, 3]));
        assert!(!is_prefix(&[1, 2, 3], &[1, 2, 3]));
        assert!(!is_prefix(&[1, 9], &[1, 2, 3]));
    }
}
