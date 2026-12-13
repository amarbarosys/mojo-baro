//! Item 18: joules per token in `timings`. Method = `bench/energy-run.sh`: the amdgpu card's hwmon
//! `power1_average` (microwatt) of the card with the largest `mem_info_vram_total`, read every `BARO_POWER_MS` while a
//! request is in flight, plus the RAPL package counter. The board reading includes every other GPU job and the
//! desktop: with other jobs running, `energy_j` is the whole card, divided by the requests of THIS server in flight.
//! A sensor that cannot be read gives `energy_src: "none"` and no number (never a zero).

use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

use serde_json::{json, Map, Value};

struct St {
    inflight: u32,
    last: Instant,
    /// Board joules, each sample divided by the requests in flight at that sample.
    e_share: f64,
    /// Board joules, undivided.
    e_board: f64,
    tickets: Vec<(u64, Arc<AtomicU32>)>,
    next: u64,
}

impl St {
    /// Integrate `p` watts over [last, now] for the requests in flight over that span.
    fn add(&mut self, now: Instant, p: f64) {
        let dt = now.saturating_duration_since(self.last).as_secs_f64();
        if self.inflight > 0 {
            self.e_share += p * dt / self.inflight as f64;
            self.e_board += p * dt;
            for (_, m) in &self.tickets {
                m.fetch_max(self.inflight, Ordering::Relaxed);
            }
        }
        self.last = now;
    }
}

struct Sampler {
    power: String,
    ms: u64,
    rapl: Option<(String, u64)>,
    st: Mutex<St>,
}

pub struct Ticket {
    id: u64,
    t0: Instant,
    e_share0: f64,
    e_board0: f64,
    cpu0: Option<u64>,
    shared: Arc<AtomicU32>,
    done: bool,
}

/// A request that ends without `end` (error, dropped stream) still leaves the in-flight count.
impl Drop for Ticket {
    fn drop(&mut self) {
        if let (false, Some(s)) = (self.done, sampler()) {
            let mut st = s.st.lock().unwrap_or_else(|e| e.into_inner());
            s.sample(&mut st);
            st.inflight = st.inflight.saturating_sub(1);
            st.tickets.retain(|(i, _)| *i != self.id);
        }
    }
}

static S: OnceLock<Option<Sampler>> = OnceLock::new();

fn read_u64(p: &str) -> Option<u64> {
    std::fs::read_to_string(p).ok()?.trim().parse().ok()
}

fn find_power_path() -> Option<String> {
    if let Ok(p) = std::env::var("BARO_POWER_PATH") {
        return std::fs::metadata(&p).is_ok().then_some(p);
    }
    let mut best: Option<(u64, String)> = None;
    for e in std::fs::read_dir("/sys/class/drm").ok()?.flatten() {
        let dev = e.path().join("device");
        let name = e.file_name().to_string_lossy().into_owned();
        if !name.starts_with("card") || name.contains('-') {
            continue;
        }
        let Some(total) = read_u64(&dev.join("mem_info_vram_total").to_string_lossy()) else { continue };
        let Ok(hw) = std::fs::read_dir(dev.join("hwmon")) else { continue };
        for h in hw.flatten() {
            let p = h.path().join("power1_average");
            if read_u64(&p.to_string_lossy()).is_some() && best.as_ref().is_none_or(|(t, _)| total > *t) {
                best = Some((total, p.to_string_lossy().into_owned()));
            }
        }
    }
    best.map(|(_, p)| p)
}

fn sampler() -> Option<&'static Sampler> {
    S.get_or_init(|| {
        if std::env::var("BARO_ENERGY").as_deref() == Ok("0") {
            return None;
        }
        let ms = std::env::var("BARO_POWER_MS").ok().and_then(|s| s.parse().ok()).filter(|&m| m >= 10).unwrap_or(100);
        let power = find_power_path().unwrap_or_default();
        let rapl_dir = "/sys/class/powercap/intel-rapl:0";
        let rapl = read_u64(&format!("{rapl_dir}/energy_uj")).zip(read_u64(&format!("{rapl_dir}/max_energy_range_uj"))).map(|(_, m)| (format!("{rapl_dir}/energy_uj"), m));
        eprintln!("energy: board power {} every {ms} ms, rapl {}", if power.is_empty() { "none (no readable hwmon power1_average)" } else { &power }, rapl.is_some());
        Some(Sampler { power, ms, rapl, st: Mutex::new(St { inflight: 0, last: Instant::now(), e_share: 0.0, e_board: 0.0, tickets: Vec::new(), next: 0 }) })
    })
    .as_ref()
}

impl Sampler {
    fn watts(&self) -> Option<f64> {
        read_u64(&self.power).map(|uw| uw as f64 / 1e6)
    }

    fn sample(&self, st: &mut St) {
        if let Some(p) = self.watts() {
            st.add(Instant::now(), p);
        } else {
            st.last = Instant::now();
        }
    }
}

/// Start counting for one request; None when `BARO_ENERGY=0`.
pub fn begin() -> Option<Ticket> {
    let s = sampler()?;
    static TASK: std::sync::Once = std::sync::Once::new();
    TASK.call_once(|| {
        if !s.power.is_empty() {
            tokio::spawn(async move {
                loop {
                    tokio::time::sleep(Duration::from_millis(s.ms)).await;
                    let mut st = s.st.lock().unwrap_or_else(|e| e.into_inner());
                    if st.inflight > 0 {
                        s.sample(&mut st);
                    } else {
                        st.last = Instant::now();
                    }
                }
            });
        }
    });
    let mut st = s.st.lock().unwrap_or_else(|e| e.into_inner());
    s.sample(&mut st);
    st.inflight += 1;
    st.next += 1;
    let (id, shared) = (st.next, Arc::new(AtomicU32::new(st.inflight)));
    st.tickets.push((id, shared.clone()));
    let n = st.inflight;
    for (_, m) in &st.tickets {
        m.fetch_max(n, Ordering::Relaxed);
    }
    Some(Ticket { id, t0: Instant::now(), e_share0: st.e_share, e_board0: st.e_board, cpu0: s.rapl.as_ref().and_then(|(p, _)| read_u64(p)), shared, done: false })
}

/// Stop counting; the `timings` keys of this request. `tokens` = completion tokens.
pub fn end(mut t: Ticket, tokens: usize) -> Map<String, Value> {
    t.done = true;
    let mut m = Map::new();
    let Some(s) = sampler() else { return m };
    let mut st = s.st.lock().unwrap_or_else(|e| e.into_inner());
    s.sample(&mut st);
    st.inflight = st.inflight.saturating_sub(1);
    st.tickets.retain(|(i, _)| *i != t.id);
    let (e_share, e_board) = (st.e_share - t.e_share0, st.e_board - t.e_board0);
    drop(st);
    let dur = t.t0.elapsed().as_secs_f64();
    if s.power.is_empty() || dur <= 0.0 {
        m.insert("energy_src".into(), json!("none"));
        return m;
    }
    let r = |x: f64| (x * 1e4).round() / 1e4;
    m.insert("energy_src".into(), json!("amdgpu-hwmon"));
    m.insert("energy_j".into(), json!(r(e_share)));
    if tokens > 0 {
        m.insert("j_per_token".into(), json!(r(e_share / tokens as f64)));
    }
    m.insert("watts_avg".into(), json!(r(e_board / dur)));
    m.insert("energy_shared".into(), json!(t.shared.load(Ordering::Relaxed)));
    if let (Some((p, max)), Some(c0)) = (&s.rapl, t.cpu0) {
        if let Some(c1) = read_u64(p) {
            let d = if c1 >= c0 { c1 - c0 } else { c1 + max - c0 };
            m.insert("cpu_energy_j".into(), json!(r(d as f64 / 1e6)));
        }
    }
    m
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn power_is_integrated_and_divided_by_the_requests_in_flight() {
        let t0 = Instant::now();
        let mut st = St { inflight: 0, last: t0, e_share: 0.0, e_board: 0.0, tickets: Vec::new(), next: 0 };
        st.add(t0 + Duration::from_secs(1), 300.0);
        assert_eq!((st.e_share, st.e_board), (0.0, 0.0));
        st.inflight = 1;
        st.add(t0 + Duration::from_secs(3), 100.0);
        st.inflight = 2;
        st.add(t0 + Duration::from_secs(5), 200.0);
        assert!((st.e_board - 600.0).abs() < 1e-9 && (st.e_share - 400.0).abs() < 1e-9);
    }
}
