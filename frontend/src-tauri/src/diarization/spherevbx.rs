//! MS-SphereVBx-PF clustering (round 16 port).
//!
//! Faithful Rust port of the Python spike promoted in round 15
//! (`spikes/spherevbx-spike-v3/ms_check.py::ms_pf`, config FA=30, FB=0.03,
//! S=12), NOT a re-derivation from the paper. Semantics mirrored:
//! - L2-normalized embeddings, init gamma = softmax(7*onehot(HAC labels))
//!   (+0.1/S uniform mass when S exceeds the HAC cluster count);
//! - per-iteration: a_s = (FA/FB) * sum_t w_t*gamma_ts*x_t (eq. 5, kb=0,
//!   kw=1, K=I); mu_hat_s = A_d(||a_s||) * a_s/||a_s|| with Bessel ratio
//!   A_d(k) = I_{d/2}(k)/I_{d/2-1}(k); emission e_ts = FA * mu_hat_s . x_t;
//! - MS E-step: per chunk (embedding group sharing chunk_id), joint tensor
//!   over assignments of distinct global clusters to the chunk's slots
//!   (cannot-link: repeated cluster indices excluded), posterior softmax
//!   over valid assignments, marginalization per slot;
//! - pi_s proportional to sum_t w_t*gamma_ts (eq. 8 analog on marginals);
//! - reliability weights w_t supplied by the caller (1 if active duration
//!   >= 1.6 s else 0.25, round-12/15 rule);
//! - stop when total loglik improvement < 1e-4, at most 100 iterations.
//!
//! Deviations from the Python spike (declared): Bessel ratio via adaptive
//! continued fraction instead of scipy.ive (no 0.03 cutoff guard; CF is
//! accurate there too); valid assignments enumerated lexicographically
//! instead of numpy meshgrid order (identical sums up to float order);
//! returns None instead of raising on degenerate input (caller falls back
//! to HAC); init cluster count > S returns None (Python would index-error).

/// Frozen spike configuration (round 15 promotion).
pub const MS_FA: f64 = 30.0;
pub const MS_FB: f64 = 0.03;
pub const MS_COMPONENTS: usize = 12;
pub const MS_MAX_ITERS: usize = 100;
pub const MS_EPSILON: f64 = 1e-4;
pub const RELIABILITY_MIN_DURATION_S: f64 = 1.6;
pub const RELIABILITY_LOW: f64 = 0.25;

/// Reliability weight for one embedding (round-12/15 rule).
pub fn reliability_weight(active_duration_s: f64) -> f64 {
    if active_duration_s >= RELIABILITY_MIN_DURATION_S {
        1.0
    } else {
        RELIABILITY_LOW
    }
}

/// Bessel ratio I_{d/2}(kappa) / I_{d/2-1}(kappa), stable for all kappa >= 0.
///
/// Continued fraction (backward evaluation with adaptive depth):
///   R = kappa / (2(nu+1) + kappa^2/(2(nu+2) + kappa^2/(...))), nu = d/2-1,
/// evaluated from depth D upward with D doubled until the value converges
/// to 1e-13 relative. No overflow: denominators stay O(nu + kappa^2/t).
pub fn bessel_ratio(kappa: f64, dim: usize) -> f64 {
    if !(kappa > 0.0) || !kappa.is_finite() || dim == 0 {
        return 0.0;
    }
    let nu = dim as f64 / 2.0 - 1.0;
    let kk = kappa * kappa;
    let eval_at = |depth: usize| -> f64 {
        let mut t = 2.0 * (nu + 1.0 + depth as f64);
        for j in (1..depth).rev() {
            t = 2.0 * (nu + 1.0 + j as f64) + kk / t;
        }
        kappa / (2.0 * (nu + 1.0) + kk / t)
    };
    let mut depth: usize = 256;
    let mut prev = eval_at(depth);
    loop {
        let next = eval_at(depth * 2);
        if (next - prev).abs() <= 1e-13 * next.max(1e-300) || depth > 65536 {
            return next.clamp(0.0, 1.0);
        }
        prev = next;
        depth *= 2;
    }
}

fn normalize_rows(embs: &[Vec<f32>]) -> Option<Vec<Vec<f64>>> {
    let mut out = Vec::with_capacity(embs.len());
    for e in embs {
        let nrm = e.iter().map(|x| (*x as f64) * (*x as f64)).sum::<f64>().sqrt();
        if !(nrm > 0.0) || !nrm.is_finite() {
            return None;
        }
        out.push(e.iter().map(|x| *x as f64 / nrm).collect());
    }
    Some(out)
}

/// All distinct-index assignments of length `l` over `s` clusters,
/// lexicographic order (mirrors the spike's valid-state enumeration).
fn valid_assignments(s: usize, l: usize) -> Vec<Vec<usize>> {
    fn rec(s: usize, l: usize, cur: &mut Vec<usize>, out: &mut Vec<Vec<usize>>) {
        if cur.len() == l {
            out.push(cur.clone());
            return;
        }
        for c in 0..s {
            if !cur.contains(&c) {
                cur.push(c);
                rec(s, l, cur, out);
                cur.pop();
            }
        }
    }
    let mut out = Vec::new();
    if l > 0 && l <= s {
        rec(s, l, &mut Vec::new(), &mut out);
    }
    out
}

/// MS-SphereVBx-PF over all embeddings (no pre-filtering; reliability
/// weights carry duration information). Returns argmax labels or None.
pub fn ms_spherevbx(
    embeddings: &[Vec<f32>],
    weights: &[f64],
    chunk_ids: &[usize],
    init_labels: &[u32],
) -> Option<Vec<u32>> {
    let t_n = embeddings.len();
    if t_n == 0 || weights.len() != t_n || chunk_ids.len() != t_n || init_labels.len() != t_n {
        return None;
    }
    let dim = embeddings[0].len();
    if dim == 0 || embeddings.iter().any(|e| e.len() != dim) {
        return None;
    }
    if weights.iter().any(|w| !w.is_finite() || *w < 0.0) {
        return None;
    }
    let n_init = (*init_labels.iter().max()? as usize) + 1;
    let s_comp = MS_COMPONENTS;
    if n_init > s_comp {
        return None;
    }
    let x = normalize_rows(embeddings)?;
    let tt = t_n;

    // init gamma: softmax(7*onehot) (+0.1/S uniform when S > n_init)
    let mut gamma = vec![vec![0.0f64; s_comp]; tt];
    for t in 0..tt {
        let mut mx = f64::NEG_INFINITY;
        let mut row = vec![0.0f64; s_comp];
        row[init_labels[t] as usize] = 7.0;
        for v in &row {
            if *v > mx {
                mx = *v;
            }
        }
        let mut sum = 0.0;
        for v in row.iter_mut() {
            *v = (*v - mx).exp();
            sum += *v;
        }
        for (c, v) in gamma[t].iter_mut().enumerate() {
            *v = row[c] / sum;
        }
        if s_comp > n_init {
            for v in gamma[t].iter_mut() {
                *v = 0.9 * *v + 0.1 / s_comp as f64;
            }
        }
    }
    let mut pi = vec![1.0 / s_comp as f64; s_comp];

    // chunk groups in first-appearance order (deterministic)
    let mut groups: Vec<Vec<usize>> = Vec::new();
    let mut group_keys: Vec<usize> = Vec::new();
    for (idx, ch) in chunk_ids.iter().enumerate() {
        match group_keys.iter().position(|k| k == ch) {
            Some(g) => groups[g].push(idx),
            None => {
                group_keys.push(*ch);
                groups.push(vec![idx]);
            }
        }
    }
    let assignments: std::collections::HashMap<usize, Vec<Vec<usize>>> = (1usize..=3)
        .map(|l| (l, valid_assignments(s_comp, l)))
        .collect();

    let fa_fb = MS_FA / MS_FB;
    let mut prev_ll: Option<f64> = None;
    for _iter in 0..MS_MAX_ITERS {
        // a_s = (FA/FB) * sum_t w_t gamma_ts x_t ; mu_hat via Bessel ratio
        let mut a = vec![vec![0.0f64; dim]; s_comp];
        for t in 0..tt {
            let w = weights[t];
            if w == 0.0 {
                continue;
            }
            for s in 0..s_comp {
                let coef = fa_fb * w * gamma[t][s];
                if coef == 0.0 {
                    continue;
                }
                for d in 0..dim {
                    a[s][d] += coef * x[t][d];
                }
            }
        }
        let mut mu_hat = vec![vec![0.0f64; dim]; s_comp];
        for s in 0..s_comp {
            let kappa = a[s].iter().map(|v| v * v).sum::<f64>().sqrt();
            if !kappa.is_finite() {
                return None;
            }
            if kappa > 1e-12 {
                let coef = bessel_ratio(kappa, dim) / kappa;
                for d in 0..dim {
                    mu_hat[s][d] = coef * a[s][d];
                }
            }
        }
        // emissions e_ts = FA * mu_hat_s . x_t
        let mut e = vec![vec![0.0f64; s_comp]; tt];
        for t in 0..tt {
            for s in 0..s_comp {
                e[t][s] = MS_FA * x[t].iter().zip(mu_hat[s].iter()).map(|(u, v)| u * v).sum::<f64>();
            }
        }
        let log_pi: Vec<f64> = pi.iter().map(|p| (p + 1e-8).ln()).collect();
        // total loglik (monitoring, as spike)
        let mut ll_total = 0.0f64;
        for t in 0..tt {
            let mx = (0..s_comp).map(|s| e[t][s] + log_pi[s]).fold(f64::NEG_INFINITY, f64::max);
            if !mx.is_finite() {
                return None;
            }
            ll_total += mx + (0..s_comp).map(|s| (e[t][s] + log_pi[s] - mx).exp()).sum::<f64>().ln();
        }
        // MS E-step with cannot-link joint tensor per chunk
        let mut gamma_new = vec![vec![0.0f64; s_comp]; tt];
        for idxs in &groups {
            let l = idxs.len();
            if l == 1 || l > 3 {
                let t = idxs[0];
                // single-embedding group (or defensive >3): plain softmax;
                // multi-embedding >3 groups do not occur in production (<=3 slots)
                for (slot, &tidx) in idxs.iter().enumerate() {
                    let _ = slot;
                    let mx = (0..s_comp).map(|s| e[tidx][s] + log_pi[s]).fold(f64::NEG_INFINITY, f64::max);
                    let sum: f64 = (0..s_comp).map(|s| (e[tidx][s] + log_pi[s] - mx).exp()).sum();
                    for s in 0..s_comp {
                        gamma_new[tidx][s] = (e[tidx][s] + log_pi[s] - mx).exp() / sum;
                    }
                    let _ = t;
                }
                continue;
            }
            let assigns = &assignments[&l];
            let mut g_scores = Vec::with_capacity(assigns.len());
            for asn in assigns {
                let mut g = 0.0;
                for (slot, &tidx) in idxs.iter().enumerate() {
                    g += e[tidx][asn[slot]] + log_pi[asn[slot]];
                }
                g_scores.push(g);
            }
            let mx = g_scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            if !mx.is_finite() {
                return None;
            }
            let denom: f64 = g_scores.iter().map(|g| (g - mx).exp()).sum();
            for (slot, &tidx) in idxs.iter().enumerate() {
                for (ai, asn) in assigns.iter().enumerate() {
                    gamma_new[tidx][asn[slot]] += (g_scores[ai] - mx).exp() / denom;
                }
            }
        }
        gamma = gamma_new;
        // pi update (weighted, eq. 8 analog on marginals)
        let mut pi_new = vec![0.0f64; s_comp];
        for t in 0..tt {
            for s in 0..s_comp {
                pi_new[s] += weights[t] * gamma[t][s];
            }
        }
        let psum: f64 = pi_new.iter().sum();
        if !(psum > 0.0) || !psum.is_finite() {
            return None;
        }
        for p in pi_new.iter_mut() {
            *p /= psum;
        }
        pi = pi_new;
        if let Some(prev) = prev_ll {
            if ll_total - prev < MS_EPSILON {
                break;
            }
        }
        prev_ll = Some(ll_total);
    }
    // argmax with first-max tie-breaking (deterministic)
    let mut labels = Vec::with_capacity(tt);
    for t in 0..tt {
        let mut best = 0usize;
        for s in 1..s_comp {
            if gamma[t][s] > gamma[t][best] {
                best = s;
            }
        }
        labels.push(best as u32);
    }
    Some(labels)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bessel_ratio_matches_scipy_references() {
        // Reference values: scipy.special.ive(96,k)/ive(95,k) (scipy 1.17.1,
        // measured in the spike venv, round 16). Tolerance 1e-9 relative.
        let refs: &[(f64, f64)] = &[
            (0.1, 0.000520833193504901),
            (0.5, 0.002604149188331783),
            (1.0, 0.005208193512227506),
            (5.0, 0.026024211284406934),
            (20.0, 0.10307120973465034),
            (50.0, 0.24493654661305644),
            (95.0, 0.4115893741338798),
            (200.0, 0.6300395398042155),
            (1000.0, 0.9090067185752811),
            (10000.0, 0.9904951272446142),
            (300000.0, 0.9996817168043326),
        ];
        assert_eq!(bessel_ratio(0.0, 192), 0.0);
        for &(k, want) in refs {
            let got = bessel_ratio(k, 192);
            let rel = ((got - want) / want).abs();
            assert!(rel < 1e-9, "kappa={k}: got {got} want {want} rel {rel}");
        }
    }

    fn splitmix(mut x: u64) -> u64 {
        x = x.wrapping_add(0x9E3779B97F4A7C15);
        let mut z = x;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
        z ^ (z >> 31)
    }

    fn noise_vec(seed: u64, dim: usize, scale: f32) -> Vec<f32> {
        (0..dim)
            .map(|i| {
                let u = (splitmix(seed + i as u64) >> 40) as f32 / (1u64 << 24) as f32;
                (u - 0.5) * 2.0 * scale
            })
            .collect()
    }

    fn cluster_vec(center_dim: usize, seed: u64, dim: usize) -> Vec<f32> {
        let mut v = noise_vec(seed, dim, 0.15);
        v[center_dim] += 3.0;
        v
    }

    #[test]
    fn synthetic_spherical_clusters_recovered() {
        // 3 well-separated directions in 192d, 2 slots per chunk from distinct
        // true clusters; init = true labels with 15% deterministic corruption.
        let dim = 192;
        let centers = [0usize, 64, 128];
        let mut embs: Vec<Vec<f32>> = Vec::new();
        let mut chunks: Vec<usize> = Vec::new();
        let mut weights: Vec<f64> = Vec::new();
        let mut truth: Vec<u32> = Vec::new();
        for chunk in 0..30usize {
            let c1 = centers[chunk % 3];
            let c2 = centers[(chunk + 1) % 3];
            for (slot, c) in [(0usize, c1), (1usize, c2)] {
                let _ = slot;
                embs.push(cluster_vec(c, 1000 + chunk as u64 * 17 + slot as u64, dim));
                chunks.push(chunk);
                weights.push(1.0);
                truth.push((c / 64) as u32);
            }
        }
        let mut init = truth.clone();
        for i in (0..init.len()).step_by(7) {
            init[i] = (init[i] + 1) % 3;
        }
        let labels = ms_spherevbx(&embs, &weights, &chunks, &init).expect("ms ok");
        let distinct: std::collections::HashSet<u32> = labels.iter().copied().collect();
        assert_eq!(distinct.len(), 3);
        // purity vs truth (majority per predicted cluster)
        for pred in distinct {
            let members: Vec<usize> = labels.iter().enumerate().filter(|(_, l)| **l == pred).map(|(i, _)| i).collect();
            let mut cnt = [0usize; 3];
            for m in members {
                cnt[truth[m] as usize] += 1;
            }
            assert!(*cnt.iter().max().unwrap() as f64 / cnt.iter().sum::<usize>() as f64 > 0.9);
        }
    }

    #[test]
    fn cannot_link_same_chunk_distinct_clusters() {
        // Two embeddings in the same chunk (different slots) that are both
        // closest to the same center direction must still land in different
        // clusters under the joint tensor (second is perturbed toward its
        // own init direction so the symmetry is broken by the data).
        let dim = 192;
        let a = cluster_vec(0, 42, dim);
        let mut b = cluster_vec(0, 43, dim);
        b[64] += 2.0;
        let mut embs = vec![a, b];
        embs.push(cluster_vec(64, 44, dim));
        embs.push(cluster_vec(128, 45, dim));
        let chunks = vec![0usize, 0, 1, 2];
        let weights = vec![1.0; 4];
        let init = vec![0u32, 1, 2, 3];
        let labels = ms_spherevbx(&embs, &weights, &chunks, &init).expect("ms ok");
        assert_ne!(labels[0], labels[1], "cannot-link violated: same-chunk slots share a cluster");
    }

    #[test]
    fn deterministic_same_input_same_output() {
        let dim = 192;
        let mut embs = Vec::new();
        let mut chunks = Vec::new();
        for chunk in 0..12usize {
            for slot in 0..2usize {
                embs.push(cluster_vec((chunk + slot) % 3 * 64, 5000 + chunk as u64 * 31 + slot as u64, dim));
                chunks.push(chunk);
            }
        }
        let weights = vec![1.0; embs.len()];
        let init: Vec<u32> = embs.iter().enumerate().map(|(i, _)| (i % 3) as u32).collect();
        let a = ms_spherevbx(&embs, &weights, &chunks, &init).expect("ms ok");
        let b = ms_spherevbx(&embs, &weights, &chunks, &init).expect("ms ok");
        assert_eq!(a, b);
        // degenerate inputs fail cleanly (caller falls back to HAC)
        assert!(ms_spherevbx(&[], &[], &[], &[]).is_none());
        assert!(ms_spherevbx(&embs, &weights[..1], &chunks, &init).is_none());
    }
}
