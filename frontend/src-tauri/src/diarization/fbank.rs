//! Log-mel filterbank replicating sherpa-onnx's NeMo feature extraction
//! (kaldi-native-fbank, validated against the sherpa Python extractor with
//! cosine 0.9997 on real embeddings — see FORK_NOTES §14.Step1).
//!
//! Parameters (NeMo impl config): 16 kHz, 80 mel bins, 25 ms window
//! (400 samples), 10 ms shift (160 samples), snip_edges=true, Hann periodic
//! window, pre-emphasis 0.97, no DC removal, no dither, low=0 Hz,
//! high=7600 Hz (−400 from Nyquist), Slaney mel scale + Slaney norm
//! (librosa-compatible, as in knf `InitLibrosaMelBanks`).

pub const SAMPLE_RATE: u32 = 16000;
pub const NUM_MEL_BINS: usize = 80;
const WINDOW_SAMPLES: usize = 400;
const SHIFT_SAMPLES: usize = 160;
const NFFT: usize = 512;
const LOW_HZ: f64 = 0.0;
const HIGH_HZ: f64 = 7600.0;
const PREEMPH: f32 = 0.97;

fn mel_slaney(freq: f64) -> f64 {
    // knf MelScaleSlaney
    if freq <= 1000.0 {
        freq * 3.0 / 200.0
    } else {
        15.0 + 14.545078505785561 * (freq / 1000.0).ln()
    }
}

fn inv_mel_slaney(mel: f64) -> f64 {
    // knf InverseMelScaleSlaney (log step ln(6.4)/27)
    if mel <= 15.0 {
        200.0 / 3.0 * mel
    } else {
        1000.0 * ((mel - 15.0) * 0.06875177742094911).exp()
    }
}

/// Dense filterbank [NUM_MEL_BINS][NFFT/2+1], Slaney norm `2/(right-left)`.
fn mel_filterbank() -> Vec<Vec<f32>> {
    let fft_bins = NFFT / 2 + 1;
    let bin_width = SAMPLE_RATE as f64 / NFFT as f64;
    let mel_lo = mel_slaney(LOW_HZ);
    let mel_hi = mel_slaney(HIGH_HZ);
    let delta = (mel_hi - mel_lo) / (NUM_MEL_BINS as f64 + 1.0);
    let mut fb = vec![vec![0.0f32; fft_bins]; NUM_MEL_BINS];
    for b in 0..NUM_MEL_BINS {
        let left = inv_mel_slaney(mel_lo + b as f64 * delta);
        let center = inv_mel_slaney(mel_lo + (b + 1) as f64 * delta);
        let right = inv_mel_slaney(mel_lo + (b + 2) as f64 * delta);
        for i in 0..fft_bins {
            let hz = bin_width * i as f64;
            if hz > left && hz < right {
                let w = if hz <= center {
                    (hz - left) / (center - left)
                } else {
                    (right - hz) / (right - center)
                };
                fb[b][i] = (w * 2.0 / (right - left)) as f32;
            }
        }
    }
    fb
}

fn hann_periodic() -> Vec<f32> {
    (0..WINDOW_SAMPLES)
        .map(|n| (0.5 - 0.5 * (2.0 * std::f64::consts::PI * n as f64 / WINDOW_SAMPLES as f64).cos()) as f32)
        .collect()
}

/// Iterative radix-2 FFT (size must be a power of two); input/output complex.
fn fft_inplace(re: &mut [f32], im: &mut [f32]) {
    let n = re.len();
    debug_assert!(n.is_power_of_two());
    // bit reversal
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }
    let mut len = 2;
    while len <= n {
        let ang = -2.0 * std::f64::consts::PI / len as f64;
        let wlen_re = ang.cos() as f32;
        let wlen_im = ang.sin() as f32;
        for i in (0..n).step_by(len) {
            let mut wr = 1.0f32;
            let mut wi = 0.0f32;
            for k in 0..len / 2 {
                let ur = re[i + k];
                let ui = im[i + k];
                let xr = re[i + k + len / 2];
                let xi = im[i + k + len / 2];
                let vr = xr * wr - xi * wi;
                let vi = xr * wi + xi * wr;
                re[i + k] = ur + vr;
                im[i + k] = ui + vi;
                re[i + k + len / 2] = ur - vr;
                im[i + k + len / 2] = ui - vi;
                let nwr = wr * wlen_re - wi * wlen_im;
                let nwi = wr * wlen_im + wi * wlen_re;
                wr = nwr;
                wi = nwi;
            }
        }
        len *= 2;
    }
}

/// Number of complete frames for `num_samples` (snip_edges=true).
pub fn num_frames(num_samples: usize) -> usize {
    if num_samples < WINDOW_SAMPLES {
        0
    } else {
        1 + (num_samples - WINDOW_SAMPLES) / SHIFT_SAMPLES
    }
}

/// Cached filterbank/window (round 11): they are constants, but were rebuilt
/// on every embedding call (~9000 calls on an 87-minute recording). Values
/// are bit-identical to the uncached computation.
fn filterbank_cached() -> &'static Vec<Vec<f32>> {
    static FB: std::sync::OnceLock<Vec<Vec<f32>>> = std::sync::OnceLock::new();
    FB.get_or_init(mel_filterbank)
}

fn hann_cached() -> &'static Vec<f32> {
    static W: std::sync::OnceLock<Vec<f32>> = std::sync::OnceLock::new();
    W.get_or_init(hann_periodic)
}

/// Log-mel features [num_frames][NUM_MEL_BINS] (before CMVN/padding).
pub fn compute_fbank(samples: &[f32]) -> Vec<Vec<f32>> {
    let frames = num_frames(samples.len());
    if frames == 0 {
        return Vec::new();
    }
    let fb = filterbank_cached();
    let window = hann_cached();
    let mut out = Vec::with_capacity(frames);
    let mut re = vec![0.0f32; NFFT];
    let mut im = vec![0.0f32; NFFT];
    for t in 0..frames {
        let start = t * SHIFT_SAMPLES;
        let mut frame: Vec<f32> = samples[start..start + WINDOW_SAMPLES].to_vec();
        // Pre-emphasis (reverse order uses original neighbours, as in knf).
        for i in (1..WINDOW_SAMPLES).rev() {
            frame[i] -= PREEMPH * frame[i - 1];
        }
        frame[0] -= PREEMPH * frame[0];
        for i in 0..NFFT {
            re[i] = 0.0;
            im[i] = 0.0;
        }
        for i in 0..WINDOW_SAMPLES {
            re[i] = frame[i] * window[i];
        }
        fft_inplace(&mut re, &mut im);
        let mut row = vec![0.0f32; NUM_MEL_BINS];
        for b in 0..NUM_MEL_BINS {
            let mut energy = 0.0f32;
            for k in 0..(NFFT / 2 + 1) {
                let w = fb[b][k];
                if w != 0.0 {
                    energy += w * (re[k] * re[k] + im[k] * im[k]);
                }
            }
            row[b] = energy.max(f32::EPSILON).ln();
        }
        out.push(row);
    }
    out
}

/// Per-feature CMVN exactly as sherpa NeMo impl:
/// `(x − E[x]) / (sqrt(Var) + 1e-5)` with variance from centered values.
pub fn cmvn_per_feature(features: &mut [Vec<f32>]) {
    if features.is_empty() {
        return;
    }
    let dim = features[0].len();
    let n = features.len() as f32;
    let mut mean = vec![0.0f32; dim];
    for row in features.iter() {
        for (i, v) in row.iter().enumerate() {
            mean[i] += v;
        }
    }
    for m in mean.iter_mut() {
        *m /= n;
    }
    let mut var = vec![0.0f32; dim];
    for row in features.iter() {
        for i in 0..dim {
            let d = row[i] - mean[i];
            var[i] += d * d;
        }
    }
    let stddev: Vec<f32> = var
        .iter()
        .map(|v| (v / n).sqrt())
        .collect();
    for row in features.iter_mut() {
        for i in 0..dim {
            row[i] = (row[i] - mean[i]) / (stddev[i] + 1e-5);
        }
    }
}

/// Features ready for the TitaNet graph: CMVN applied, zero-padded to a
/// multiple of 16 frames. Returns (row-major [padded_frames][80], original_frames).
pub fn embedding_features(samples: &[f32]) -> (Vec<f32>, usize) {
    let mut feats = compute_fbank(samples);
    let orig_frames = feats.len();
    if orig_frames == 0 {
        return (Vec::new(), 0);
    }
    cmvn_per_feature(&mut feats);
    if orig_frames % 16 != 0 {
        let pad = 16 - orig_frames % 16;
        for _ in 0..pad {
            feats.push(vec![0.0f32; NUM_MEL_BINS]);
        }
    }
    let flat: Vec<f32> = feats.into_iter().flatten().collect();
    (flat, orig_frames)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slaney_roundtrip() {
        for &hz in &[0.0f64, 100.0, 500.0, 1000.0, 3000.0, 7600.0] {
            let back = inv_mel_slaney(mel_slaney(hz));
            assert!((back - hz).abs() < 1.0, "hz={hz} back={back}");
        }
        assert!((mel_slaney(1000.0) - 15.0).abs() < 1e-9);
    }

    #[test]
    fn frame_count_snip_edges() {
        assert_eq!(num_frames(0), 0);
        assert_eq!(num_frames(399), 0);
        assert_eq!(num_frames(400), 1);
        assert_eq!(num_frames(16000), 98);
    }

    #[test]
    fn filterbank_rows_have_support() {
        let fb = mel_filterbank();
        assert_eq!(fb.len(), NUM_MEL_BINS);
        for (b, row) in fb.iter().enumerate() {
            assert!(row.iter().any(|&w| w > 0.0), "mel bin {b} empty");
        }
    }

    #[test]
    fn fbank_of_silence_is_finite() {
        let feats = compute_fbank(&vec![0.0f32; 16000]);
        assert_eq!(feats.len(), 98);
        assert!(feats.iter().flatten().all(|v| v.is_finite()));
    }
}
