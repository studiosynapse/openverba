//! Pure, deterministic embedding clustering matching sherpa-onnx
//! `FastClustering` (round 6): hierarchical agglomerative clustering with
//! **complete linkage** on cosine dissimilarity (`1 - cos`, clamped at 0),
//! rows L2-normalized first. Cut mode: fixed `num_speakers` (merge closest
//! pairs until that many clusters remain), or automatic: stop when the next
//! merge distance would exceed `threshold` (mirrors fastcluster
//! `cutree_cdist` semantics used by sherpa with its `threshold`).
//!
//! Tie-breaking: lowest cluster-index pair in scan order (deterministic).

fn normalize(v: &[f32]) -> Vec<f32> {
    let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    if norm == 0.0 {
        v.to_vec()
    } else {
        v.iter().map(|x| x / norm).collect()
    }
}

/// Cluster embeddings into speaker ids (0-based, in first-appearance order
/// of the surviving clusters as merged — labels follow the surviving
/// cluster's lowest original index order via final relabeling by first member).
pub fn cluster_embeddings(
    embeddings: &[Vec<f32>],
    num_speakers: Option<u32>,
    threshold: f32,
) -> Vec<u32> {
    let n = embeddings.len();
    if n == 0 {
        return Vec::new();
    }
    if n == 1 {
        return vec![0];
    }
    let normed: Vec<Vec<f32>> = embeddings.iter().map(|e| normalize(e)).collect();

    // Pairwise cosine dissimilarity matrix (complete linkage distances are
    // derived from member pairs, so store the full matrix).
    let mut dist = vec![vec![0.0f32; n]; n];
    for i in 0..n {
        for j in (i + 1)..n {
            let cos: f32 = normed[i]
                .iter()
                .zip(normed[j].iter())
                .map(|(a, b)| a * b)
                .sum();
            let d = (1.0 - cos).max(0.0);
            dist[i][j] = d;
            dist[j][i] = d;
        }
    }
    let complete = |a: &[usize], b: &[usize]| -> f32 {
        let mut m = 0.0f32;
        for &i in a {
            for &j in b {
                if dist[i][j] > m {
                    m = dist[i][j];
                }
            }
        }
        m
    };

    let mut clusters: Vec<Vec<usize>> = (0..n).map(|i| vec![i]).collect();
    let target: Option<usize> = num_speakers.map(|k| (k as usize).max(1).min(n));

    while clusters.len() > 1 {
        if let Some(t) = target {
            if clusters.len() <= t {
                break;
            }
        }
        // Find closest pair (complete linkage); scan order = deterministic ties.
        let mut best: Option<(usize, usize, f32)> = None;
        for i in 0..clusters.len() {
            for j in (i + 1)..clusters.len() {
                let d = complete(&clusters[i], &clusters[j]);
                if best.map(|(_, _, bd)| d < bd).unwrap_or(true) {
                    best = Some((i, j, d));
                }
            }
        }
        let (i, j, d) = best.expect("at least one pair when >1 cluster");
        if target.is_none() && d > threshold {
            break;
        }
        let moved = std::mem::take(&mut clusters[j]);
        clusters[i].extend(moved);
        clusters.remove(j);
    }

    // Relabel compactly by first appearance order of members (input order),
    // matching the 0-based ids sherpa returns for the same partitioning
    // up to permutation (label identity itself is arbitrary for diarization).
    let mut labels = vec![0u32; n];
    let mut order: Vec<usize> = Vec::new();
    for (ci, members) in clusters.iter().enumerate() {
        for &m in members {
            labels[m] = ci as u32;
            order.push(m);
        }
    }
    // Renumber so ids follow increasing first-member index (stable, readable).
    let mut first_members: Vec<(usize, u32)> = clusters
        .iter()
        .enumerate()
        .map(|(ci, members)| (*members.iter().min().unwrap_or(&0), ci as u32))
        .collect();
    first_members.sort();
    let mut remap = vec![0u32; clusters.len()];
    for (new_id, (_, old_id)) in first_members.iter().enumerate() {
        remap[*old_id as usize] = new_id as u32;
    }
    for l in labels.iter_mut() {
        *l = remap[*l as usize];
    }
    let _ = order;
    labels
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn identical_embeddings_same_cluster() {
        let embs = vec![vec![1.0, 0.0], vec![1.0, 0.0], vec![0.9, 0.1]];
        let labels = cluster_embeddings(&embs, None, 0.65);
        assert_eq!(labels, vec![0, 0, 0]);
    }

    #[test]
    fn orthogonal_embeddings_separate_clusters() {
        let embs = vec![vec![1.0, 0.0], vec![0.0, 1.0]];
        let labels = cluster_embeddings(&embs, None, 0.65);
        assert_eq!(labels, vec![0, 1]);
    }

    #[test]
    fn empty_input_empty_labels() {
        assert!(cluster_embeddings(&[], None, 0.65).is_empty());
    }

    #[test]
    fn num_speakers_merges_to_target() {
        // Three directions; forcing 2 speakers must merge the closest pair
        // (x-axis and the 45-degree vector), leaving y separate.
        let embs = vec![
            vec![1.0, 0.0],
            vec![0.0, 1.0],
            vec![0.7071, 0.7071],
        ];
        let labels = cluster_embeddings(&embs, Some(2), 0.65);
        let distinct: std::collections::HashSet<u32> = labels.iter().copied().collect();
        assert_eq!(distinct.len(), 2);
        assert_ne!(labels[1], labels[2]);
    }

    #[test]
    fn auto_threshold_splits_far_pair() {
        // Endpoints only: cos = -1 -> distance 2 > 0.65 -> separate clusters.
        let embs = vec![vec![1.0, 0.0], vec![-1.0, 0.0]];
        let labels = cluster_embeddings(&embs, None, 0.65);
        assert_eq!(labels, vec![0, 1]);
    }
}
