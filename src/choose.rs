//! Constrained choice decoding: pick one of a fixed set of answers the way greedy decoding would,
//! running the model only where the answers differ.

use crate::gemma::{Cache, Gemma};
use crate::math::softmax;
use crate::pool::Pool;

/// A point where the surviving answers disagree.
pub struct Branch {
    /// Each candidate next token, its probability among the candidates, and the answers under it.
    pub options: Vec<(u32, f32, Vec<usize>)>,
}

pub struct Choice {
    pub index: usize,
    pub branches: Vec<Branch>,
}

/// `sequences` are the token ids of each answer, each ending in the end-of-turn token, all distinct.
/// `hidden` is the model's state after the prompt.
pub fn choose(
    net: &Gemma,
    cache: &mut Cache,
    mut hidden: Vec<f32>,
    sequences: &[Vec<u32>],
    int8: bool,
    pool: &Pool,
) -> Choice {
    let mut alive: Vec<usize> = (0..sequences.len()).collect();
    let mut pending = Vec::new();
    let mut branches = Vec::new();
    let mut depth = 0;
    // Distinct sequences that end in a token found nowhere else cannot be prefixes of each other,
    // so `depth` stays in range while two or more survive.
    while alive.len() > 1 {
        let mut children: Vec<u32> = alive.iter().map(|&a| sequences[a][depth]).collect();
        children.sort_unstable();
        children.dedup();
        let next = if let [only] = children[..] {
            only
        } else {
            if !pending.is_empty() {
                hidden = net.forward(&pending, cache, int8, false, pool);
                pending.clear();
            }
            let mut probs: Vec<f32> = children.iter().map(|&t| net.logit(&hidden, t)).collect();
            softmax(&mut probs);
            let best = (1..probs.len()).fold(0, |best, i| if probs[i] > probs[best] { i } else { best });
            let options = children
                .iter()
                .zip(probs)
                .map(|(&t, p)| (t, p, alive.iter().copied().filter(|&a| sequences[a][depth] == t).collect()))
                .collect();
            branches.push(Branch { options });
            children[best]
        };
        pending.push(next);
        alive.retain(|&a| sequences[a][depth] == next);
        depth += 1;
    }
    Choice { index: alive[0], branches }
}
