// Ling VQ's embedded MTP, or Ling-3.3's DSpark, on the shared trial/commit
// contract: native drafts and verifies, Rust keeps the accepted prefix.
/// The anchor and DSpark's five proposals; an MTP trial fills at most four.
const TRIAL_CAP: usize = 6;

/// How many of DSpark's proposals a verify pass carries. The drafter rates
/// each proposal; a row adds 6-11 ms to a 51 ms pass and saves a pass when
/// it holds, so a proposal pays while the chance that it is reached and right
/// stays above [`Self::FLOOR`]. The ratings assume greedy targets, so they
/// are scaled by what lately held. Where not even the first proposal pays,
/// drafting rests for 1, 2, 4 .. tokens.
///
/// At those costs 142,007 held-out tokens decode at 29.4 tok/s; two drafts
/// always give 26.9, five 24.3, and [`crate::minimax_mtp::DsparkGate`]'s
/// pauses on top of the depth 28.0. Drafts that never hold cost 7%.
#[derive(Clone, Debug, Default)]
pub(crate) struct DraftDepth {
    expected: f64,
    held: f64,
    rest: u32,
    streak: u32,
}

impl DraftDepth {
    const FLOOR: f64 = 0.25;
    /// Proposals for which the drafter's own rating counts.
    const PRIOR: f64 = 8.0;
    const DECAY: f64 = 0.98;
    /// Longest rest, in tokens.
    const REST: u32 = 16;

    fn trust(&self) -> f64 {
        (self.held + Self::PRIOR) / (self.expected + Self::PRIOR)
    }

    /// Rows to verify: the anchor and the proposals worth their cost.
    fn rows(&self, ratings: &[f32], floor: f64) -> usize {
        let trust = self.trust();
        let mut reached = 1.0;
        let worth = ratings.iter().take_while(|&&p| {
            reached *= (trust * f64::from(p)).min(1.0);
            reached >= floor
        });
        1 + worth.count()
    }

    /// Whether the next token decodes without a proposal.
    fn resting(&mut self) -> bool {
        let resting = self.rest > 0;
        self.rest = self.rest.saturating_sub(1);
        resting
    }

    /// No proposal was worth a row. Nothing was tested, so the record fades.
    fn idle(&mut self) {
        self.streak = (self.streak * 2).clamp(1, Self::REST);
        self.rest = self.streak;
        self.expected *= Self::DECAY;
        self.held *= Self::DECAY;
    }

    /// `kept` of the proposals rated `ratings` held; the next one did not.
    fn observe(&mut self, ratings: &[f32], kept: usize) {
        self.streak = 0;
        for (i, &p) in ratings.iter().take(kept + 1).enumerate() {
            self.expected = self.expected * Self::DECAY + f64::from(p);
            self.held = self.held * Self::DECAY + f64::from(u8::from(i < kept));
        }
    }
}

/// `DS4_LING33_DRAFT_FLOOR`: the chance below which a proposal is not
/// verified (0 verifies every one).
fn draft_floor() -> f64 {
    static FLOOR: std::sync::OnceLock<f64> = std::sync::OnceLock::new();
    *FLOOR.get_or_init(|| {
        std::env::var("DS4_LING33_DRAFT_FLOOR")
            .ok()
            .and_then(|v| v.parse().ok())
            .filter(|v: &f64| (0.0..=1.0).contains(v))
            .unwrap_or(DraftDepth::FLOOR)
    })
}

impl crate::Session<'_> {
    pub(super) fn eval_ling31_argmax(
        &mut self,
        first: i32,
        max_tokens: i32,
        eos: i32,
        limit: &mut dyn FnMut(&[i32]) -> usize,
    ) -> crate::Result<Vec<i32>> {
        if max_tokens <= 0 {
            return Ok(Vec::new());
        }
        if self.host.draft_depth.resting() {
            self.eval(first)?;
            return Ok(vec![first]);
        }
        let mut ratings = [0f32; TRIAL_CAP - 1];
        let drafts = if max_tokens > 1 {
            self.ling33_propose(first, &mut ratings)?
        } else {
            0
        };
        let ratings = &ratings[..drafts];
        let max_tokens = if drafts > 0 {
            let rows = self.host.draft_depth.rows(ratings, draft_floor());
            max_tokens.min(rows as i32)
        } else {
            max_tokens
        };
        if drafts > 0 && max_tokens < 2 {
            self.host.draft_depth.idle();
            self.eval(first)?;
            return Ok(vec![first]);
        }
        let mut tokens = [0; TRIAL_CAP];
        let mut target = [0; TRIAL_CAP];
        let mut err = [0u8; 512];
        // SAFETY: Category 8 FFI. The exclusive session and bounded output
        // buffers remain live for the call; native retains no host pointers.
        let n = unsafe {
            ds4_sys::ds4_bridge_ling31_trial(
                self.raw.as_ptr(),
                first,
                max_tokens,
                tokens.as_mut_ptr(),
                target.as_mut_ptr(),
                TRIAL_CAP as i32,
                err.as_mut_ptr().cast(),
                err.len(),
            )
        };
        if n == 0 {
            self.eval(first)?;
            return Ok(vec![first]);
        }
        if n < 0 {
            self.step_failed();
            return Err(crate::fail(n, &err));
        }
        if n as usize > TRIAL_CAP || n > max_tokens || tokens[0] != first {
            self.invalidate();
            return Err(crate::Error {
                code: 1,
                message: "invalid Ling-3.1 trial result".into(),
            });
        }
        let n = n as usize;
        let mut keep = 1;
        while keep < n && tokens[keep - 1] != eos && tokens[keep] == target[keep - 1] {
            keep += 1;
        }
        if drafts > 0 && (keep == n || tokens[keep - 1] != eos) {
            self.host.draft_depth.observe(&ratings[..n - 1], keep - 1);
        }
        let keep = limit(&tokens[..keep]).clamp(1, keep);
        // SAFETY: Category 8 FFI. keep is within the pending trial; native
        // commits device state and returns before Rust updates its timeline.
        let rc = unsafe {
            ds4_sys::ds4_bridge_ling31_commit(
                self.raw.as_ptr(),
                keep as i32,
                err.as_mut_ptr().cast(),
                err.len(),
            )
        };
        if rc != 0 {
            self.step_failed();
            return Err(crate::fail(rc, &err));
        }
        for &token in &tokens[..keep] {
            self.host.commit_eval(token);
        }
        Ok(tokens[..keep].to_vec())
    }

    /// DSpark's ratings of its proposals after `first`, which the next trial
    /// verifies; 0 without that drafter.
    fn ling33_propose(&mut self, first: i32, ratings: &mut [f32]) -> crate::Result<usize> {
        let mut err = [0u8; 512];
        // SAFETY: The exclusive session and the bounded output buffer outlive
        // the call; native retains no host pointers.
        let n = unsafe {
            ds4_sys::ds4_bridge_ling33_propose(
                self.raw.as_ptr(),
                first,
                ratings.as_mut_ptr(),
                ratings.len() as i32,
                err.as_mut_ptr().cast(),
                err.len(),
            )
        };
        if n < 0 || n as usize > ratings.len() {
            self.step_failed();
            return Err(crate::fail(n, &err));
        }
        Ok(n as usize)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn depth_follows_the_ratings() {
        let depth = DraftDepth::default();
        let rows = |ratings: &[f32]| depth.rows(ratings, DraftDepth::FLOOR);
        assert_eq!(rows(&[0.9, 0.9, 0.9, 0.9, 0.9]), 6);
        assert_eq!(rows(&[0.9, 0.5, 0.4, 0.9, 0.9]), 3);
        assert_eq!(rows(&[0.1, 0.9, 0.9, 0.9, 0.9]), 1);
        assert_eq!(depth.rows(&[0.1; 5], 0.0), 6);
    }

    #[test]
    fn misses_lower_the_trust() {
        let mut depth = DraftDepth::default();
        let ratings = [0.6; 5];
        assert_eq!(depth.rows(&ratings, DraftDepth::FLOOR), 3);
        for _ in 0..40 {
            depth.observe(&ratings, 0);
        }
        assert_eq!(depth.rows(&ratings, DraftDepth::FLOOR), 1);
        for _ in 0..200 {
            depth.observe(&ratings, 5);
        }
        assert_eq!(depth.rows(&ratings, DraftDepth::FLOOR), 6);
    }

    #[test]
    fn worthless_proposals_rest_longer() {
        let mut depth = DraftDepth::default();
        let mut rests = Vec::new();
        for _ in 0..6 {
            depth.idle();
            let mut rest = 0;
            while depth.resting() {
                rest += 1;
            }
            rests.push(rest);
        }
        assert_eq!(rests, [1, 2, 4, 8, 16, 16]);
        // A verified pass ends the streak.
        depth.observe(&[0.9], 1);
        depth.idle();
        assert_eq!(depth.rest, 1);
    }
}
