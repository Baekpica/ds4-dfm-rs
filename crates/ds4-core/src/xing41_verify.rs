use crate::{Error, Result, Session};

impl Session<'_> {
    /// Read the committed predictor row for the same next token as the target logits.
    /// Requires DS4_XING41_VERIFY_MTP=1 at open and at least two committed tokens.
    pub fn xing41_mtp_logits(&self) -> Result<Vec<f32>> {
        let count = self.shape.n_vocab as usize;
        let mut logits = vec![0.0; count];
        // The native session owns its optional predictor; it copies exactly the
        // full vocabulary and checks that the saved frontier is still current.
        let copied = unsafe {
            ds4_sys::ds4_bridge_xing41_mtp_logits(
                self.raw.as_ptr(),
                logits.as_mut_ptr(),
                count as i32,
            )
        };
        if copied <= 0 || copied as usize != count {
            return Err(Error {
                code: 1,
                message: "no aligned Xing MTP distribution at this checkpoint".into(),
            });
        }
        Ok(logits)
    }
}
