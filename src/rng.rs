#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct Pcg32(u64);

impl Pcg32 {
    const INC: u64 = (1442695040888963407 << 1) | 1;
    const MULT: u64 = 6364136223846793005;

    pub(crate) fn new(seed: u64) -> Self {
        Self(
            Self::INC
                .wrapping_add(seed)
                .wrapping_mul(Self::MULT)
                .wrapping_add(Self::INC),
        )
    }

    pub(crate) fn next(&mut self) -> u32 {
        let old = self.0;
        self.0 = old.wrapping_mul(Self::MULT).wrapping_add(Self::INC);
        ((((old >> 18) ^ old) >> 27) as u32).rotate_right((old >> 59) as u32)
    }

    // Godot RandomPCG::randf() on the CLZ32 path. Only the 0.5 comparison
    // matters here, but retain the float32 rounding at the boundary.
    pub(crate) fn randf_gt_half(&mut self) -> bool {
        let exponent = self.next();
        if exponent == 0 {
            return false;
        }
        let significand = (self.next() | 0x8000_0001) as f32;
        exponent.leading_zeros() == 0 && significand > 2_147_483_648.0
    }

    pub(crate) fn weighted_index(&mut self, weights: &[f32]) -> Option<usize> {
        let total: f32 = weights.iter().sum();
        if total <= 0.0 {
            return None;
        }
        // Godot's CLZ32 randf path, with an exact power-of-two scaling factor.
        let exponent = self.next();
        let draw = if exponent == 0 {
            0.0
        } else {
            let significand = (self.next() | 0x8000_0001) as f32;
            significand * f32::from_bits((95 - exponent.leading_zeros()) << 23)
        };
        let mut remaining = draw * total;
        for (index, weight) in weights.iter().enumerate() {
            remaining -= weight;
            if remaining < 0.0 {
                return Some(index);
            }
        }
        weights.iter().rposition(|weight| *weight > 0.0)
    }

    pub(crate) fn bounded(&mut self, bound: u32) -> u32 {
        let threshold = bound.wrapping_neg() % bound;
        loop {
            let draw = self.next();
            if draw >= threshold {
                return draw % bound;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn observed_godot_vector() {
        let expected = [
            492690617, 1919685028, 3561993920, 683038915, 1183706632, 413921556,
        ];
        let mut rng = super::Pcg32::new(42);
        assert_eq!(expected, std::array::from_fn(|_| rng.next()));
    }
}
