//! Independent seed derivation for campaign, team and search streams.

pub const TEAM_SEED_SALT: u64 = 0x243f_6a88_85a3_08d3;
#[allow(dead_code)]
pub const SEARCH_SEED_SALT: u64 = 0x1319_8a2e_0370_7344;

pub fn mix_seed(base: u64, salt: u64) -> u64 {
    let mut z = base.wrapping_add(salt).wrapping_add(0x9e37_79b9_7f4a_7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}
