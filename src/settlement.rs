const LEVEL_XP: [u32; 7] = [0, 50, 150, 300, 500, 700, 1000];

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct VictoryXp {
    pub astrals: u16,
    pub minions: u16,
    pub overkill: u16,
    pub survivors: u16,
    pub efficiency: u16,
    pub extra: u32,
}

impl VictoryXp {
    pub(crate) fn simple_arena(minions: u16, overkill: u16, actions: u16, survivors: u8) -> Self {
        let efficiency = efficiency_xp(i64::from(actions) - 3);
        Self {
            astrals: 6,
            minions,
            overkill,
            survivors: 6 * u16::from(survivors),
            efficiency,
            extra: 0,
        }
    }

    pub fn total(self) -> u32 {
        self.extra
            + [
                self.astrals,
                self.minions,
                self.overkill,
                self.survivors,
                self.efficiency,
            ]
            .into_iter()
            .map(u32::from)
            .sum::<u32>()
    }
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct Progress {
    xp: u32,
    pending: Option<VictoryXp>,
}

impl Progress {
    pub const fn new(xp: u32) -> Self {
        Self { xp, pending: None }
    }

    pub const fn xp(&self) -> u32 {
        self.xp
    }

    pub fn level(&self) -> usize {
        LEVEL_XP.partition_point(|&threshold| threshold <= self.xp)
    }

    /// A run slot cannot silently replace an unclaimed result.
    pub fn stage(&mut self, result: VictoryXp) -> Result<(), VictoryXp> {
        if self.pending.is_some() {
            return Err(result);
        }
        self.pending = Some(result);
        Ok(())
    }

    pub fn pending(&self) -> Option<VictoryXp> {
        self.pending
    }

    pub fn claim(&mut self) -> Option<u32> {
        let gain = self.pending.take()?.total();
        self.xp = self.xp.saturating_add(gain);
        Some(gain)
    }
}

pub(crate) fn efficiency_xp(action_diff: i64) -> u16 {
    match action_diff {
        -16..=-6 => 96,
        -5 => 72,
        -4 => 56,
        -3 => 42,
        -2 => 30,
        -1 => 20,
        0 => 12,
        1 => 8,
        2 => 4,
        3 => 2,
        4 => 1,
        _ => 0,
    }
}
