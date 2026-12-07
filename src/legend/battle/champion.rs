use super::upgrades::{self, BasicDamageCtx, BasicSkill};
use super::{Job, LegendBattle, PARTY_SIZE};
use crate::{BitIndexes, MAX_MOVE_RANGE, Path, TILE_COUNT};

impl Job {
    pub(in crate::legend) fn champion_for_id(id: &str) -> Option<Self> {
        [
            Self::Templar,
            Self::Bastion,
            Self::Bombard,
            Self::Tyrant,
            Self::Acolyte,
            Self::Druid,
            Self::Oracle,
            Self::Sorcerer,
            Self::Gladiator,
            Self::Architect,
            Self::Butcher,
            Self::Hunter,
        ]
        .into_iter()
        .find(|job| job.id() == id)
    }

    pub(in crate::legend) fn champion_role(self) -> Option<usize> {
        match self {
            Self::Templar | Self::Bastion | Self::Bombard | Self::Tyrant => Some(0),
            Self::Acolyte | Self::Druid | Self::Oracle | Self::Sorcerer => Some(1),
            Self::Gladiator | Self::Architect | Self::Butcher | Self::Hunter => Some(2),
            _ => None,
        }
    }

    #[inline]
    pub(in crate::legend) fn champion_code(self) -> i16 {
        match self {
            Self::Acolyte => 1,
            Self::Architect => 2,
            Self::Bastion => 3,
            Self::Bombard => 4,
            Self::Butcher => 5,
            Self::Druid => 6,
            Self::Gladiator => 7,
            Self::Hunter => 8,
            Self::Oracle => 9,
            Self::Sorcerer => 10,
            Self::Templar => 11,
            Self::Tyrant => 12,
            _ => 0,
        }
    }
}

impl LegendBattle {
    /// Base damage for a champion's basic skill, with `_alter_abilities`
    /// template bonuses applied, then the equipped replacement-skill override.
    ///
    /// `skill` is the *effective* skill resolved once from the equipped set, so
    /// the preview mask and the real cast use the same definition.
    pub(super) fn basic_skill_damage(
        &mut self,
        skill: BasicSkill,
        actor: usize,
        start: u8,
        destination: usize,
        path: Path,
        swaps: &[(usize, u16); MAX_MOVE_RANGE],
    ) -> ([u16; TILE_COUNT], bool) {
        let job = skill.job;
        let (bonus_1, bonus_2) = {
            let unit = &self.units[actor];
            (unit.skill_damage_1_bonus, unit.skill_damage_2_bonus)
        };
        // Tile indexes are bounded even when the unit history grows past the board size.
        let mut damage = [0; TILE_COUNT];
        let mut area = 0;
        if job.champion_role() == Some(2) {
            let targets: Vec<_> = swaps.iter().filter(|&&(i, _)| i != usize::MAX).collect();
            let mut changes_direction = [false; MAX_MOVE_RANGE];
            let coords = |tile: u8| {
                let [x, y] = self.board.coords[tile as usize];
                [2 * i16::from(x) + i16::from(y & 1), i16::from(y)]
            };
            let mut previous = coords(start);
            let mut previous_direction = None;
            for (step, &tile) in path.steps[..usize::from(path.len)].iter().enumerate() {
                let current = coords(tile);
                let direction = [current[0] - previous[0], current[1] - previous[1]];
                changes_direction[step] = previous_direction.is_some_and(|last| last != direction);
                previous_direction = Some(direction);
                previous = current;
            }
            for (pos, &&(i, step)) in targets.iter().enumerate() {
                damage[usize::from(self.units[i].tile)] = match job {
                    Job::Gladiator => step,
                    Job::Architect if pos == 0 || pos == targets.len() - 1 => {
                        1 + targets.len() as u16
                    }
                    Job::Architect => 1,
                    Job::Butcher if pos % 2 == 0 => 1 + bonus_1,
                    Job::Butcher => 5 + bonus_2,
                    Job::Hunter => {
                        1 + bonus_1
                            + (3 + bonus_2) * u16::from(changes_direction[usize::from(step - 1)])
                    }
                    _ => unreachable!(),
                };
            }
        } else {
            area = if job.champion_role() == Some(0) {
                self.board.neighbors[destination]
            } else {
                self.board.rays[destination]
            };
            let targets = || {
                self.units
                    .iter()
                    .enumerate()
                    .filter(|(_, u)| u.health != 0 && area & (1 << u.tile) != 0)
            };
            let occupied = self.occupancy();
            let count = (occupied & area).count_ones() as u16;
            let highest = if job == Job::Bastion {
                targets().map(|(_, u)| u.health).max().unwrap_or(0)
            } else {
                0
            };
            let allies = if job == Job::Acolyte {
                targets().filter(|(i, _)| *i < PARTY_SIZE).count() as u16
            } else {
                0
            };
            let mut total_rays = 0;
            let mut single_targets = 0;
            let mut closest = 0;
            if matches!(job, Job::Oracle | Job::Sorcerer) {
                for ray in self.board.directional_rays[destination] {
                    let hits = ray & occupied;
                    if hits == 0 {
                        continue;
                    }
                    total_rays += 1;
                    if hits.is_power_of_two() {
                        single_targets |= hits;
                    }
                    if job == Job::Sorcerer {
                        let tile = BitIndexes(hits)
                            .min_by_key(|&tile| self.board.distance[destination][tile])
                            .unwrap();
                        closest |= 1 << tile;
                    }
                }
            }
            for (i, unit) in targets() {
                let tile = unit.tile as usize;
                damage[tile] = match job {
                    Job::Templar => {
                        2 + bonus_1
                            + (3 + bonus_2) * u16::from(swaps.iter().any(|&(index, _)| index == i))
                    }
                    Job::Bastion => 2 + bonus_1 + (2 + bonus_2) * u16::from(unit.health == highest),
                    Job::Bombard => {
                        1 + bonus_1 + (occupied & self.board.neighbors[tile]).count_ones() as u16
                    }
                    Job::Tyrant => ((6 + bonus_1) / count.max(1)).max(1),
                    Job::Acolyte if i < PARTY_SIZE => 1 + bonus_2,
                    Job::Acolyte => 3 + bonus_1 + (1 + bonus_2) * allies,
                    Job::Druid => {
                        1 + bonus_1
                            + u16::from(self.board.distance[destination][tile]) * (1 + bonus_2)
                    }
                    Job::Oracle => {
                        (2 + bonus_1 + (1 + bonus_2) * u16::from(single_targets & (1 << tile) != 0))
                            * if total_rays == 1 { 2 } else { 1 }
                    }
                    Job::Sorcerer => {
                        2 + bonus_1 + (2 + bonus_2) * u16::from(closest & (1 << tile) != 0)
                    }
                    _ => unreachable!(),
                };
            }
        }
        let job = self.units[actor].job();
        let mut ctx = BasicDamageCtx {
            battle: self,
            actor,
            job,
            upgrade: skill.upgrade,
            area,
            from_tile: start,
            destination: Some(destination),
            path_len: path.len,
            moved: swaps
                .iter()
                .filter(|&&(index, _)| index != usize::MAX)
                .map(|&(index, _)| index)
                .collect(),
            piercing: false,
            damage: &mut damage,
        };
        upgrades::adjust_basic_damage(&mut ctx);
        let piercing = ctx.piercing;
        (damage, piercing)
    }
}
