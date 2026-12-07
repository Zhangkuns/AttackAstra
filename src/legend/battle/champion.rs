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

    #[inline(always)]
    pub(in crate::legend) fn champion_role(self) -> Option<usize> {
        match self {
            Self::Templar | Self::Bastion | Self::Bombard | Self::Tyrant => Some(0),
            Self::Acolyte | Self::Druid | Self::Oracle | Self::Sorcerer => Some(1),
            Self::Gladiator | Self::Architect | Self::Butcher | Self::Hunter => Some(2),
            _ => None,
        }
    }

    #[inline(always)]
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
        let (b1, b2) = (
            self.units[actor].skill_damage_1_bonus,
            self.units[actor].skill_damage_2_bonus,
        );
        let (mut damage, mut area) = ([0u16; TILE_COUNT], 0u32);
        if job.champion_role() == Some(2) {
            let (mut targets, mut tlen) = ([(0usize, 0u16); MAX_MOVE_RANGE], 0usize);
            for &s in swaps {
                if s.0 != usize::MAX {
                    targets[tlen] = s;
                    tlen += 1;
                }
            }
            let mut turn = [false; MAX_MOVE_RANGE];
            if job == Job::Hunter && tlen != 0 {
                let coords = |tile: u8| {
                    let [x, y] = self.board.coords[tile as usize];
                    [2 * i16::from(x) + i16::from(y & 1), i16::from(y)]
                };
                let (mut prev, mut prev_dir) = (coords(start), None);
                for (step, &tile) in path.steps[..usize::from(path.len)].iter().enumerate() {
                    let cur = coords(tile);
                    let dir = [cur[0] - prev[0], cur[1] - prev[1]];
                    turn[step] = prev_dir.is_some_and(|last| last != dir);
                    (prev_dir, prev) = (Some(dir), cur);
                }
            }
            for (pos, &(i, step)) in targets[..tlen].iter().enumerate() {
                damage[usize::from(self.units[i].tile)] = match job {
                    Job::Gladiator => step,
                    Job::Architect if pos == 0 || pos == tlen - 1 => 1 + tlen as u16,
                    Job::Architect => 1,
                    Job::Butcher if pos % 2 == 0 => 1 + b1,
                    Job::Butcher => 5 + b2,
                    Job::Hunter => 1 + b1 + (3 + b2) * u16::from(turn[usize::from(step - 1)]),
                    _ => unreachable!(),
                };
            }
        } else {
            area = if job.champion_role() == Some(0) {
                self.board.neighbors[destination]
            } else {
                self.board.rays[destination]
            };
            let occupied = self.occupancy();
            let count = (occupied & area).count_ones() as u16;
            let (mut highest, mut allies) = (0u16, 0u16);
            if job == Job::Bastion {
                for u in self.units.iter() {
                    if u.health != 0 && area & (1 << u.tile) != 0 {
                        highest = highest.max(u.health);
                    }
                }
            } else if job == Job::Acolyte {
                for u in &self.units[..PARTY_SIZE] {
                    if u.health != 0 && area & (1 << u.tile) != 0 {
                        allies += 1;
                    }
                }
            }
            let (mut total_rays, mut single_targets, mut closest) = (0u32, 0u32, 0u32);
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
                        let t = BitIndexes(hits)
                            .min_by_key(|&t| self.board.distance[destination][t])
                            .unwrap();
                        closest |= 1 << t;
                    }
                }
            }
            for (i, u) in self.units.iter().enumerate() {
                if u.health == 0 || area & (1 << u.tile) == 0 {
                    continue;
                }
                let tile = usize::from(u.tile);
                damage[tile] = match job {
                    Job::Templar => {
                        2 + b1 + (3 + b2) * u16::from(swaps.iter().any(|&(idx, _)| idx == i))
                    }
                    Job::Bastion => 2 + b1 + (2 + b2) * u16::from(u.health == highest),
                    Job::Bombard => {
                        1 + b1 + (occupied & self.board.neighbors[tile]).count_ones() as u16
                    }
                    Job::Tyrant => ((6 + b1) / count.max(1)).max(1),
                    Job::Acolyte if i < PARTY_SIZE => 1 + b2,
                    Job::Acolyte => 3 + b1 + (1 + b2) * allies,
                    Job::Druid => {
                        1 + b1 + u16::from(self.board.distance[destination][tile]) * (1 + b2)
                    }
                    Job::Oracle => {
                        (2 + b1 + (1 + b2) * u16::from(single_targets & (1 << tile) != 0))
                            * if total_rays == 1 { 2 } else { 1 }
                    }
                    Job::Sorcerer => 2 + b1 + (2 + b2) * u16::from(closest & (1 << tile) != 0),
                    _ => unreachable!(),
                };
            }
        }
        let mut piercing = false;
        if let Some(upg) = skill.upgrade {
            let (mut moved, mut mlen) = ([0usize; MAX_MOVE_RANGE], 0usize);
            for &(i, _) in swaps {
                if i != usize::MAX {
                    moved[mlen] = i;
                    mlen += 1;
                }
            }
            let mut ctx = BasicDamageCtx {
                battle: self,
                actor,
                upgrade: Some(upg),
                area,
                destination: Some(destination),
                path_len: path.len,
                moved: &moved[..mlen],
                piercing: false,
                damage: &mut damage,
            };
            upgrades::adjust_basic_damage(&mut ctx);
            piercing = ctx.piercing;
        }
        (damage, piercing)
    }
}
