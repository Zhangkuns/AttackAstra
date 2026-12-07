use super::{Job, LegendBattle, LegendParty, MAX_MOVE_RANGE, Outcome, PARTY_SIZE, add_cap};

pub(super) const P_SHIBBOLETH: u16 = 1 << 0;
const P_PATHOS: u16 = 1 << 1;
const P_LAST_RITES: u16 = 1 << 2;
const P_AXE_BOOMERANG: u16 = 1 << 3;
pub(super) const P_WAR_CRY: u16 = 1 << 4;
const P_INQUISITION: u16 = 1 << 5;
const P_CONQUEST: u16 = 1 << 6;
const P_ARSENAL: u16 = 1 << 7;
const P_LONGSHOT: u16 = 1 << 8;
const P_ABATTOIR: u16 = 1 << 9;
const P_DOMINANCE: u16 = 1 << 10;
const P_ONE_WITH_NATURE: u16 = 1 << 11;
pub(super) const P_FLOW: u16 = 1 << 12;

#[derive(Clone, Copy, Default)]
pub(super) struct BattlePassives(pub(super) u16);

impl BattlePassives {
    #[inline(always)]
    pub(super) fn has(self, bit: u16) -> bool {
        self.0 & bit != 0
    }
    pub(super) fn from_party(party: &LegendParty) -> Self {
        const TABLE: &[(&str, &str, u16)] = &[
            ("ACOLYTE_JOB", "SHIBBOLETH", P_SHIBBOLETH),
            ("ACOLYTE_JOB", "PATHOS", P_PATHOS),
            ("ACOLYTE_JOB", "LAST_RITES", P_LAST_RITES),
            ("GLADIATOR_JOB", "AXE_BOOMERANG", P_AXE_BOOMERANG),
            ("GLADIATOR_JOB", "WARCRY", P_WAR_CRY),
            ("TEMPLAR_JOB", "INQUISITION", P_INQUISITION),
            ("TEMPLAR_JOB", "CONQUEST", P_CONQUEST),
            ("BOMBARD_JOB", "ARSENAL", P_ARSENAL),
            ("HUNTER_JOB", "LONGSHOT", P_LONGSHOT),
            ("BUTCHER_JOB", "ABATTOIR", P_ABATTOIR),
            ("TYRANT_JOB", "DOMINANCE", P_DOMINANCE),
            ("DRUID_JOB", "ONE_WITH_NATURE", P_ONE_WITH_NATURE),
            ("SORCERER_JOB", "FLOW", P_FLOW),
        ];
        let mut bits = 0u16;
        for u in party.equipped() {
            if let Some(&(_, _, b)) = TABLE.iter().find(|&&(o, id, _)| o == u.owner && id == u.id) {
                bits |= b;
            }
        }
        Self(bits)
    }
}

#[derive(Clone, Copy, Default)]
pub(super) struct PassiveDamage {
    pub(super) astral_deaths: u16,
    pub(super) hits: u128,
}

impl PassiveDamage {
    #[inline(always)]
    pub(super) fn merge(&mut self, other: Self) {
        self.astral_deaths += other.astral_deaths;
        self.hits |= other.hits;
    }
}

impl LegendBattle {
    pub(super) fn damage_living_astrals(&mut self, amount: u16, piercing: bool) -> PassiveDamage {
        let mut targets = [(0usize, amount); 32];
        let mut len = 0;
        for (i, u) in self.units.iter().enumerate() {
            if u.health != 0 && u.job.is_astral() && len < targets.len() {
                targets[len] = (i, amount);
                len += 1;
            }
        }
        self.apply_event_damage(targets[..len].iter().copied(), piercing)
            .0
    }

    pub(super) fn react_to_captain_action(
        &mut self,
        dealt_damage: bool,
        minion_deaths: u16,
    ) -> PassiveDamage {
        let mut result = PassiveDamage::default();
        for (active, piercing) in [
            (
                self.passives.has(P_DOMINANCE) && self.units[0].health != 0 && minion_deaths >= 2,
                true,
            ),
            (
                self.passives.has(P_ONE_WITH_NATURE) && self.units[1].health != 0 && !dealt_damage,
                false,
            ),
        ] {
            if active && self.outcome == Outcome::Ongoing {
                result.merge(self.damage_living_astrals(1, piercing));
            }
        }
        result
    }

    pub(super) fn apply_turn_start_champion_passives(&mut self) {
        if self.passives.has(P_ARSENAL) && self.units[0].health != 0 {
            self.spawn_central_bombs(1);
        }
        if !self.passives.has(P_LONGSHOT) || self.units[2].health == 0 {
            return;
        }
        let origin = usize::from(self.units[2].tile);
        let (mut furthest, mut targets, mut len) = (0, [0usize; 32], 0);
        for (i, u) in self.units.iter().enumerate().skip(PARTY_SIZE) {
            if u.health == 0 || !u.job.is_astral() {
                continue;
            }
            let d = self.board.distance[origin][usize::from(u.tile)];
            if d > furthest {
                furthest = d;
                len = 0;
            }
            if d == furthest && len < targets.len() {
                targets[len] = i;
                len += 1;
            }
        }
        let target = match &targets[..len] {
            [] => return,
            [only] => *only,
            tied => tied[self.rng.bounded(tied.len() as u32) as usize],
        };
        add_cap(&mut self.units[target].mark, 1);
    }

    pub(super) fn apply_abattoir(&mut self) {
        if !self.passives.has(P_ABATTOIR) || self.units[2].health == 0 {
            return;
        }
        let mut targets = [(0usize, 0u16); 32];
        let mut len = 0;
        for (i, u) in self.units.iter().enumerate().skip(PARTY_SIZE) {
            if u.health == 1 && len < targets.len() {
                targets[len] = (i, 0);
                len += 1;
            }
        }
        self.execute_enemies(targets[..len].iter().copied());
    }

    pub(super) fn apply_war_cry(&mut self, astral_deaths: u16) {
        if astral_deaths == 0 || !self.passives.has(P_WAR_CRY) {
            return;
        }
        self.passives.0 &= !P_WAR_CRY;
        if self.units[2].health == 0 {
            return;
        }
        for c in self.units[..PARTY_SIZE]
            .iter_mut()
            .filter(|u| u.health != 0)
        {
            c.speed_up = c.speed_up.saturating_add(1);
        }
    }

    pub(super) fn apply_inquisition(
        &mut self,
        actor: usize,
        swaps: &[(usize, u16); MAX_MOVE_RANGE],
    ) {
        if self.passives.has(P_INQUISITION)
            && self.units[0].health != 0
            && self.units[actor].health != 0
            && swaps.iter().filter(|&&(i, _)| i != usize::MAX).count() >= 3
        {
            add_cap(&mut self.units[actor].revenge, 2);
        }
    }

    pub(super) fn apply_conquest(&mut self) {
        let t = self.units[0];
        if !self.passives.has(P_CONQUEST) || t.health == 0 {
            return;
        }
        let adj = self.board.neighbors[usize::from(t.tile)];
        let n = self.units[PARTY_SIZE..]
            .iter()
            .filter(|u| u.health != 0 && u.job.is_astral() && adj & (1 << u.tile) != 0)
            .count() as u16;
        self.units[0].speed_up = t.speed_up.saturating_add(n);
    }

    pub(super) fn living_champions(&self) -> u8 {
        self.units[..PARTY_SIZE]
            .iter()
            .enumerate()
            .fold(0, |m, (i, u)| m | (u8::from(u.health != 0) << i))
    }

    pub(super) fn last_rites(&mut self, deaths: usize) -> PassiveDamage {
        let mut damage = PassiveDamage::default();
        if !self.passives.has(P_LAST_RITES) || self.units[1].health == 0 {
            return damage;
        }
        for _ in 0..deaths {
            if self.outcome != Outcome::Ongoing {
                break;
            }
            damage.merge(self.damage_living_astrals(4, false));
        }
        damage
    }

    pub(super) fn respond_to_astral_damage(&mut self, damage: PassiveDamage) {
        if self.outcome != Outcome::Ongoing {
            return;
        }
        self.apply_war_cry(damage.astral_deaths);
        self.astral_hit_responses(damage.hits);
        if damage.astral_deaths != 0 {
            for u in &mut self.units[PARTY_SIZE..] {
                if u.health != 0 && u.job == Job::Cerberus {
                    add_cap(&mut u.damage_up, 2 * damage.astral_deaths);
                }
            }
        }
    }

    pub(super) fn astral_hit_responses(&mut self, mut hits: u128) {
        let mut wurm = None;
        while hits != 0 {
            let i = hits.trailing_zeros() as usize;
            hits &= hits - 1;
            let u = self.units[i];
            if u.health == 0 {
                continue;
            }
            match u.job {
                Job::Fairy => {
                    let free = self.board.neighbors[usize::from(u.tile)]
                        & !(self.occupancy() | self.blocked);
                    if let Some(tile) = self.pick_tile(self.best_teleport_tiles(free)) {
                        self.units[i].tile = tile;
                    }
                }
                Job::Wurm => wurm = Some(u.tile),
                _ => {}
            }
        }
        if let Some(tile) = wurm {
            self.wurm_obstacles(tile);
        }
    }

    pub(super) fn skill_passive_damage(
        &mut self,
        actor: usize,
        swaps: &[(usize, u16); MAX_MOVE_RANGE],
        friendly_fire: bool,
    ) -> PassiveDamage {
        let mut result = PassiveDamage::default();
        if self.passives.has(P_AXE_BOOMERANG)
            && actor != 2
            && self.units[2].health != 0
            && self.outcome == Outcome::Ongoing
        {
            let (mut dead_air, mut dead_earth, mut dead_soul, mut dead_bombs) = (0, false, 0, 0);
            for &(i, _) in swaps {
                if i == usize::MAX
                    || i < PARTY_SIZE
                    || self.units[i].health == 0
                    || (i < 128 && (result.hits & (1u128 << i)) != 0)
                {
                    continue;
                }
                let u = self.units[i];
                if self.damage(i, 1) != 0 && i < 128 {
                    result.hits |= 1u128 << i;
                }
                if self.units[i].health == 0 {
                    match u.job {
                        Job::AirMinion => dead_air |= 1 << u.tile,
                        Job::EarthMinion => dead_earth = true,
                        Job::SoulMinion => dead_soul = u.max_health,
                        Job::BombMinion => dead_bombs |= 1 << u.tile,
                        _ => self.finish_passive_astral_death(i, &mut result),
                    }
                }
            }
            let air_deaths = self.drain_minion_deaths(
                false,
                dead_bombs,
                dead_soul,
                dead_earth,
                dead_air,
                &mut result,
            );
            if air_deaths != 0 {
                result.merge(self.last_rites(air_deaths));
            }
        }
        if self.passives.has(P_PATHOS)
            && friendly_fire
            && self.units[1].health != 0
            && self.outcome == Outcome::Ongoing
        {
            let targets = || {
                self.units
                    .iter()
                    .enumerate()
                    .filter(|(_, u)| u.health != 0 && u.job.is_astral())
            };
            let choice = match targets().count() {
                0 | 1 => 0,
                n => self.rng.bounded(n as u32) as usize,
            };
            if let Some((i, _)) = targets().nth(choice) {
                if self.damage(i, 2) != 0 && i < 128 {
                    result.hits |= 1u128 << i;
                }
                if self.units[i].health == 0 {
                    self.finish_passive_astral_death(i, &mut result);
                }
                self.check_outcome();
            }
        }
        result
    }

    fn finish_passive_astral_death(&mut self, i: usize, result: &mut PassiveDamage) {
        let u = self.units[i];
        if !u.job.is_astral() {
            return;
        }
        result.astral_deaths += 1;
        if u.rebirth {
            self.revive(i);
        } else if u.job == Job::Ooze {
            self.spawn_slimes(usize::from(u.tile));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::frame_check::{ExtraFmt, assert_frame, draft_campaign, frame_parts};
    use super::*;
    use crate::{legend::LegendSetup, rng::Pcg32};
    use serde_json::{Value, json};

    #[test]
    fn equipped_legend_passives_match_godot() {
        let mut failures = Vec::new();
        for line in include_str!("../../../tests/legend-upgrades-oracle.jsonl").lines() {
            let (upgrade, seed, frames): (&str, u64, Vec<Value>) =
                serde_json::from_str(line).unwrap();
            let passives = BattlePassives(match upgrade {
                "pathos" => P_PATHOS,
                "last_rites" => P_LAST_RITES,
                "axe_boomerang" => P_AXE_BOOMERANG,
                _ => unreachable!(),
            });
            let setup = LegendSetup::from_seed(seed).encounter(0, 0).unwrap();
            let roster_len = PARTY_SIZE + setup.enemies.len();
            let mut battle = LegendBattle::construct_inline(
                LegendBattle::inline_from_encounter(setup).unwrap(),
                Pcg32::new(seed),
                Pcg32::new(seed),
                ["TEMPLAR_JOB", "ACOLYTE_JOB", "GLADIATOR_JOB"],
                passives,
            )
            .unwrap();
            battle.start_turn();
            for frame in frames {
                if let Some(a) = frame[3].as_u64() {
                    assert_eq!(
                        json!(battle.legal_actions().iter().collect::<Vec<_>>()),
                        frame[2],
                        "{upgrade} seed {seed} {}",
                        frame[1]
                    );
                    battle.step(a as u16).unwrap();
                }
                let (actual, extras) = frame_parts(&battle, roster_len, ExtraFmt::NonMinion);
                if actual != frame[4]
                    || extras != frame[5]
                    || json!(battle.blocked_tiles()) != frame[6]
                {
                    failures.push(format!(
                        "{upgrade} seed {seed} f{} a{}: {actual} {extras} != {} {}",
                        frame[1], frame[3], frame[4], frame[5]
                    ));
                    break;
                }
            }
        }
        assert!(failures.is_empty(), "{}", failures.join("\n"));
    }

    #[test]
    fn captain_draft_and_combat_match_the_original() {
        for line in include_str!("../../../tests/legend-captain-oracle.jsonl").lines() {
            let (captain, frames): (String, Vec<[Value; 2]>) = serde_json::from_str(line).unwrap();
            let (roster, leader) = match captain.as_str() {
                "bombard" => (["BOMBARD_JOB", "ACOLYTE_JOB", "GLADIATOR_JOB"], 0),
                "hunter" => (["BASTION_JOB", "ACOLYTE_JOB", "HUNTER_JOB"], 2),
                "butcher" => (["BASTION_JOB", "ACOLYTE_JOB", "BUTCHER_JOB"], 2),
                _ => panic!("unknown fixture captain"),
            };
            let mut game = draft_campaign(frames[0][0][0].as_u64().unwrap(), roster, leader);
            if captain == "butcher" {
                game.set_abattoir_fixture();
            }
            for [frame, mark] in frames {
                let label = format!("{captain} {}", frame[1]);
                if let Some(a) = frame[3].as_u64() {
                    assert_eq!(
                        json!(game.legal_actions().collect::<Vec<_>>()),
                        frame[2],
                        "{label}"
                    );
                    game.step(a as u16).unwrap();
                }
                let b = game.battle();
                assert_frame(b, &frame, ExtraFmt::Bomb, &label);
                let n = frame[4][4].as_array().unwrap().len();
                assert_eq!(
                    json!(b.units[..n].iter().map(|u| u.mark).collect::<Vec<_>>()),
                    mark[1],
                    "{label} Mark"
                );
            }
        }
    }
}
