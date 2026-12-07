use super::{Job, LegendBattle, LegendParty, MAX_MOVE_RANGE, Outcome, PARTY_SIZE};

#[derive(Clone, Copy, Default)]
pub(super) struct BattlePassives {
    pub(super) shibboleth: bool,
    pathos: bool,
    last_rites: bool,
    axe_boomerang: bool,
    pub(super) war_cry: bool,
    inquisition: bool,
    conquest: bool,
    arsenal: bool,
    longshot: bool,
    abattoir: bool,
    dominance: bool,
    one_with_nature: bool,
    pub(super) flow: bool,
}

impl BattlePassives {
    pub(super) fn from_party(party: &LegendParty) -> Self {
        let mut p = Self::default();
        for u in party.equipped() {
            match (u.owner, u.id) {
                ("ACOLYTE_JOB", "SHIBBOLETH") => p.shibboleth = true,
                ("ACOLYTE_JOB", "PATHOS") => p.pathos = true,
                ("ACOLYTE_JOB", "LAST_RITES") => p.last_rites = true,
                ("GLADIATOR_JOB", "AXE_BOOMERANG") => p.axe_boomerang = true,
                ("GLADIATOR_JOB", "WARCRY") => p.war_cry = true,
                ("TEMPLAR_JOB", "INQUISITION") => p.inquisition = true,
                ("TEMPLAR_JOB", "CONQUEST") => p.conquest = true,
                ("BOMBARD_JOB", "ARSENAL") => p.arsenal = true,
                ("HUNTER_JOB", "LONGSHOT") => p.longshot = true,
                ("BUTCHER_JOB", "ABATTOIR") => p.abattoir = true,
                ("TYRANT_JOB", "DOMINANCE") => p.dominance = true,
                ("DRUID_JOB", "ONE_WITH_NATURE") => p.one_with_nature = true,
                ("SORCERER_JOB", "FLOW") => p.flow = true,
                _ => {}
            }
        }
        p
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
    pub(super) fn react_to_captain_action(
        &mut self,
        dealt_damage: bool,
        minion_deaths: u16,
    ) -> PassiveDamage {
        let mut result = PassiveDamage::default();
        for (active, piercing) in [
            (
                self.passives.dominance && self.units[0].health != 0 && minion_deaths >= 2,
                true,
            ),
            (
                self.passives.one_with_nature && self.units[1].health != 0 && !dealt_damage,
                false,
            ),
        ] {
            if !active || self.outcome != Outcome::Ongoing {
                continue;
            }
            let mut targets = [(0usize, 1u16); 32];
            let mut len = 0;
            for (index, unit) in self.units.iter().enumerate() {
                if unit.health != 0 && unit.job.is_astral() && len < targets.len() {
                    targets[len] = (index, 1);
                    len += 1;
                }
            }
            result.merge(
                self.apply_event_damage(targets[..len].iter().copied(), piercing)
                    .0,
            );
        }
        result
    }

    pub(super) fn apply_turn_start_champion_passives(&mut self) {
        if self.passives.arsenal && self.units[0].health != 0 {
            self.spawn_central_bombs(1);
        }
        if !self.passives.longshot || self.units[2].health == 0 {
            return;
        }
        let origin = usize::from(self.units[2].tile);
        let mut furthest = 0;
        let mut targets = [0usize; 32];
        let mut len = 0;
        for (index, unit) in self.units.iter().enumerate().skip(PARTY_SIZE) {
            if unit.health == 0 || !unit.job.is_astral() {
                continue;
            }
            let distance = self.board.distance[origin][usize::from(unit.tile)];
            if distance > furthest {
                furthest = distance;
                len = 0;
            }
            if distance == furthest && len < targets.len() {
                targets[len] = index;
                len += 1;
            }
        }
        let target = match &targets[..len] {
            [] => return,
            [only] => *only,
            tied => tied[self.rng.bounded(tied.len() as u32) as usize],
        };
        self.units[target].mark = (self.units[target].mark + 1).min(999);
    }

    pub(super) fn apply_abattoir(&mut self) {
        if !self.passives.abattoir || self.units[2].health == 0 {
            return;
        }
        let mut targets = [(0usize, 0u16); 32];
        let mut len = 0;
        for (index, unit) in self.units.iter().enumerate().skip(PARTY_SIZE) {
            if unit.health == 1 && len < targets.len() {
                targets[len] = (index, 0);
                len += 1;
            }
        }
        self.execute_enemies(targets[..len].iter().copied());
    }

    pub(super) fn apply_war_cry(&mut self, astral_deaths: u16) {
        if astral_deaths == 0 || !self.passives.war_cry {
            return;
        }
        // Only the first Astral death qualifies. A dead Gladiator cannot respond.
        self.passives.war_cry = false;
        if self.units[2].health == 0 {
            return;
        }
        for champion in &mut self.units[..PARTY_SIZE] {
            if champion.health != 0 {
                champion.speed_up = champion.speed_up.saturating_add(1);
            }
        }
    }

    pub(super) fn apply_inquisition(
        &mut self,
        actor: usize,
        swaps: &[(usize, u16); MAX_MOVE_RANGE],
    ) {
        if !self.passives.inquisition || self.units[0].health == 0 || self.units[actor].health == 0
        {
            return;
        }
        // Each shift step displaces at most one distinct unit. The actor does
        // not count as a displacement, and a teleport can only move two units.
        if swaps
            .iter()
            .filter(|&&(index, _)| index != usize::MAX)
            .count()
            >= 3
        {
            self.units[actor].revenge = (self.units[actor].revenge + 2).min(999);
        }
    }

    pub(super) fn apply_conquest(&mut self) {
        let templar = self.units[0];
        if !self.passives.conquest || templar.health == 0 {
            return;
        }
        let adjacent = self.board.neighbors[usize::from(templar.tile)];
        let count = self.units[PARTY_SIZE..]
            .iter()
            .filter(|unit| {
                unit.health != 0 && unit.job.is_astral() && adjacent & (1 << unit.tile) != 0
            })
            .count() as u16;
        self.units[0].speed_up = templar.speed_up.saturating_add(count);
    }

    pub(super) fn living_champions(&self) -> u8 {
        self.units[..PARTY_SIZE]
            .iter()
            .enumerate()
            .fold(0, |mask, (index, unit)| {
                mask | (u8::from(unit.health != 0) << index)
            })
    }

    pub(super) fn last_rites(&mut self, deaths: usize) -> PassiveDamage {
        let mut damage = PassiveDamage::default();
        if !self.passives.last_rites
            || self.units[1].health == 0
            || self.outcome != Outcome::Ongoing
        {
            return damage;
        }
        for _ in 0..deaths {
            let mut targets = [(0usize, 4u16); 32];
            let mut len = 0;
            for (index, unit) in self.units.iter().enumerate() {
                if unit.health != 0 && unit.job.is_astral() && len < targets.len() {
                    targets[len] = (index, 4);
                    len += 1;
                }
            }
            damage.merge(
                self.apply_event_damage(targets[..len].iter().copied(), false)
                    .0,
            );
            if self.outcome != Outcome::Ongoing {
                break;
            }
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
            for unit in &mut self.units[PARTY_SIZE..] {
                if unit.health != 0 && unit.job == Job::Cerberus {
                    unit.damage_up = (unit.damage_up + 2 * damage.astral_deaths).min(999);
                }
            }
        }
    }

    pub(super) fn astral_hit_responses(&mut self, mut hits: u128) {
        if hits == 0 {
            return;
        }
        let mut wurm = None;
        while hits != 0 {
            let index = hits.trailing_zeros() as usize;
            hits &= hits - 1;
            let unit = self.units[index];
            if unit.health == 0 {
                continue;
            }
            match unit.job {
                Job::Fairy => {
                    let free = self.board.neighbors[usize::from(unit.tile)]
                        & !(self.occupancy() | self.blocked);
                    if let Some(tile) = self.pick_tile(self.best_teleport_tiles(free)) {
                        self.units[index].tile = tile;
                    }
                }
                Job::Wurm => wurm = Some(unit.tile),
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
        if self.passives.axe_boomerang
            && actor != 2
            && self.units[2].health != 0
            && self.outcome == Outcome::Ongoing
        {
            let mut dead_air = 0;
            let mut dead_earth = false;
            let mut dead_soul_health = 0;
            let mut dead_bombs = 0;
            for &(index, _) in swaps {
                if index == usize::MAX
                    || index < PARTY_SIZE
                    || self.units[index].health == 0
                    || (index < 128 && (result.hits & (1u128 << index)) != 0)
                {
                    continue;
                }
                let unit = self.units[index];
                // A damage event can be intercepted or reduced to zero.
                if self.damage(index, 1) != 0 && index < 128 {
                    result.hits |= 1u128 << index;
                }
                if self.units[index].health == 0 {
                    // The champion passive's kills are their own minion-action
                    // aggregate: soul and bomb death passives still respond.
                    match unit.job {
                        Job::AirMinion => dead_air |= 1 << unit.tile,
                        Job::EarthMinion => dead_earth = true,
                        Job::SoulMinion => dead_soul_health = unit.max_health,
                        Job::BombMinion => dead_bombs |= 1 << unit.tile,
                        _ => self.finish_passive_astral_death(index, &mut result),
                    }
                }
            }
            result.merge(self.soul_death_damage(dead_soul_health));
            if self.outcome == Outcome::Ongoing {
                result.merge(self.explode_bombs(dead_bombs));
            }
            if dead_earth {
                result.astral_deaths += u16::from(self.update_earth_health());
            }
            self.check_outcome();
            if self.outcome == Outcome::Ongoing {
                let previous = self.living_champions();
                self.explode_air_minions(dead_air);
                let deaths = (previous & !self.living_champions()).count_ones() as usize;
                self.resolve_champion_rebirth(true);
                self.check_outcome();
                result.merge(self.last_rites(deaths));
            }
        }
        if self.passives.pathos
            && friendly_fire
            && self.units[1].health != 0
            && self.outcome == Outcome::Ongoing
        {
            let targets = || {
                self.units
                    .iter()
                    .enumerate()
                    .filter(|(_, unit)| unit.health != 0 && unit.job.is_astral())
            };
            let choice = match targets().count() {
                0 | 1 => 0,
                count => self.rng.bounded(count as u32) as usize,
            };
            if let Some((index, _)) = targets().nth(choice) {
                if self.damage(index, 2) != 0 && index < 128 {
                    result.hits |= 1u128 << index;
                }
                if self.units[index].health == 0 {
                    self.finish_passive_astral_death(index, &mut result);
                }
                self.check_outcome();
            }
        }
        result
    }

    fn finish_passive_astral_death(&mut self, index: usize, result: &mut PassiveDamage) {
        let unit = self.units[index];
        if !unit.job.is_astral() {
            return;
        }
        result.astral_deaths += 1;
        if unit.rebirth {
            self.revive(index);
        } else if unit.job == Job::Ooze {
            self.spawn_slimes(usize::from(unit.tile));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{legend::LegendSetup, rng::Pcg32};
    use serde_json::{Value, json};

    #[test]
    fn equipped_legend_passives_match_godot() {
        let mut failures = Vec::new();
        for line in include_str!("../../../tests/legend-upgrades-oracle.jsonl").lines() {
            let (upgrade, seed, frames): (&str, u64, Vec<Value>) =
                serde_json::from_str(line).unwrap();
            let mut passives = BattlePassives::default();
            match upgrade {
                "pathos" => passives.pathos = true,
                "last_rites" => passives.last_rites = true,
                "axe_boomerang" => passives.axe_boomerang = true,
                _ => unreachable!(),
            }
            let setup = LegendSetup::from_seed(seed).encounter(0, 0).unwrap();
            let roster_len = PARTY_SIZE + setup.enemies.len();
            let mut battle = LegendBattle::build(
                setup,
                Pcg32::new(seed),
                Pcg32::new(seed),
                ["TEMPLAR_JOB", "ACOLYTE_JOB", "GLADIATOR_JOB"],
                passives,
            )
            .unwrap();
            for frame in frames {
                if let Some(action) = frame[3].as_u64() {
                    assert_eq!(
                        json!(battle.legal_actions().iter().collect::<Vec<_>>()),
                        frame[2],
                        "{upgrade} seed {seed} mask before action {}",
                        frame[1]
                    );
                    battle.step(action as u16).unwrap();
                }
                let roster: Vec<_> = battle.units()[..roster_len]
                    .iter()
                    .map(|unit| {
                        let [x, y] = battle.board().coords[usize::from(unit.tile())];
                        json!([x, y, unit.health(), u8::from(unit.used())])
                    })
                    .collect();
                let mut extras = battle.units()[roster_len..]
                    .iter()
                    .filter(|unit| unit.health() != 0)
                    .collect::<Vec<_>>();
                extras.sort_unstable_by_key(|unit| unit.tile());
                let extras = extras
                    .iter()
                    .map(|unit| {
                        if unit.is_minion() {
                            json!([unit.tile(), unit.health()])
                        } else {
                            json!([unit.tile(), unit.health(), unit.job_id()])
                        }
                    })
                    .collect::<Vec<_>>();
                let actual = json!([
                    battle.turn(),
                    battle.outcome() as u8,
                    battle.actions(),
                    battle.overkill(),
                    roster
                ]);
                if actual != frame[4]
                    || json!(extras) != frame[5]
                    || json!(battle.blocked_tiles()) != frame[6]
                {
                    failures.push(format!("{upgrade} seed {seed} frame {} action {}: actual {actual} {extras:?} expected {} {}", frame[1], frame[3], frame[4], frame[5]));
                    break;
                }
            }
        }
        assert!(failures.is_empty(), "{}", failures.join("\n"));
    }
}

#[cfg(test)]
mod captain_tests {
    use crate::legend::{
        LEGEND_PICK_CHAMPION, LEGEND_PICK_LEADER, LegendCampaign, legend_champions,
    };
    use serde_json::{Value, json};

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
            let seed = frames[0][0][0].as_u64().unwrap();
            let mut game = LegendCampaign::full_unlock(seed);
            for id in roster {
                let index = legend_champions()
                    .iter()
                    .position(|job| job.id == id)
                    .unwrap();
                game.step(LEGEND_PICK_CHAMPION + index as u16).unwrap();
            }
            game.step(LEGEND_PICK_LEADER + leader).unwrap();
            if captain == "butcher" {
                game.set_abattoir_fixture();
            }
            for [frame, mark] in frames {
                let index = &frame[1];
                if let Some(action) = frame[3].as_u64() {
                    let legal = game.legal_actions().collect::<Vec<_>>();
                    assert_eq!(json!(legal), frame[2], "{captain} {index} legal actions");
                    game.step(action as u16).unwrap();
                }
                let battle = game.battle();
                let count = frame[4][4].as_array().unwrap().len();
                let positions = battle.units[..count]
                    .iter()
                    .map(|unit| {
                        let [x, y] = battle.board.coords[usize::from(unit.tile)];
                        json!([x, y, unit.health, u8::from(unit.used)])
                    })
                    .collect::<Vec<_>>();
                assert_eq!(
                    json!([
                        battle.turn,
                        battle.outcome() as u8,
                        battle.actions(),
                        battle.overkill(),
                        positions
                    ]),
                    frame[4],
                    "{captain} {index} state"
                );
                assert_eq!(
                    json!(battle.blocked),
                    frame[6],
                    "{captain} {index} obstacles"
                );
                let mut minions = battle.units[count..]
                    .iter()
                    .filter(|unit| unit.health != 0)
                    .collect::<Vec<_>>();
                minions.sort_unstable_by_key(|unit| unit.tile);
                let minions = minions
                    .into_iter()
                    .map(|unit| {
                        if unit.job_id() == "BOMB" {
                            json!([unit.tile, unit.health, unit.job_id()])
                        } else {
                            json!([unit.tile, unit.health])
                        }
                    })
                    .collect::<Vec<_>>();
                assert_eq!(json!(minions), frame[5], "{captain} {index} minions");
                assert_eq!(
                    json!(
                        battle.units[..count]
                            .iter()
                            .map(|unit| unit.mark)
                            .collect::<Vec<_>>()
                    ),
                    mark[1],
                    "{captain} {index} Mark"
                );
            }
        }
    }
}
