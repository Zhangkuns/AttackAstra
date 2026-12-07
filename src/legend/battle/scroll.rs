use super::passives::PassiveDamage;
use super::upgrades;
use super::upgrades::Modifier;
use super::{Job, LegendBattle, PARTY_SIZE};
use crate::{BitIndexes, Outcome, TILE_COUNT};

#[derive(Clone, Copy)]
enum EventImpact {
    Damage { piercing: bool },
    Execute,
    HealthSteal { stealer: usize },
}

#[derive(Default)]
struct ScrollImpact {
    direct_deaths: usize,
    astral_deaths: u16,
    minion_deaths: u16,
    dealt_damage: bool,
}

impl ScrollImpact {
    fn merge(&mut self, other: Self) {
        self.direct_deaths += other.direct_deaths;
        self.astral_deaths += other.astral_deaths;
        self.minion_deaths += other.minion_deaths;
        self.dealt_damage |= other.dealt_damage;
    }
}

pub(in crate::legend) struct ScrollRewards {
    pub(in crate::legend) power: Option<usize>,
    pub(in crate::legend) fixed_scroll: Option<&'static str>,
    pub(in crate::legend) flow: u16,
}

impl LegendBattle {
    fn recent_living_mover(&self) -> Option<usize> {
        self.living_move_order()
            .next()
            .map(|slot| slot as usize - 1)
    }

    pub(super) fn resolve_lunge(&mut self, actor: usize) {
        for (index, unit) in self.units[..PARTY_SIZE].iter_mut().enumerate() {
            if unit.health != 0 && std::mem::take(&mut unit.lunge) {
                unit.haste = unit.haste.saturating_sub(2);
                if index == actor {
                    unit.fatigue = true;
                }
            }
        }
    }

    fn guard_targets(&self) -> u32 {
        let mut lowest = u16::MAX;
        let mut ties = 0;
        for (i, unit) in self.units[..PARTY_SIZE].iter().enumerate() {
            if unit.health == 0 || unit.protect || unit.health > lowest {
                continue;
            }
            if unit.health < lowest {
                lowest = unit.health;
                ties = 0;
            }
            ties |= 1 << i;
        }
        ties
    }

    fn champion_neighbors(&self) -> u32 {
        self.units[..PARTY_SIZE]
            .iter()
            .filter(|unit| unit.health != 0)
            .fold(0, |tiles, unit| {
                tiles | self.board.neighbors[usize::from(unit.tile)]
            })
    }

    fn adjacent_enemy_minions(&self) -> impl Iterator<Item = usize> + '_ {
        let adjacent = self.champion_neighbors();
        (PARTY_SIZE..self.units.len()).filter(move |&i| {
            let unit = self.units[i];
            unit.health != 0 && unit.job.is_minion() && adjacent & (1 << unit.tile) != 0
        })
    }

    fn quell_targets(&self) -> impl Iterator<Item = usize> + '_ {
        let neighbors = self.units[PARTY_SIZE..]
            .iter()
            .filter(|u| u.health != 0 && u.job.is_astral())
            .fold(0, |tiles, u| {
                tiles | self.board.neighbors[usize::from(u.tile)]
            });
        (PARTY_SIZE..self.units.len()).filter(move |&i| {
            let unit = self.units[i];
            unit.health != 0 && unit.job.is_minion() && neighbors & (1 << unit.tile) != 0
        })
    }

    fn raze_targets(&self) -> impl Iterator<Item = usize> + '_ {
        let adjacent = self
            .units
            .iter()
            .filter(|u| u.health != 0 && !u.job.is_minion())
            .fold(0, |tiles, u| {
                tiles | self.board.neighbors[usize::from(u.tile)]
            });
        (PARTY_SIZE..self.units.len()).filter(move |&i| {
            let unit = self.units[i];
            unit.health != 0 && unit.job.is_minion() && adjacent & (1 << unit.tile) != 0
        })
    }

    fn health_parity_targets(&self, id: &str) -> impl Iterator<Item = usize> + '_ {
        let enemy_only = matches!(id, "SPELL_CUBE_2" | "SPELL_SQUARE_2");
        let parity = u16::from(matches!(id, "SPELL_CUBE" | "SPELL_CUBE_2"));
        (if enemy_only { PARTY_SIZE } else { 0 }..self.units.len()).filter(move |&i| {
            let hp = self.units[i].health;
            hp != 0 && hp % 2 == parity
        })
    }

    fn astral_targets(&self, id: &str) -> u32 {
        let adjacent_to_champions = match id {
            "SPELL_REPULSE" | "SPELL_LIGHTNING_BOLT_2" => self.champion_neighbors(),
            _ => 0,
        };
        let occupied = if id == "SPELL_LIGHTNING_BOLT" {
            self.occupancy()
        } else {
            0
        };
        // GLOOM's `_alter_spell` edit is a party-side spell-template change, so
        // the execute threshold is raised by the player champions' bonus, not
        // by the target's own (zero) bonus.
        let execute_bonus = self.units[..PARTY_SIZE]
            .iter()
            .map(|unit| unit.execute_threshold_bonus.max(0) as u16)
            .max()
            .unwrap_or(0);
        let mut targets = 0;
        let mut best_health = u16::MAX;
        for unit in &self.units[PARTY_SIZE..] {
            if unit.health == 0 || !unit.job.is_astral() {
                continue;
            }
            match id {
                "SPELL_REPULSE" if adjacent_to_champions & (1 << unit.tile) == 0 => continue,
                "SPELL_LIGHTNING_BOLT"
                    if self.board.neighbors[usize::from(unit.tile)] & occupied != 0 =>
                {
                    continue;
                }
                "SPELL_LIGHTNING_BOLT_2" if adjacent_to_champions & (1 << unit.tile) != 0 => {
                    continue;
                }
                "SPELL_CHALLENGE_1" | "SPELL_CHALLENGE_2" if unit.protect => continue,
                "SPELL_FISSURE" if unit.health == unit.max_health() => continue,
                "SPELL_CONSUME" | "SPELL_CONSUME_2"
                    if unit.health > 3u16.saturating_add(execute_bonus) =>
                {
                    continue;
                }
                "SPELL_CHILL" | "SPELL_PENANCE" | "SPELL_TRAP" | "SPELL_SOUL_CLEAVE"
                | "SPELL_HUNT" => {
                    if unit.health > best_health {
                        continue;
                    }
                    if unit.health < best_health {
                        best_health = unit.health;
                        targets = 0;
                    }
                }
                "SPELL_INCINERATE" if unit.health > unit.max_health() / 2 => continue,
                "SPELL_DEADEYE" | "SPELL_DEMOLISH" => {
                    if targets != 0 && unit.health < best_health {
                        continue;
                    }
                    if targets == 0 || unit.health > best_health {
                        best_health = unit.health;
                        targets = 0;
                    }
                }
                _ => {}
            }
            // The battle has 31 tiles. Dead astrals can remain in the unit list,
            // so use tile bits for live targets, independent of their indices.
            targets |= 1 << unit.tile;
        }
        targets
    }

    fn draw_astral(&mut self, tiles: u32) -> Option<usize> {
        if tiles == 0 {
            return None;
        }
        let choice = self.rng.next() % tiles.count_ones();
        // Original targeting walks the living astrals in creation order.
        (PARTY_SIZE..self.units.len())
            .filter(|&i| self.units[i].health != 0 && tiles & (1 << self.units[i].tile) != 0)
            .nth(choice as usize)
    }

    fn draw_lowest_champion(&mut self) -> usize {
        let champions = &self.units[..PARTY_SIZE];
        let lowest = champions
            .iter()
            .filter(|u| u.health != 0)
            .map(|u| u.health)
            .min()
            .unwrap();
        let tied = champions
            .iter()
            .enumerate()
            .filter(|(_, u)| u.health == lowest);
        let choice = self.rng.next() as usize % tied.clone().count();
        tied.map(|(index, _)| index).nth(choice).unwrap()
    }

    fn draw_enemies(&mut self, count: usize, amount: u16) -> Vec<(usize, u16)> {
        let mut remaining: Vec<_> = (PARTY_SIZE..self.units.len())
            .filter(|&i| self.units[i].health != 0)
            .collect();
        (0..count.min(remaining.len()))
            .map(|_| {
                let choice = self.rng.next() as usize % remaining.len();
                (remaining.remove(choice), amount)
            })
            .collect()
    }

    pub(super) fn apply_event_damage(
        &mut self,
        targets: impl IntoIterator<Item = (usize, u16)>,
        piercing: bool,
    ) -> (PassiveDamage, usize) {
        let (damage, champion_deaths, _) =
            self.apply_event_impact(targets, EventImpact::Damage { piercing });
        (damage, champion_deaths)
    }

    fn apply_event_impact(
        &mut self,
        targets: impl IntoIterator<Item = (usize, u16)>,
        impact: EventImpact,
    ) -> (PassiveDamage, usize, ScrollImpact) {
        self.apply_event_impacts(
            targets.into_iter().map(|(i, amount)| (i, amount, impact)),
            |_, _| {},
        )
    }

    fn apply_event_impacts(
        &mut self,
        targets: impl IntoIterator<Item = (usize, u16, EventImpact)>,
        after_direct_events: impl FnOnce(&mut Self, &ScrollImpact),
    ) -> (PassiveDamage, usize, ScrollImpact) {
        let mut summary = ScrollImpact::default();
        let mut result = PassiveDamage::default();
        let mut champion_deaths = 0;
        let mut killed_ooze = 0;
        let mut dead_air = 0;
        let mut dead_bombs = 0;
        let mut dead_earth = false;
        let mut dead_soul_health = 0;
        let mut stolen = [0u16; PARTY_SIZE];
        for (index, amount, impact) in targets {
            let unit = self.units[index];
            match impact {
                EventImpact::Damage { piercing } => {
                    if self.apply_damage(index, amount, piercing) == 0 {
                        continue;
                    }
                    summary.dealt_damage = true;
                }
                EventImpact::HealthSteal { stealer } => {
                    let amount = amount.min(unit.health);
                    if amount == 0 {
                        continue;
                    }
                    self.units[index].health -= amount;
                    stolen[stealer] += amount;
                    if self.units[index].health == 0 {
                        self.units[index].clear_death_modifiers();
                        if unit.job.is_minion() && !unit.rebirth {
                            self.minions_killed = self.minions_killed.saturating_add(1);
                        }
                    }
                }
                EventImpact::Execute => {
                    if unit.health == 0 {
                        continue;
                    }
                    self.execute_unit(index);
                }
            }
            let killed = self.units[index].health == 0;
            summary.direct_deaths += usize::from(killed);
            summary.minion_deaths += u16::from(killed && unit.job.is_minion());
            summary.astral_deaths += u16::from(killed && unit.job.is_astral());
            if index < PARTY_SIZE {
                champion_deaths += usize::from(killed);
                continue;
            }
            if matches!(impact, EventImpact::Damage { .. })
                && matches!(unit.job, Job::Fairy | Job::Wurm)
                && index < 128
            {
                result.hits |= 1u128 << index;
            }
            if killed {
                result.astral_deaths += u16::from(unit.job.is_astral());
                if unit.rebirth {
                    self.revive(index);
                } else {
                    match unit.job {
                        Job::Ooze => killed_ooze |= 1 << unit.tile,
                        Job::AirMinion => dead_air |= 1 << unit.tile,
                        Job::BombMinion => dead_bombs |= 1 << unit.tile,
                        Job::EarthMinion => dead_earth = true,
                        Job::SoulMinion => dead_soul_health = unit.max_health(),
                        _ => {}
                    }
                }
            }
        }
        for (i, amount) in stolen.into_iter().enumerate() {
            self.heal_living(i, amount);
        }
        self.resolve_champion_rebirth(true);
        after_direct_events(self, &summary);
        for tile in BitIndexes(killed_ooze) {
            self.spawn_slimes(tile);
        }
        self.check_outcome();
        // `content/mechanics/minion_passives.tres` orders the minion
        // responders bomb < soul < earth < air for one death aggregate. The
        // bomb response may end the battle, in which case the later responders
        // are skipped (the victory-race capture).
        if self.outcome == Outcome::Ongoing {
            result.merge(self.explode_bombs(dead_bombs));
        }
        if self.outcome == Outcome::Ongoing {
            result.merge(self.soul_death_damage(dead_soul_health));
        }
        if self.outcome == Outcome::Ongoing && dead_earth {
            result.astral_deaths += u16::from(self.update_earth_health());
            self.check_outcome();
        }
        if self.outcome == Outcome::Ongoing && dead_air != 0 {
            let before = self.living_champions();
            self.explode_air_minions(dead_air);
            champion_deaths += (before & !self.living_champions()).count_ones() as usize;
            self.resolve_champion_rebirth(true);
            self.check_outcome();
        }
        (result, champion_deaths, summary)
    }

    pub(super) fn explode_bombs(&mut self, tiles: u32) -> PassiveDamage {
        if tiles == 0 {
            return PassiveDamage::default();
        }
        let blast_area = BitIndexes(tiles).fold(0, |area, tile| area | self.board.neighbors[tile]);
        let destroyed = self.blocked & blast_area;
        self.destroy_obstacles(destroyed);
        // MUNITIONS_CACHE / SHORT_FUSE add one to every Bomb's passive damage.
        let per_bomb = 2u16.saturating_add(self.bomb_damage_bonus);
        let targets: Vec<_> = (PARTY_SIZE..self.units.len())
            .filter_map(|i| {
                let unit = self.units[i];
                let hits = (self.board.neighbors[usize::from(unit.tile)] & tiles).count_ones();
                (unit.health != 0 && hits != 0).then_some((i, per_bomb * hits as u16))
            })
            .collect();
        let previous_cause = self.damage_cause;
        self.damage_cause = upgrades::DamageSource::Bomb;
        let result = self.apply_event_damage(targets, false).0;
        self.damage_cause = previous_cause;
        result
    }

    pub(super) fn destroy_obstacles(&mut self, mask: u32) {
        if mask == 0 {
            return;
        }
        self.blocked &= !mask;
        // The original selects a destruction effect from the global RNG.
        for _ in BitIndexes(mask) {
            self.global_rng.next();
        }
        upgrades::dispatch(
            self,
            &upgrades::UpgradeEvent::ObstacleDestruction { tiles: mask },
        );
    }

    fn draw_central_tiles(&mut self, count: usize, start: u8, keep_paths: bool) -> Vec<usize> {
        let center = self
            .board
            .coords
            .iter()
            .position(|xy| *xy == [3, 0])
            .unwrap();
        let occupied = self.occupancy();
        let leaders = if keep_paths {
            self.units
                .iter()
                .filter(|u| u.health != 0 && !u.job.is_minion())
                .fold(0, |mask, unit| mask | (1 << unit.tile))
        } else {
            0
        };
        let free = !(occupied | self.blocked);
        let mut selected = 0;
        let mut tiles = Vec::new();
        for radius in start..5 {
            let mut choices: Vec<_> = (0..TILE_COUNT)
                .filter(|&tile| tile != center && self.board.distance[center][tile] <= radius)
                .chain([center])
                .filter(|&tile| (free & !selected) & (1 << tile) != 0)
                .collect();
            while tiles.len() < count && !choices.is_empty() {
                let choice = self.rng.next() as usize % choices.len();
                let tile = choices.remove(choice);
                let proposed = selected | 1 << tile;
                if keep_paths
                    && !super::pathing::connected(self.board, self.blocked | proposed, leaders)
                {
                    continue;
                }
                selected = proposed;
                tiles.push(tile);
            }
            if tiles.len() == count {
                break;
            }
        }
        tiles
    }

    pub(super) fn spawn_central_bombs(&mut self, count: usize) {
        self.spawn_central_bombs_from(count, 1);
    }

    fn spawn_central_bombs_from(&mut self, count: usize, radius: u8) {
        for tile in self.draw_central_tiles(count, radius, false) {
            self.spawn(Job::BombMinion, tile as u8, 2);
        }
    }

    pub(super) fn heal_living(&mut self, index: usize, mut amount: u16) -> u16 {
        if amount == 0 || self.units[index].health == 0 {
            return 0;
        }
        if upgrades::intercept(
            self,
            &upgrades::UpgradeEvent::Heal {
                target: index,
                amount,
            },
            &mut amount,
        ) {
            return 0;
        }
        let unit = &mut self.units[index];
        let healed = amount.min(unit.max_health() - unit.health);
        if healed == 0 {
            return 0;
        }
        unit.health += healed;
        self.upgrade_heal_log.push((index, healed));
        upgrades::dispatch(
            self,
            &upgrades::UpgradeEvent::Heal {
                target: index,
                amount: healed,
            },
        );
        healed
    }

    fn steal_from(&mut self, stealer: usize, targets: Vec<(usize, u16)>) -> ScrollImpact {
        self.apply_scroll_impact(targets, EventImpact::HealthSteal { stealer })
    }

    fn adjacent_units(&self, index: usize, enemies_only: bool) -> impl Iterator<Item = usize> + '_ {
        let tile = usize::from(self.units[index].tile);
        let [x, y] = self.board.coords[tile];
        // Godot's staggered square grid orders neighbors right, bottom, left, top.
        let right = y.rem_euclid(2);
        let left = right - 1;
        [
            [x + right, y + 1],
            [x + left, y + 1],
            [x + left, y - 1],
            [x + right, y - 1],
        ]
        .into_iter()
        .filter_map(move |coords| {
            (if enemies_only { PARTY_SIZE } else { 0 }..self.units.len()).find(|&i| {
                let unit = self.units[i];
                unit.health != 0
                    && self.board.neighbors[tile] & (1 << unit.tile) != 0
                    && self.board.coords[usize::from(unit.tile)] == coords
            })
        })
    }

    fn open_tiles(&self) -> bool {
        (self.blocked | self.occupancy()).count_ones() < TILE_COUNT as u32
    }

    fn bombs(&self) -> impl Iterator<Item = usize> + '_ {
        (PARTY_SIZE..self.units.len()).filter(|&i| {
            let unit = self.units[i];
            unit.health != 0 && unit.job == Job::BombMinion
        })
    }

    fn apply_scroll_damage(
        &mut self,
        targets: impl IntoIterator<Item = (usize, u16)>,
        piercing: bool,
    ) -> ScrollImpact {
        self.apply_scroll_impact(targets, EventImpact::Damage { piercing })
    }

    fn apply_scroll_impact(
        &mut self,
        targets: impl IntoIterator<Item = (usize, u16)>,
        impact: EventImpact,
    ) -> ScrollImpact {
        self.apply_scroll_impacts(targets.into_iter().map(|(i, amount)| (i, amount, impact)))
    }

    fn apply_scroll_impacts(
        &mut self,
        targets: impl IntoIterator<Item = (usize, u16, EventImpact)>,
    ) -> ScrollImpact {
        self.apply_scroll_impacts_with(targets, |_, _| {})
    }

    fn apply_scroll_impacts_with(
        &mut self,
        targets: impl IntoIterator<Item = (usize, u16, EventImpact)>,
        after_direct_events: impl FnOnce(&mut Self, &ScrollImpact),
    ) -> ScrollImpact {
        let rebirth_before = self.champion_rebirth_count();
        let (mut damage, champion_deaths, summary) =
            self.apply_event_impacts(targets, after_direct_events);
        if champion_deaths != 0 {
            damage.merge(self.last_rites(champion_deaths));
        }
        self.settle_shibboleth(rebirth_before.saturating_sub(self.champion_rebirth_count()));
        self.respond_to_astral_damage(damage);
        summary
    }

    pub(super) fn execute_enemies(&mut self, targets: impl IntoIterator<Item = (usize, u16)>) {
        let mut iter = targets.into_iter().peekable();
        if iter.peek().is_some() {
            self.apply_scroll_impact(iter, EventImpact::Execute);
        }
    }

    // The original decrements the score even if the previous move was a free summon.
    fn refresh_skill(&mut self, actor: usize) {
        self.units[actor].used = false;
        self.actions -= 1;
    }

    pub(in crate::legend) fn can_cast_scroll(&self, id: &str) -> bool {
        self.outcome == Outcome::Ongoing
            && match id {
                "SPELL_SACRIFICE_1" | "SPELL_SMOKESCREEN" | "SPELL_COMMUNION"
                | "SPELL_SOUL_CLEAVE" | "SPELL_SMITE" | "SPELL_EUREKA" => {
                    self.living_champions() != 0
                }
                "SPELL_RECKONING" => self.living_soul().is_some() || self.open_tiles(),
                "SPELL_SALVO" => self.open_tiles(),
                "SPELL_ERUPTION" => self.blocked != 0,
                "SPELL_EQUINOX" | "SPELL_INNER_FIRE" => self.recent_living_mover().is_some(),
                "SPELL_TERRIFY" => self.units.iter().any(|u| u.health == 1),
                "SPELL_PROLIFERATE" => self.units[PARTY_SIZE..]
                    .iter()
                    .any(|u| u.health != 0 && u.job.is_minion()),
                "SPELL_CALL_TO_ARMS" => (0..PARTY_SIZE).any(|i| {
                    self.units[i].health != 0 && self.adjacent_units(i, true).next().is_some()
                }),
                "SPELL_REFLECTION" => (0..PARTY_SIZE).any(|i| {
                    self.units[i].health != 0
                        && (self.units[i].health != self.turn_start_health[i]
                            || self.summons.has_used_summon(i))
                }),
                "SPELL_BARRAGE" | "SPELL_EARTH_SPIKE" => self.units[PARTY_SIZE..].iter().any(|u| {
                    u.health != 0 && (id != "SPELL_EARTH_SPIKE" || u.job != Job::BombMinion)
                }),
                "SPELL_HUNT" | "SPELL_DEMOLISH" | "SPELL_INFERNO" => self.astral_targets(id) != 0,
                "SPELL_GUARD" => self.guard_targets() != 0,
                "SPELL_GUARD_2" | "SPELL_INTIMIDATE" | "SPELL_INTIMIDATE_2" | "SPELL_APPLAUSE"
                | "SPELL_PSYCHIC_WHIP" | "SPELL_FORESIGHT" => self.recent_living_mover().is_some(),
                "SPELL_EVOKE" | "SPELL_EVOKE_2" => {
                    self.living_soul().is_some()
                        || (self.blocked | self.occupancy()).count_ones() < TILE_COUNT as u32
                }
                "SPELL_EARTHQUAKE" | "SPELL_CHAOS_BOLT" | "SPELL_DOUBLE_SHOCK" => {
                    self.units[PARTY_SIZE..].iter().any(|unit| unit.health != 0)
                }
                "SPELL_FREEZE" => {
                    self.units[..PARTY_SIZE]
                        .iter()
                        .any(|unit| unit.health != 0 && !unit.used)
                        && self.astral_targets(id) != 0
                }
                "SPELL_CRYSTALLIZE" => self.units[..PARTY_SIZE]
                    .iter()
                    .any(|u| u.health != 0 && u.used),
                "SPELL_HEROIZE" => self
                    .recent_living_mover()
                    .is_some_and(|i| self.units[i].used),
                "SPELL_CALM" | "SPELL_RUSH" | "SPELL_LUNGE" | "SPELL_ENFLAME"
                | "SPELL_WHITE_WIND" | "SPELL_SHELTER" | "SPELL_SNEAK" | "SPELL_MIASMA"
                | "SPELL_DISTORTION" | "SPELL_AEGIS" | "SPELL_FINAL_DRAFT"
                | "SPELL_SECOND_DRAFT" | "SPELL_INSANITY" | "SPELL_PANACEA" | "SPELL_WHIRLWIND"
                | "SPELL_INSPIRE" | "SPELL_REGENERATE" | "SPELL_REGENERATE_2" => {
                    self.units[..PARTY_SIZE].iter().any(|unit| unit.health != 0)
                }
                "SPELL_REPULSE_2" => self.occupancy() & self.champion_neighbors() != 0,
                "SPELL_COUNT_FATES" | "SPELL_AGGREGATE" | "SPELL_AGGREGATE_2" | "SPELL_ECLIPSE" => {
                    true
                }
                "SPELL_DETONATE" | "SPELL_DETONATE_2" => {
                    self.bombs().take(2).count() == 2
                        || (self.blocked | self.occupancy()).count_ones() < TILE_COUNT as u32
                }
                "SPELL_CUBE" | "SPELL_CUBE_2" | "SPELL_SQUARE" | "SPELL_SQUARE_2" => {
                    self.health_parity_targets(id).next().is_some()
                }
                "SPELL_SHADOW_WAVE" => self.units[PARTY_SIZE..]
                    .iter()
                    .any(|u| u.health != 0 && u.job.is_minion()),
                "SPELL_RAZE" => self.raze_targets().next().is_some(),
                "SPELL_PURIFY" => self.adjacent_enemy_minions().next().is_some(),
                "SPELL_QUELL" => self.quell_targets().next().is_some(),
                "SPELL_CHALLENGE_1" | "SPELL_CHALLENGE_2" => self.astral_targets(id) != 0,
                "SPELL_AIM"
                | "SPELL_CONSUME"
                | "SPELL_CONSUME_2"
                | "SPELL_CHILL"
                | "SPELL_REPULSE"
                | "SPELL_LIGHTNING_BOLT"
                | "SPELL_LIGHTNING_BOLT_2"
                | "SPELL_FISSURE"
                | "SPELL_TRAP"
                | "SPELL_INCINERATE"
                | "SPELL_DEADEYE"
                | "SPELL_LIGHTNING_BLAST"
                | "SPELL_LIGHTNING_BLAST_2" => self.astral_targets(id) != 0,
                "SPELL_PENANCE" => {
                    self.units[..PARTY_SIZE].iter().any(|unit| unit.health != 0)
                        || self.astral_targets(id) != 0
                }
                _ => false,
            }
    }

    pub(in crate::legend) fn cast_scroll(&mut self, id: &'static str) -> ScrollRewards {
        self.last_scroll = Some(id);
        self.last_scroll_code = super::super::camp::scroll_code(id);
        let want_spell_cast = self.upgrades.wants(upgrades::EVT_SPELL_CAST);
        let mut health_before_buf = [0u16; 64];
        let health_before_len = if want_spell_cast {
            let n = self.units.len().min(health_before_buf.len());
            for (dst, u) in health_before_buf[..n].iter_mut().zip(&self.units[..n]) {
                *dst = u.health;
            }
            n
        } else {
            0
        };
        self.damage_cause = super::upgrades::DamageSource::Scroll(id);
        self.upgrade_heal_log.clear();
        let protect_before = self.upgrade_protect_mask();
        let debuffs_before = self.engine_debuff_mask();
        let mut reward_power = None;
        let mut fixed_scroll = None;
        let mut impact = ScrollImpact::default();
        match id {
            "SPELL_SACRIFICE_1" => {
                let living = self.living_champions();
                impact = self.apply_scroll_damage(BitIndexes(living.into()).map(|i| (i, 2)), false);
                self.extra_xp += 15 * living.count_ones();
            }
            "SPELL_RECKONING" => {
                self.channel_soul(3);
                if let Some(index) = self.living_soul() {
                    self.units[index].rebirth = true;
                    self.units[index].mark = (self.units[index].mark + 1).min(999);
                }
            }
            "SPELL_SMOKESCREEN" => {
                let adjacent = self.champion_neighbors() & self.blocked;
                self.destroy_obstacles(adjacent);
                for i in 0..PARTY_SIZE {
                    self.heal_living(i, if adjacent.count_ones() >= 3 { 2 } else { 1 });
                }
            }
            "SPELL_BARRAGE" => {
                for _ in 0..2 {
                    let targets = self.draw_enemies(3, 1);
                    impact.merge(self.apply_scroll_damage(targets, false));
                }
            }
            "SPELL_REFLECTION" => {
                for i in BitIndexes(self.living_champions().into()) {
                    self.units[i].health =
                        self.turn_start_health[i].min(self.units[i].max_health());
                    self.summons.refresh_summons(i);
                }
            }
            "SPELL_SALVO" => self.spawn_central_bombs((self.turn + 1) as usize),
            "SPELL_ERUPTION" => {
                self.destroy_obstacles(self.blocked);
                let templates = self.board.blocked.count_ones();
                if templates != 0 {
                    for tile in self.draw_central_tiles(4, 2, true) {
                        self.blocked |= 1 << tile;
                        if templates > 1 {
                            self.rng.bounded(templates);
                        }
                        // Obstacle drop animation draws a global random delay.
                        self.global_rng.randf_gt_half();
                    }
                }
                self.spawn_central_bombs_from(4, 2);
            }
            "SPELL_EARTH_SPIKE" => {
                let targets: Vec<_> = (PARTY_SIZE..self.units.len())
                    .filter(|&i| self.units[i].health != 0 && self.units[i].job != Job::BombMinion)
                    .map(|i| (i, 1))
                    .collect();
                impact = self.apply_scroll_damage(targets, false);
                self.spawn_central_bombs(2);
            }
            "SPELL_DEMOLISH" => {
                let target = self.draw_astral(self.astral_targets(id)).unwrap();
                impact = self.apply_scroll_damage([(target, 4)], false);
                let targets = self
                    .adjacent_units(target, true)
                    .filter(|&i| self.units[i].job.is_minion())
                    .map(|i| (i, 0))
                    .collect::<Vec<_>>();
                impact.merge(self.apply_scroll_impact(targets, EventImpact::Execute));
            }
            "SPELL_INFERNO" => {
                let hits = 1 + self.units[..PARTY_SIZE]
                    .iter()
                    .filter(|u| u.health <= 4)
                    .count();
                for _ in 0..hits {
                    let Some(target) = self.draw_astral(self.astral_targets(id)) else {
                        break;
                    };
                    impact.merge(self.apply_scroll_damage([(target, 3)], false));
                }
            }
            "SPELL_HUNT" => {
                let target = self.draw_astral(self.astral_targets(id)).unwrap();
                self.units[target].mark = (self.units[target].mark + 1).min(999);
            }
            "SPELL_INNER_FIRE" => {
                let i = self.recent_living_mover().unwrap();
                self.units[i].revenge = (self.units[i].revenge + 2).min(999);
                self.units[i].speed_up =
                    (self.units[i].speed_up + self.upgrade_template_gain(1)).min(999);
            }
            "SPELL_COMMUNION" => {
                let i = self.draw_lowest_champion();
                self.units[i].poison = true;
                let targets = self.adjacent_units(i, false).map(|i| (i, 2)).collect();
                impact = self.steal_from(i, targets);
            }
            "SPELL_EQUINOX" => {
                let i = self.recent_living_mover().unwrap();
                let targets = self.astral_targets(id);
                let amount = if targets.count_ones() == 1 { 4 } else { 1 };
                let targets = (PARTY_SIZE..self.units.len())
                    .filter(|&i| {
                        self.units[i].health != 0 && targets & (1 << self.units[i].tile) != 0
                    })
                    .map(|i| (i, amount))
                    .collect();
                impact = self.steal_from(i, targets);
            }
            "SPELL_CALL_TO_ARMS" => {
                let mut actors: Vec<_> = BitIndexes(self.living_champions().into())
                    .filter(|&i| self.adjacent_units(i, true).next().is_some())
                    .collect();
                actors.sort_by_key(|&i| self.units[i].health);
                let mut order = Vec::new();
                while let Some(&i) = actors.first() {
                    let count = actors
                        .iter()
                        .take_while(|&&j| self.units[i].health == self.units[j].health)
                        .count();
                    order.push(actors.remove(self.rng.next() as usize % count));
                }
                for i in order {
                    let targets = self.adjacent_units(i, true).map(|i| (i, 1)).collect();
                    impact.merge(self.steal_from(i, targets));
                }
            }
            "SPELL_SOUL_CLEAVE" => {
                let target = self.draw_astral(self.astral_targets(id));
                let living = self.living_champions();
                let primary = target
                    .into_iter()
                    .map(|i| (i, 7, EventImpact::Damage { piercing: true }));
                let friendly = BitIndexes(living.into())
                    .map(|i| (i, 2, EventImpact::Damage { piercing: false }));
                impact = self.apply_scroll_impacts(primary.chain(friendly));
            }
            "SPELL_TERRIFY" => {
                let targets: Vec<_> = self
                    .units
                    .iter()
                    .enumerate()
                    .filter(|(_, u)| u.health == 1)
                    .map(|(i, _)| (i, 0))
                    .collect();
                let amount = targets.len() as u16;
                impact = self.apply_scroll_impact(targets, EventImpact::Execute);
                let targets: Vec<_> = (PARTY_SIZE..self.units.len())
                    .filter(|&i| self.units[i].job.is_astral() && self.units[i].health != 0)
                    .map(|i| (i, amount))
                    .collect();
                impact.merge(self.apply_scroll_damage(targets, true));
            }
            "SPELL_PROLIFERATE" => {
                let mut minions: Vec<_> = (PARTY_SIZE..self.units.len())
                    .filter(|&i| self.units[i].job.is_minion() && self.units[i].health != 0)
                    .collect();
                let count = minions.len().min((self.turn + 1) as usize);
                let targets: Vec<_> = (0..count)
                    .map(|_| {
                        let i = self.rng.next() as usize % minions.len();
                        (minions.remove(i), 0)
                    })
                    .collect();
                impact = self.apply_scroll_impact(targets, EventImpact::Execute);
            }
            "SPELL_SMITE" => {
                for _ in 0..2 {
                    let targets = (PARTY_SIZE..self.units.len()).map(|i| (i, 1));
                    let hit = self.apply_scroll_damage(targets, false);
                    let killed = hit.direct_deaths != 0;
                    impact.merge(hit);
                    for i in 0..PARTY_SIZE {
                        self.heal_living(i, 1);
                    }
                    if !killed {
                        break;
                    }
                }
            }
            "SPELL_EUREKA" => {} // Inventory dispatch handles draws and child casts.
            "SPELL_CUBE" | "SPELL_CUBE_2" | "SPELL_SQUARE" | "SPELL_SQUARE_2" => {
                let amount = if matches!(id, "SPELL_CUBE" | "SPELL_CUBE_2") {
                    3
                } else {
                    2
                };
                let targets: Vec<_> = self
                    .health_parity_targets(id)
                    .map(|i| (i, amount))
                    .collect();
                impact = self.apply_scroll_damage(targets, false);
                if id == "SPELL_SQUARE_2" {
                    fixed_scroll = Some("SPELL_CUBE_2");
                }
            }
            "SPELL_MIASMA" | "SPELL_SHADOW_WAVE" | "SPELL_WHITE_WIND" => {
                let targets: Vec<_> = self
                    .units
                    .iter()
                    .enumerate()
                    .filter(|(i, unit)| {
                        unit.health != 0
                            && match id {
                                "SPELL_MIASMA" => true,
                                "SPELL_SHADOW_WAVE" => *i >= PARTY_SIZE && unit.job.is_minion(),
                                _ => unit.job.is_astral(),
                            }
                    })
                    .map(|(i, _)| (i, if id == "SPELL_MIASMA" { 2 } else { 1 }))
                    .collect();
                let white_wind = id == "SPELL_WHITE_WIND";
                impact = self.apply_scroll_damage(targets, white_wind);
                if white_wind {
                    let gain = self.upgrade_template_gain(1);
                    let changes: Vec<_> = self.units[..PARTY_SIZE]
                        .iter()
                        .enumerate()
                        .filter(|(_, unit)| unit.health != 0)
                        .map(|(index, _)| (index, Modifier::Haste, gain as i16))
                        .collect();
                    self.upgrade_add_modifier_batch(&changes, 1);
                }
            }
            "SPELL_RAZE" => {
                let targets: Vec<_> = self.raze_targets().map(|i| (i, 0)).collect();
                impact = self.apply_scroll_impact(targets, EventImpact::Execute);
            }
            "SPELL_SNEAK" | "SPELL_PANACEA" => {
                let target = self.draw_lowest_champion();
                let gain = self.upgrade_template_gain(1);
                if id == "SPELL_SNEAK" {
                    self.upgrade_add_modifier(target, Modifier::SpeedUp, gain as i16, 1);
                } else {
                    self.units[target].health = self.units[target].max_health();
                    self.upgrade_add_modifier(target, Modifier::Fatigue, 1, 1);
                }
            }
            "SPELL_AEGIS" => {
                let mut changes = Vec::new();
                for index in 0..PARTY_SIZE {
                    let unit = self.units[index];
                    if unit.health == 0 {
                        continue;
                    }
                    changes.push((index, Modifier::Protect, 1));
                    for (flag, modifier) in [
                        (unit.fatigue, Modifier::Fatigue),
                        (unit.curse, Modifier::Curse),
                        (unit.poison, Modifier::Poison),
                        (unit.confuse, Modifier::Confuse),
                    ] {
                        if flag {
                            changes.push((index, modifier, -1));
                        }
                    }
                    if unit.mark != 0 {
                        changes.push((index, Modifier::Mark, -(unit.mark as i16)));
                    }
                    if unit.damage_down != 0 {
                        changes.push((index, Modifier::DamageDown, -(unit.damage_down as i16)));
                    }
                }
                self.upgrade_add_modifier_batch(&changes, 1);
            }
            "SPELL_INSANITY" => {
                let gain = self.upgrade_template_gain(1);
                let mut changes = Vec::new();
                for index in 0..PARTY_SIZE {
                    let unit = self.units[index];
                    if unit.health == 0 {
                        continue;
                    }
                    changes.push((index, Modifier::SpeedUp, gain as i16));
                    if !unit.used {
                        changes.push((index, Modifier::Confuse, 1));
                    }
                }
                self.upgrade_add_modifier_batch(&changes, 1);
            }
            "SPELL_FINAL_DRAFT" | "SPELL_SECOND_DRAFT" => {
                let second = id == "SPELL_SECOND_DRAFT";
                let limit = if second { self.units.len() } else { PARTY_SIZE };
                let amount = if second { 4 } else { 2 };
                for unit in &mut self.units[..limit] {
                    if unit.health != 0 {
                        let restored = amount.min(unit.max_health().saturating_sub(unit.health));
                        unit.health += restored;
                        if second {
                            self.extra_xp += u32::from(restored);
                        }
                    }
                }
                if !second {
                    reward_power = Some(1);
                }
            }
            "SPELL_FREEZE" => {
                let amount = self.units[..PARTY_SIZE]
                    .iter()
                    .filter(|u| u.health != 0 && !u.used)
                    .count() as u16;
                let targets: Vec<_> = self
                    .units
                    .iter()
                    .enumerate()
                    .filter(|(_, u)| u.health != 0 && u.job.is_astral())
                    .map(|(i, _)| (i, amount))
                    .collect();
                impact = self.apply_scroll_damage(targets, true);
                self.extra_xp += 15 * impact.direct_deaths as u32;
            }
            "SPELL_DISTORTION" => {
                let targets: Vec<_> = self
                    .units
                    .iter()
                    .enumerate()
                    .filter(|(_, u)| u.health != 0)
                    .map(|(i, _)| (i, 2, EventImpact::Damage { piercing: false }))
                    .collect();
                // The cast heals for its own deaths before the minion aggregate responds.
                impact = self.apply_scroll_impacts_with(targets, |battle, direct| {
                    for i in 0..PARTY_SIZE {
                        battle.heal_living(i, direct.direct_deaths as u16);
                    }
                });
            }
            "SPELL_CHAOS_BOLT" | "SPELL_DOUBLE_SHOCK" => {
                let (count, amount) = if id == "SPELL_CHAOS_BOLT" {
                    (3, 1)
                } else {
                    (2, 2)
                };
                let targets = self.draw_enemies(count, amount);
                impact = self.apply_scroll_damage(targets, false);
            }
            "SPELL_TRAP" | "SPELL_INCINERATE" => {
                let target = self.draw_astral(self.astral_targets(id)).unwrap();
                let amount = if id == "SPELL_TRAP" { 4 } else { 7 };
                impact = self.apply_scroll_damage([(target, amount)], false);
            }
            "SPELL_DEADEYE" => {
                let target = self.draw_astral(self.astral_targets(id)).unwrap();
                let amount = (self.turn + 1).min(999) as u16;
                self.units[target].mark = (self.units[target].mark + amount).min(999);
            }
            "SPELL_LIGHTNING_BLAST" | "SPELL_LIGHTNING_BLAST_2" => {
                let neighbors = if id == "SPELL_LIGHTNING_BLAST_2" {
                    self.champion_neighbors()
                } else {
                    self.occupancy()
                };
                let targets: Vec<_> = self
                    .units
                    .iter()
                    .enumerate()
                    .filter_map(|(index, unit)| {
                        if unit.health == 0 || !unit.job.is_astral() {
                            return None;
                        }
                        let tile = usize::from(unit.tile);
                        let adjacent = if id == "SPELL_LIGHTNING_BLAST_2" {
                            neighbors & (1 << tile) != 0
                        } else {
                            neighbors & self.board.neighbors[tile] != 0
                        };
                        Some((index, if adjacent { 2 } else { 4 }))
                    })
                    .collect();
                impact = self.apply_scroll_damage(targets, false);
            }
            "SPELL_SHELTER" => {
                let enemies = self.units[PARTY_SIZE..]
                    .iter()
                    .filter(|u| u.health != 0)
                    .fold(0, |tiles, u| tiles | (1 << u.tile));
                for unit in &mut self.units[..PARTY_SIZE] {
                    if unit.health != 0 {
                        unit.health = unit.health.saturating_add(2).min(unit.max_health());
                        if enemies & self.board.neighbors[usize::from(unit.tile)] == 0 {
                            self.extra_xp += 15;
                        }
                    }
                }
            }
            "SPELL_CALM" => {
                for unit in &mut self.units[..PARTY_SIZE] {
                    if unit.health == 0 {
                        continue;
                    }
                    let had_debuff = unit.fatigue
                        || unit.curse
                        || unit.poison
                        || unit.confuse
                        || unit.mark != 0
                        || unit.damage_down != 0;
                    if had_debuff {
                        unit.fatigue = false;
                        unit.curse = false;
                        unit.poison = false;
                        unit.confuse = false;
                        unit.mark = 0;
                        unit.damage_down = 0;
                    } else {
                        self.extra_xp += 8;
                    }
                }
            }
            "SPELL_CHALLENGE_1" => {
                let index = self.draw_astral(self.astral_targets(id)).unwrap();
                self.units[index].protect = true;
                self.extra_xp += 25;
            }
            "SPELL_CHALLENGE_2" => {
                for unit in &mut self.units[PARTY_SIZE..] {
                    if unit.health != 0 && unit.job.is_astral() && !unit.protect {
                        unit.protect = true;
                        self.extra_xp += 40;
                    }
                }
            }
            "SPELL_QUELL" => {
                let targets: Vec<_> = self.quell_targets().map(|i| (i, 0)).collect();
                impact = self.apply_scroll_impact(targets, EventImpact::Execute);
            }
            "SPELL_COUNT_FATES" => {
                self.extra_xp +=
                    3 * self.units.iter().filter(|unit| unit.health != 0).count() as u32;
            }
            "SPELL_DETONATE" | "SPELL_DETONATE_2" => {
                let bombs: Vec<_> = self.bombs().map(|i| (i, 0)).collect();
                if bombs.len() >= 2 {
                    impact = self.apply_scroll_impact(bombs, EventImpact::Execute);
                } else {
                    self.spawn_central_bombs(if id == "SPELL_DETONATE_2" { 2 } else { 1 });
                }
            }
            "SPELL_AGGREGATE" | "SPELL_AGGREGATE_2" => {
                let targets = (0..self.units.len()).map(|i| (i, 1));
                impact = self.apply_scroll_impact(targets, EventImpact::Damage { piercing: false });
                reward_power = Some(if id == "SPELL_AGGREGATE_2" && impact.direct_deaths >= 2 {
                    3
                } else {
                    1
                });
            }
            "SPELL_AIM" => {
                for unit in &mut self.units[PARTY_SIZE..] {
                    if unit.health != 0 && unit.job.is_astral() {
                        unit.mark = (unit.mark + 1).min(999);
                    }
                }
            }
            "SPELL_CONSUME" => {
                let target = self.draw_astral(self.astral_targets(id)).unwrap();
                impact = self.apply_scroll_impact([(target, 0)], EventImpact::Execute);
            }
            "SPELL_CONSUME_2" => {
                let tiles = self.astral_targets(id);
                let targets: Vec<_> = (PARTY_SIZE..self.units.len())
                    .filter(|&i| {
                        self.units[i].health != 0 && tiles & (1 << self.units[i].tile) != 0
                    })
                    .map(|i| (i, 0))
                    .collect();
                let amount = targets.len() as u16;
                impact = self.apply_scroll_impact(targets, EventImpact::Execute);
                for unit in &mut self.units[..PARTY_SIZE] {
                    if unit.health != 0 {
                        unit.health = (unit.health + amount).min(unit.max_health());
                    }
                }
            }
            "SPELL_PURIFY" => {
                let targets: Vec<_> = self.adjacent_enemy_minions().map(|i| (i, 0)).collect();
                impact = self.apply_scroll_impact(targets, EventImpact::Execute);
            }
            "SPELL_GUARD" => {
                let ties = self.guard_targets();
                // The original uses a raw draw even when there is just one candidate.
                let choice = self.rng.next() % ties.count_ones();
                let target = BitIndexes(ties).nth(choice as usize).unwrap();
                self.units[target].protect = true;
            }
            "SPELL_INTIMIDATE" | "SPELL_INTIMIDATE_2" => {
                let actor = self.recent_living_mover().unwrap();
                self.rng.next(); // Original random targeting draws for the single candidate too.
                let bonus = id == "SPELL_INTIMIDATE_2"
                    && self.units[PARTY_SIZE..]
                        .iter()
                        .any(|unit| unit.job.is_astral() && unit.health == 0);
                self.units[actor].revenge =
                    (self.units[actor].revenge + 3 + 2 * u16::from(bonus)).min(999);
            }
            "SPELL_ENFLAME" => {
                for unit in &mut self.units[..PARTY_SIZE] {
                    if unit.health != 0 {
                        unit.revenge = (unit.revenge + 2).min(999);
                    }
                }
            }
            "SPELL_EVOKE" | "SPELL_EVOKE_2" => {
                let upgraded = id == "SPELL_EVOKE_2";
                self.channel_soul(if upgraded { 3 } else { 2 });
                if upgraded && let Some(target) = self.living_soul() {
                    impact = self.apply_scroll_damage([(target, 1)], false);
                }
            }
            "SPELL_ECLIPSE" => {
                let mut astrals = 0;
                for unit in &self.units[PARTY_SIZE..] {
                    if unit.health != 0 && unit.job.is_astral() {
                        astrals |= 1 << unit.tile;
                    }
                }
                let targets: Vec<_> = self
                    .units
                    .iter()
                    .enumerate()
                    .skip(PARTY_SIZE)
                    .filter(|(_, unit)| unit.health != 0)
                    .map(|(index, unit)| {
                        let nearby = astrals & self.board.neighbors[usize::from(unit.tile)];
                        let hits = nearby.count_ones() as u16 + u16::from(unit.job.is_astral());
                        (index, hits * 2)
                    })
                    .filter(|&(_, amount)| amount != 0)
                    .collect();
                impact = self.apply_scroll_damage(targets, false);
            }
            "SPELL_EARTHQUAKE" => {
                let targets: Vec<_> = (PARTY_SIZE..self.units.len())
                    .filter(|&i| self.units[i].health != 0)
                    .map(|i| (i, 1))
                    .collect();
                impact = self.apply_scroll_damage(targets, false);
            }
            "SPELL_GUARD_2" => {
                let actor = self.recent_living_mover().unwrap();
                let neighbors = self.board.neighbors[usize::from(self.units[actor].tile)];
                let mut changes = vec![(actor, Modifier::Protect, 1)];
                for index in 0..PARTY_SIZE {
                    if index != actor
                        && self.units[index].health != 0
                        && neighbors & (1 << self.units[index].tile) != 0
                    {
                        changes.push((index, Modifier::Protect, 1));
                    }
                }
                self.upgrade_add_modifier_batch(&changes, 1);
            }
            "SPELL_HEROIZE" => {
                self.refresh_skill(self.recent_living_mover().unwrap());
            }
            "SPELL_APPLAUSE" => {
                let actor = self.recent_living_mover().unwrap();
                let gain = self.upgrade_template_gain(2);
                self.upgrade_add_modifier(actor, Modifier::SpeedUp, gain as i16, 1);
                let unit = &self.units[actor];
                if unit.health <= 4 && unit.used {
                    self.refresh_skill(actor);
                }
            }
            "SPELL_PSYCHIC_WHIP" => {
                let actor = self.recent_living_mover().unwrap();
                impact = self.apply_scroll_damage([(actor, 3)], false);
                if self.units[actor].health != 0 {
                    self.refresh_skill(actor);
                }
            }
            "SPELL_FORESIGHT" => {
                let actor = self.recent_living_mover().unwrap();
                self.units[actor].fatigue = true;
                self.units[actor].confuse = true;
                self.refresh_skill(actor);
            }
            "SPELL_CRYSTALLIZE" => {
                for actor in 0..PARTY_SIZE {
                    if self.units[actor].health != 0 && self.units[actor].used {
                        self.units[actor].health = 1;
                        self.refresh_skill(actor);
                    }
                }
            }
            "SPELL_REGENERATE" | "SPELL_REGENERATE_2" => {
                // Both templates start at one. The second scales the heal from turn two.
                let amount = self.turn.min(u32::from(u16::MAX)) as u16;
                for unit in self.units[..PARTY_SIZE]
                    .iter_mut()
                    .filter(|u| u.health != 0)
                {
                    unit.health = unit.health.saturating_add(amount).min(unit.max_health());
                }
                if id == "SPELL_REGENERATE_2" {
                    let targets: Vec<_> = (PARTY_SIZE..self.units.len())
                        .filter(|&i| self.units[i].health != 0 && self.units[i].job.is_astral())
                        .map(|i| (i, amount))
                        .collect();
                    impact = self.apply_scroll_damage(targets, false);
                }
            }
            "SPELL_INSPIRE" => {
                let gain = self.upgrade_template_gain(1);
                let mut changes = Vec::new();
                for index in 0..PARTY_SIZE {
                    let unit = self.units[index];
                    if unit.health == 0 {
                        continue;
                    }
                    if unit.used {
                        changes.push((index, Modifier::Protect, 1));
                    } else {
                        changes.push((index, Modifier::Haste, gain as i16));
                    }
                }
                self.upgrade_add_modifier_batch(&changes, 1);
            }
            "SPELL_FISSURE" => {
                let tiles = self.astral_targets(id);
                let targets: Vec<_> = (PARTY_SIZE..self.units.len())
                    .filter_map(|i| {
                        let unit = self.units[i];
                        (unit.health != 0 && tiles & (1 << unit.tile) != 0).then(|| {
                            let bonus = u16::from(unit.health <= unit.max_health() / 2);
                            (i, 2 + bonus)
                        })
                    })
                    .collect();
                impact = self.apply_scroll_damage(targets, false);
            }
            "SPELL_RUSH" | "SPELL_LUNGE" | "SPELL_WHIRLWIND" => {
                let lunge = id == "SPELL_LUNGE";
                let speed_up = u16::from(id == "SPELL_WHIRLWIND");
                let haste_gain = self.upgrade_template_gain(if lunge { 2 } else { 1 });
                let speed_gain = self.upgrade_template_gain(speed_up);
                let mut changes = Vec::new();
                for index in 0..PARTY_SIZE {
                    if self.units[index].health == 0 {
                        continue;
                    }
                    self.units[index].lunge |= lunge;
                    changes.push((index, Modifier::Haste, haste_gain as i16));
                    if speed_gain != 0 {
                        changes.push((index, Modifier::SpeedUp, speed_gain as i16));
                    }
                }
                self.upgrade_add_modifier_batch(&changes, 1);
            }
            "SPELL_CHILL" | "SPELL_LIGHTNING_BOLT" | "SPELL_LIGHTNING_BOLT_2" => {
                let piercing = id == "SPELL_CHILL";
                let target = self.draw_astral(self.astral_targets(id)).unwrap();
                impact =
                    self.apply_scroll_damage([(target, if piercing { 2 } else { 3 })], piercing);
            }
            "SPELL_PENANCE" => {
                let low = self.units[..PARTY_SIZE]
                    .iter()
                    .filter(|unit| unit.health != 0)
                    .map(|unit| unit.health)
                    .min()
                    .unwrap();
                let ties = self.units[..PARTY_SIZE]
                    .iter()
                    .enumerate()
                    .fold(0, |mask, (i, unit)| {
                        mask | (u32::from(unit.health == low) << i)
                    });
                let choice = self.rng.next() % ties.count_ones();
                let champion = BitIndexes(ties).nth(choice as usize).unwrap();
                let astral = self.draw_astral(self.astral_targets(id));
                impact = self.apply_scroll_damage(
                    [(champion, 1)].into_iter().chain(astral.map(|i| (i, 3))),
                    false,
                );
            }
            "SPELL_REPULSE" | "SPELL_REPULSE_2" => {
                let upgraded = id == "SPELL_REPULSE_2";
                let (first, tiles, amount) = if upgraded {
                    (0, self.champion_neighbors(), 3)
                } else {
                    (PARTY_SIZE, self.astral_targets(id), 2)
                };
                let targets: Vec<_> = (first..self.units.len())
                    .filter(|&i| {
                        self.units[i].health != 0 && tiles & (1 << self.units[i].tile) != 0
                    })
                    .map(|i| (i, amount))
                    .collect();
                impact = self.apply_scroll_damage(targets, false);
            }
            _ => unreachable!("validated scroll"),
        }
        let flow =
            if self.passives.flow && self.units[1].health != 0 && self.outcome != Outcome::Defeat {
                impact.astral_deaths
            } else {
                0
            };
        let captain_damage =
            self.react_to_captain_action(impact.dealt_damage, impact.minion_deaths);
        self.respond_to_astral_damage(captain_damage);
        self.emit_protect_changes(protect_before);
        self.emit_engine_modifier_changes(debuffs_before);
        if self.outcome == Outcome::Ongoing {
            self.apply_basilisk_poison();
            if want_spell_cast {
                let damaged: Vec<usize> = (0..health_before_len)
                    .filter(|&index| self.units[index].health < health_before_buf[index])
                    .collect();
                let astral_hits = damaged
                    .iter()
                    .filter(|&&index| self.units[index].job.is_astral())
                    .count() as u16;
                let empty_scroll_slot = self.scroll_space_available();
                upgrades::dispatch(
                    self,
                    &upgrades::UpgradeEvent::SpellCast {
                        spell: id,
                        power: super::super::camp::scroll_power_static(id),
                        dealt_damage: impact.dealt_damage,
                        deaths: impact.direct_deaths as u16,
                        damaged,
                        astral_hits,
                        empty_scroll_slot,
                    },
                );
            }
            if self.upgrades.wants(upgrades::EVT_HEAL_BATCH) && !self.upgrade_heal_log.is_empty() {
                let heals = std::mem::take(&mut self.upgrade_heal_log);
                upgrades::dispatch(self, &upgrades::UpgradeEvent::HealBatch { heals });
            } else {
                self.upgrade_heal_log.clear();
            }
            self.check_outcome();
        }
        ScrollRewards {
            power: reward_power,
            fixed_scroll,
            flow,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::legend::{LEGEND_CAST_SCROLL, LegendSetup};
    use crate::rng::Pcg32;
    use serde_json::{Value, json};

    #[test]
    fn guard_two_heroize_lunge_and_rush_match_the_original() {
        replay_fixture(
            include_str!("../../../tests/legend-scroll-effects-oracle.json"),
            [
                "SPELL_GUARD_2",
                "SPELL_HEROIZE",
                "SPELL_LUNGE",
                "SPELL_RUSH",
            ],
            false,
        );
    }

    #[test]
    fn damage_scrolls_match_the_original() {
        replay_fixture(
            include_str!("../../../tests/legend-damage-scroll-oracle.json"),
            [
                "SPELL_PENANCE",
                "SPELL_CHILL",
                "SPELL_REPULSE",
                "SPELL_LIGHTNING_BOLT",
            ],
            false,
        );
    }

    #[test]
    fn channel_and_revenge_scrolls_match_the_original() {
        for (source, intimidate, evoke) in [
            (
                include_str!("../../../tests/legend-channel-scroll-oracle.json"),
                "SPELL_INTIMIDATE",
                "SPELL_EVOKE",
            ),
            (
                include_str!("../../../tests/legend-upgraded-scroll-oracle.json"),
                "SPELL_INTIMIDATE_2",
                "SPELL_EVOKE_2",
            ),
        ] {
            replay_fixture(
                source,
                [intimidate, evoke, "SPELL_ENFLAME", "SPELL_EARTHQUAKE"],
                false,
            );
        }
    }

    #[test]
    fn tempo_scrolls_match_the_original() {
        replay_fixture(
            include_str!("../../../tests/legend-tempo-scroll-oracle.json"),
            [
                "SPELL_APPLAUSE",
                "SPELL_WHIRLWIND",
                "SPELL_FISSURE",
                "SPELL_INSPIRE",
            ],
            false,
        );
    }

    #[test]
    fn psychic_whip_after_a_free_summon_can_make_action_count_negative() {
        replay_fixture(
            include_str!("../../../tests/legend-whip-scroll-oracle.json"),
            ["SPELL_PSYCHIC_WHIP", "SPELL_PENANCE", "SPELL_RUSH", ""],
            true,
        );
    }

    #[test]
    fn regeneration_and_oracle_scrolls_match_the_original() {
        replay_fixture(
            include_str!("../../../tests/legend-recovery-scroll-oracle.json"),
            [
                "SPELL_REGENERATE",
                "SPELL_REGENERATE_2",
                "SPELL_FORESIGHT",
                "SPELL_CRYSTALLIZE",
            ],
            false,
        );
    }

    #[test]
    fn upgraded_targeting_matches_original_for_enemy_and_friendly_targets() {
        for source in [
            include_str!("../../../tests/legend-upgraded-target-1-oracle.json"),
            include_str!("../../../tests/legend-upgraded-target-2-oracle.json"),
        ] {
            replay_fixture(
                source,
                [
                    "SPELL_REPULSE_2",
                    "SPELL_LIGHTNING_BOLT_2",
                    "SPELL_REPULSE",
                    "SPELL_LIGHTNING_BOLT",
                ],
                false,
            );
        }
    }

    #[test]
    fn execution_and_mark_scrolls_match_the_original() {
        for source in [
            include_str!("../../../tests/legend-execution-execute-oracle.json"),
            include_str!("../../../tests/legend-execution-mark-oracle.json"),
            include_str!("../../../tests/legend-execution-consume-all-oracle.json"),
        ] {
            replay_fixture(
                source,
                [
                    "SPELL_CONSUME",
                    "SPELL_CONSUME_2",
                    "SPELL_PURIFY",
                    "SPELL_AIM",
                ],
                false,
            );
        }
    }

    #[test]
    fn aggregate_scrolls_award_inventory_items_at_the_original_tier() {
        for source in [
            include_str!("../../../tests/legend-aggregate-tier1-oracle.json"),
            include_str!("../../../tests/legend-aggregate-tier3-oracle.json"),
        ] {
            replay_fixture(
                source,
                [
                    "SPELL_AGGREGATE",
                    "SPELL_AGGREGATE_2",
                    "SPELL_GUARD",
                    "SPELL_RUSH",
                ],
                false,
            );
        }
    }

    #[test]
    fn detonate_scrolls_spawn_and_execute_bombs_like_the_original() {
        replay_fixture(
            include_str!("../../../tests/legend-detonate-oracle.json"),
            [
                "SPELL_DETONATE",
                "SPELL_DETONATE_2",
                "SPELL_DETONATE",
                "SPELL_DETONATE_2",
            ],
            false,
        );
    }

    #[test]
    fn calm_and_count_fates_match_original_extra_xp() {
        replay_fixture(
            include_str!("../../../tests/legend-extra-xp-scroll-oracle.json"),
            [
                "SPELL_CALM",
                "SPELL_COUNT_FATES",
                "SPELL_GUARD",
                "SPELL_CALM",
            ],
            false,
        );
    }

    #[test]
    fn board_scrolls_match_original_including_inventory_replacement() {
        for trace in include_str!("../../../tests/legend-board-scroll-oracle.jsonl").lines() {
            let oracle: Value = serde_json::from_str(trace).unwrap();
            let slots = match oracle["case"].as_str().unwrap() {
                "parity-basic" | "parity-upgraded" | "parity-full" => [
                    "SPELL_CUBE",
                    "SPELL_CUBE_2",
                    "SPELL_SQUARE",
                    "SPELL_SQUARE_2",
                ],
                "raze-sequence" => ["SPELL_RAZE", "SPELL_SHADOW_WAVE", "SPELL_RUSH", ""],
                "field-sequence" => [
                    "SPELL_SNEAK",
                    "SPELL_SHELTER",
                    "SPELL_MIASMA",
                    "SPELL_WHITE_WIND",
                ],
                "mending" => [
                    "SPELL_SECOND_DRAFT",
                    "SPELL_FINAL_DRAFT",
                    "SPELL_INSANITY",
                    "SPELL_AEGIS",
                ],
                "frost" => [
                    "SPELL_FREEZE",
                    "SPELL_DISTORTION",
                    "SPELL_TRAP",
                    "SPELL_PANACEA",
                ],
                "target" => [
                    "SPELL_DEADEYE",
                    "SPELL_INCINERATE",
                    "SPELL_CHAOS_BOLT",
                    "SPELL_DOUBLE_SHOCK",
                ],
                "shock" => [
                    "SPELL_LIGHTNING_BLAST",
                    "SPELL_LIGHTNING_BLAST_2",
                    "SPELL_RUSH",
                    "",
                ],
                _ => panic!("unknown board scroll fixture"),
            };
            replay_fixture(trace, slots, false);
        }
    }

    #[test]
    fn chained_casts_update_last_scroll_to_the_last_child() {
        for line in
            include_str!("../../../tests/legend-cast-chain-last-scroll-oracle.jsonl").lines()
        {
            let record: Value = serde_json::from_str(line).unwrap();
            let case = record["case"].as_str().unwrap().to_owned();
            let slots: [&'static str; 4] = match case.as_str() {
                "cast_chain" => [
                    "SPELL_INNER_FIRE",
                    "SPELL_INNER_FIRE",
                    "SPELL_HUNT",
                    "SPELL_HUNT",
                ],
                "draw_chain" => ["SPELL_EUREKA", "SPELL_GUARD", "SPELL_RUSH", ""],
                other => panic!("unknown cast chain fixture {other}"),
            };
            let seed = 42;
            let mut battle = LegendBattle::from_setup_with_roster(
                LegendSetup::from_seed(seed).encounter(0, 0).unwrap(),
                Pcg32::new(seed),
                Pcg32::new(seed),
                ["BASTION_JOB", "ACOLYTE_JOB", "GLADIATOR_JOB"],
            )
            .unwrap();
            let mut party = crate::legend::LegendParty::new(
                seed,
                ["BASTION_JOB", "ACOLYTE_JOB", "GLADIATOR_JOB"],
                2,
                true,
            )
            .unwrap();
            party.set_scrolls_for_fixture(slots.map(|id| (!id.is_empty()).then_some(id)));
            for step in record["casts"].as_array().unwrap() {
                let action = step[0].as_u64().unwrap() as u16;
                if let Some(slot) = action.checked_sub(LEGEND_CAST_SCROLL) {
                    party.cast_battle_scroll(&mut battle, usize::from(slot));
                } else {
                    battle.step(action).unwrap();
                }
                let last = step[2].as_str().unwrap();
                let expected = match last {
                    "" => 0,
                    "SPELL_EUREKA" => crate::legend::camp::scroll_code("SPELL_EUREKA"),
                    "SPELL_INSPIRE" => crate::legend::camp::scroll_code("SPELL_INSPIRE"),
                    "SPELL_INNER_FIRE" => crate::legend::camp::scroll_code("SPELL_INNER_FIRE"),
                    "SPELL_HUNT" => crate::legend::camp::scroll_code("SPELL_HUNT"),
                    other => panic!("unexpected cast {other}"),
                };
                assert_eq!(
                    battle.last_scroll_code(),
                    expected,
                    "{case} action {action}: last scroll must be the last child cast ({last})"
                );
            }
        }
    }

    #[test]
    fn remaining_scrolls_match_original() {
        for trace in include_str!("../../../tests/legend-extra-scroll-oracle.jsonl").lines() {
            let oracle: Value = serde_json::from_str(trace).unwrap();
            let slots = match oracle["case"].as_str().unwrap().split('-').next().unwrap() {
                "soul" => [
                    "SPELL_RECKONING",
                    "SPELL_SACRIFICE_1",
                    "SPELL_SMOKESCREEN",
                    "SPELL_BARRAGE",
                ],
                "bombs" => [
                    "SPELL_SALVO",
                    "SPELL_ERUPTION",
                    "SPELL_EARTH_SPIKE",
                    "SPELL_PROLIFERATE",
                ],
                "finishers" => [
                    "SPELL_TERRIFY",
                    "SPELL_DEMOLISH",
                    "SPELL_INFERNO",
                    "SPELL_SMITE",
                ],
                "drain" => [
                    "SPELL_COMMUNION",
                    "SPELL_EQUINOX",
                    "SPELL_CALL_TO_ARMS",
                    "SPELL_SOUL_CLEAVE",
                ],
                "mirror" => [
                    "SPELL_REFLECTION",
                    "SPELL_INNER_FIRE",
                    "SPELL_HUNT",
                    "SPELL_HUNT",
                ],
                "draw" => ["SPELL_EUREKA", "SPELL_GUARD", "SPELL_RUSH", ""],
                "cast_chain" => [
                    "SPELL_INNER_FIRE",
                    "SPELL_INNER_FIRE",
                    "SPELL_HUNT",
                    "SPELL_HUNT",
                ],
                "challenge2" => ["SPELL_CHALLENGE_2", "SPELL_MIASMA", "SPELL_RUSH", ""],
                "bomb_sweep" => ["SPELL_ERUPTION", "SPELL_FREEZE", "SPELL_DISTORTION", ""],
                case => panic!("unknown extra scroll fixture {case}"),
            };
            replay_fixture(trace, slots, false);
        }
    }

    fn replay_fixture(source: &str, scroll_ids: [&'static str; 4], sacred_flame: bool) {
        let oracle: Value = serde_json::from_str(source).unwrap();
        let seed = 42;
        let mut battle = LegendBattle::from_setup_with_roster(
            LegendSetup::from_seed(seed).encounter(0, 0).unwrap(),
            Pcg32::new(seed),
            Pcg32::new(seed),
            ["BASTION_JOB", "ACOLYTE_JOB", "GLADIATOR_JOB"],
        )
        .unwrap();
        if sacred_flame {
            battle.summons.equipped[8] = Some(super::super::summon::ShiftSkill::SacredFlame);
        }
        if oracle.get("mark").is_some() && oracle.get("case").is_none() {
            battle.passives.war_cry = true;
            battle.units[1].health -= 3;
            battle.units[3].health = 2;
            battle.units[4].health = 3;
            battle.units[4].protect = true;
        }
        if oracle.get("extra_xp").is_some() && oracle.get("case").is_none() {
            battle.units[0].fatigue = true;
            battle.units[0].protect = true;
            battle.units[1].confuse = true;
            battle.units[1].poison = true;
        }
        match oracle["case"].as_str() {
            Some(case) if case.starts_with("finishers") => {
                battle.passives.war_cry = true;
                battle.units[0].health = 4;
                battle.units[1].health = 3;
                battle.units[3].health = 1;
            }
            Some("drain") => {
                battle.units[1].health = 4;
                battle.passives.war_cry = true;
            }
            Some("mirror") => {
                battle.units[0].health = 7;
                battle.summons.equipped[0] = Some(super::super::summon::ShiftSkill::Glide);
            }
            Some("mending") => {
                battle.units[0].health -= 3;
                battle.units[1].health -= 5;
                battle.units[3].health -= 1;
                battle.units[0].poison = true;
            }
            Some("frost") => {
                battle.passives.war_cry = true;
                battle.units[0].health = 6;
                battle.units[3].health = 3;
                battle.units[3].protect = true;
            }
            Some("target") => {
                battle.passives.war_cry = true;
                battle.units[3].health = 5;
            }
            _ => {}
        }
        let mut party = crate::legend::LegendParty::new(
            seed,
            ["BASTION_JOB", "ACOLYTE_JOB", "GLADIATOR_JOB"],
            2,
            true,
        )
        .unwrap();
        party.set_scrolls_for_fixture(scroll_ids.map(|id| (!id.is_empty()).then_some(id)));
        for ((frame, scroll), detail) in oracle["frame"]
            .as_array()
            .unwrap()
            .iter()
            .zip(oracle["scroll"].as_array().unwrap())
            .zip(oracle["scroll_detail"].as_array().unwrap())
        {
            let index = format!("{} {}", oracle["case"], frame[1]);
            if let Some(action) = frame[3].as_u64() {
                let action = action as u16;
                let basic = battle.legal_actions();
                let legal = basic
                    .iter()
                    .chain(
                        party
                            .scrolls()
                            .iter()
                            .enumerate()
                            .filter_map(|(slot, spell)| {
                                spell
                                    .filter(|id| battle.can_cast_scroll(id))
                                    .map(|_| LEGEND_CAST_SCROLL + slot as u16)
                            }),
                    )
                    .chain(battle.summon_actions(basic));
                assert_eq!(json!(legal.collect::<Vec<_>>()), frame[2], "{index}");
                if action >= crate::legend::LEGEND_CAST_SUMMON {
                    battle.cast_summon(action).unwrap();
                } else if let Some(slot) = action.checked_sub(LEGEND_CAST_SCROLL) {
                    party.cast_battle_scroll(&mut battle, usize::from(slot));
                } else {
                    battle.step(action).unwrap();
                }
            }
            let champions = &battle.units[..PARTY_SIZE];
            let state = &frame[4];
            let positions = battle.units[..state[4].as_array().unwrap().len()]
                .iter()
                .map(|unit| {
                    let [x, y] = battle.board.coords[usize::from(unit.tile)];
                    json!([x, y, unit.health, u8::from(unit.used)])
                })
                .collect::<Vec<_>>();
            assert_eq!(json!(positions), state[4], "{index}");
            assert_eq!(json!(battle.turn), state[0], "{index}");
            assert_eq!(json!(battle.outcome() as u8), state[1], "{index}");
            assert_eq!(json!(battle.actions), state[2], "{index}");
            assert_eq!(json!(battle.overkill()), state[3], "{index}");
            assert_eq!(json!(battle.blocked), frame[6], "{index}");
            assert_eq!(json!(party.scrolls()), scroll[2], "{index}");
            let mut enemies = battle.units[positions.len()..]
                .iter()
                .filter(|u| u.health != 0)
                .map(|u| {
                    let row = if u.job == Job::SoulMinion {
                        json!([u.tile, u.health, u.job_id(), u.max_health()])
                    } else if u.job == Job::BombMinion {
                        json!([u.tile, u.health, u.job_id()])
                    } else if u.job.is_minion() {
                        json!([u.tile, u.health])
                    } else {
                        json!([u.tile, u.health, u.job_id()])
                    };
                    (u.tile, row)
                })
                .collect::<Vec<_>>();
            enemies.sort_unstable_by_key(|(tile, _)| *tile);
            assert_eq!(
                json!(enemies.into_iter().map(|(_, row)| row).collect::<Vec<_>>()),
                frame[5],
                "{index}"
            );
            if let Some(extra_xp) = oracle.get("extra_xp") {
                let expected = &extra_xp[(frame[1].as_i64().unwrap() + 1) as usize][1];
                assert_eq!(json!(battle.extra_xp), *expected, "XP at {index}");
            }
            if let Some(status) = oracle.get("status") {
                let expected = &status[(frame[1].as_i64().unwrap() + 1) as usize];
                let tracked = battle.units[..positions.len()]
                    .iter()
                    .map(|u| json!([u.revenge, u.poison, u.protect]))
                    .collect::<Vec<_>>();
                let soul = battle
                    .living_soul()
                    .map(|i| {
                        let u = battle.units[i];
                        vec![json!([u.mark, u.rebirth])]
                    })
                    .unwrap_or_default();
                assert_eq!(json!(tracked), expected[1], "status at {index}");
                assert_eq!(json!(soul), expected[2], "Soul status at {index}");
            }
            if let Some(speed) = oracle.get("speed") {
                let actual = champions
                    .iter()
                    .map(|unit| unit.speed_up)
                    .collect::<Vec<_>>();
                let expected = &speed[(frame[1].as_i64().unwrap() + 1) as usize][2];
                assert_eq!(json!(actual), *expected, "Speed at {index}");
            }
            if let Some(mark) = oracle.get("mark") {
                let actual = battle.units[..positions.len()]
                    .iter()
                    .map(|unit| unit.mark)
                    .collect::<Vec<_>>();
                let expected = &mark[(frame[1].as_i64().unwrap() + 1) as usize][1];
                assert_eq!(json!(actual), *expected, "Mark at {index}");
            }
            if let Some(confuse) = oracle.get("confuse") {
                let actual = champions
                    .iter()
                    .map(|unit| unit.confuse)
                    .collect::<Vec<_>>();
                let expected = &confuse[(frame[1].as_i64().unwrap() + 1) as usize][1];
                assert_eq!(json!(actual), *expected, "Confuse at {index}");
            }
            if let Some(revenge) = oracle.get("revenge") {
                let actual = battle.units[..positions.len()]
                    .iter()
                    .map(|u| u.revenge)
                    .collect::<Vec<_>>();
                let expected = &revenge[(frame[1].as_i64().unwrap() + 1) as usize][1];
                assert_eq!(json!(actual), *expected, "Revenge at {index}");
            }
            for (actual, expected) in [
                (
                    json!(champions.iter().map(|u| u.protect).collect::<Vec<_>>()),
                    &scroll[3],
                ),
                (
                    json!(champions.iter().map(|u| u.haste).collect::<Vec<_>>()),
                    &scroll[4],
                ),
                (
                    json!(champions.iter().map(|u| u.lunge).collect::<Vec<_>>()),
                    &detail[2],
                ),
                (
                    json!(champions.iter().map(|u| u.fatigue).collect::<Vec<_>>()),
                    &detail[3],
                ),
                (
                    json!(battle.living_move_order().next().unwrap_or(0)),
                    &detail[1],
                ),
            ] {
                assert_eq!(&actual, expected, "{index}");
            }
        }
    }
}
