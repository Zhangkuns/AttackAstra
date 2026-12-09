use super::passives::{P_FLOW, PassiveDamage};
use super::upgrades::{self, Modifier};
use super::{Job, LegendBattle, LegendUnit, PARTY_SIZE, add_cap};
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
        self.living_move_order().next().map(|s| s as usize - 1)
    }

    pub(super) fn resolve_lunge(&mut self, actor: usize) {
        for (i, u) in self.units[..PARTY_SIZE].iter_mut().enumerate() {
            if u.health != 0 && std::mem::take(&mut u.lunge) {
                u.haste = u.haste.saturating_sub(2);
                if i == actor {
                    u.fatigue = true;
                }
            }
        }
    }

    fn guard_targets(&self) -> u32 {
        let (mut lo, mut ties) = (u16::MAX, 0);
        for (i, u) in self.units[..PARTY_SIZE].iter().enumerate() {
            if u.health == 0 || u.protect || u.health > lo {
                continue;
            }
            if u.health < lo {
                lo = u.health;
                ties = 0;
            }
            ties |= 1 << i;
        }
        ties
    }

    fn neighbors_where(&self, pred: impl Fn(usize, &LegendUnit) -> bool) -> u32 {
        self.units
            .iter()
            .enumerate()
            .filter(|&(i, u)| u.health != 0 && pred(i, u))
            .fold(0, |m, (_, u)| m | self.board.neighbors[usize::from(u.tile)])
    }

    fn champion_neighbors(&self) -> u32 {
        self.neighbors_where(|i, _| i < PARTY_SIZE)
    }

    fn minions_adjacent_to(&self, mask: u32) -> impl Iterator<Item = usize> + '_ {
        (PARTY_SIZE..self.units.len()).filter(move |&i| {
            let u = self.units[i];
            u.health != 0 && u.job.is_minion() && mask & (1 << u.tile) != 0
        })
    }

    fn health_parity_targets(&self, id: &str) -> impl Iterator<Item = usize> + '_ {
        let start = if matches!(id, "SPELL_CUBE_2" | "SPELL_SQUARE_2") {
            PARTY_SIZE
        } else {
            0
        };
        let parity = u16::from(matches!(id, "SPELL_CUBE" | "SPELL_CUBE_2"));
        (start..self.units.len()).filter(move |&i| {
            let hp = self.units[i].health;
            hp != 0 && hp % 2 == parity
        })
    }

    fn astral_targets(&self, id: &str) -> u32 {
        let adj_ch = if matches!(id, "SPELL_REPULSE" | "SPELL_LIGHTNING_BOLT_2") {
            self.champion_neighbors()
        } else {
            0
        };
        let occ = if id == "SPELL_LIGHTNING_BOLT" {
            self.occupancy()
        } else {
            0
        };
        let exec_bonus = self.units[..PARTY_SIZE]
            .iter()
            .map(|u| u.execute_threshold_bonus.max(0) as u16)
            .max()
            .unwrap_or(0);
        let (mut targets, mut best) = (0, u16::MAX);
        for u in self.units[PARTY_SIZE..]
            .iter()
            .filter(|u| u.health != 0 && u.job.is_astral())
        {
            match id {
                "SPELL_REPULSE" if adj_ch & (1 << u.tile) == 0 => continue,
                "SPELL_LIGHTNING_BOLT" if self.board.neighbors[usize::from(u.tile)] & occ != 0 => {
                    continue;
                }
                "SPELL_LIGHTNING_BOLT_2" if adj_ch & (1 << u.tile) != 0 => continue,
                "SPELL_CHALLENGE_1" | "SPELL_CHALLENGE_2" if u.protect => continue,
                "SPELL_FISSURE" if u.health == u.max_health() => continue,
                "SPELL_CONSUME" | "SPELL_CONSUME_2"
                    if u.health > 3u16.saturating_add(exec_bonus) =>
                {
                    continue;
                }
                "SPELL_CHILL" | "SPELL_PENANCE" | "SPELL_TRAP" | "SPELL_SOUL_CLEAVE"
                | "SPELL_HUNT" => {
                    if u.health > best {
                        continue;
                    }
                    if u.health < best {
                        best = u.health;
                        targets = 0;
                    }
                }
                "SPELL_INCINERATE" if u.health > u.max_health() / 2 => continue,
                "SPELL_DEADEYE" | "SPELL_DEMOLISH" => {
                    if targets != 0 && u.health < best {
                        continue;
                    }
                    if targets == 0 || u.health > best {
                        best = u.health;
                        targets = 0;
                    }
                }
                _ => {}
            }
            targets |= 1 << u.tile;
        }
        targets
    }

    fn draw_astral(&mut self, tiles: u32) -> Option<usize> {
        if tiles == 0 {
            return None;
        }
        let choice = self.rng.next() % tiles.count_ones();
        (PARTY_SIZE..self.units.len())
            .filter(|&i| self.units[i].health != 0 && tiles & (1 << self.units[i].tile) != 0)
            .nth(choice as usize)
    }

    fn draw_lowest_champion(&mut self) -> Option<usize> {
        let ch = &self.units[..PARTY_SIZE];
        let lo = ch
            .iter()
            .filter(|u| u.health != 0)
            .map(|u| u.health)
            .min()?;
        let tied = ch.iter().enumerate().filter(|(_, u)| u.health == lo);
        let choice = self.rng.next() as usize % tied.clone().count();
        tied.map(|(i, _)| i).nth(choice)
    }

    fn draw_enemies(&mut self, count: usize, amount: u16) -> Vec<(usize, u16)> {
        let mut rem: Vec<_> = (PARTY_SIZE..self.units.len())
            .filter(|&i| self.units[i].health != 0)
            .collect();
        (0..count.min(rem.len()))
            .map(|_| {
                let c = self.rng.next() as usize % rem.len();
                (rem.remove(c), amount)
            })
            .collect()
    }

    pub(super) fn apply_event_damage(
        &mut self,
        targets: impl IntoIterator<Item = (usize, u16)>,
        piercing: bool,
    ) -> (PassiveDamage, usize) {
        let (d, cd, _) = self.apply_event_impact(targets, EventImpact::Damage { piercing });
        (d, cd)
    }

    fn apply_event_impact(
        &mut self,
        targets: impl IntoIterator<Item = (usize, u16)>,
        impact: EventImpact,
    ) -> (PassiveDamage, usize, ScrollImpact) {
        self.apply_event_impacts(targets.into_iter().map(|(i, a)| (i, a, impact)), |_, _| {})
    }

    fn apply_event_impacts(
        &mut self,
        targets: impl IntoIterator<Item = (usize, u16, EventImpact)>,
        after_direct_events: impl FnOnce(&mut Self, &ScrollImpact),
    ) -> (PassiveDamage, usize, ScrollImpact) {
        let (mut summary, mut result, mut champ_deaths) =
            (ScrollImpact::default(), PassiveDamage::default(), 0);
        let (mut ooze, mut air, mut bombs, mut earth, mut soul) = (0, 0, 0, false, 0);
        let mut stolen = [0u16; PARTY_SIZE];
        for (i, amount, impact) in targets {
            let u = self.units[i];
            match impact {
                EventImpact::Damage { piercing } => {
                    if self.apply_damage(i, amount, piercing) == 0 {
                        continue;
                    }
                    summary.dealt_damage = true;
                }
                EventImpact::HealthSteal { stealer } => {
                    let s = self.apply_steal(i, amount);
                    if s == 0 {
                        continue;
                    }
                    stolen[stealer] += s;
                }
                EventImpact::Execute => {
                    if u.health == 0 {
                        continue;
                    }
                    self.execute_unit(i);
                }
            }
            let killed = self.units[i].health == 0;
            summary.direct_deaths += usize::from(killed);
            summary.minion_deaths += u16::from(killed && u.job.is_minion());
            summary.astral_deaths += u16::from(killed && u.job.is_astral());
            if i < PARTY_SIZE {
                champ_deaths += usize::from(killed);
                continue;
            }
            if matches!(impact, EventImpact::Damage { .. })
                && matches!(u.job, Job::Fairy | Job::Wurm)
                && i < 128
            {
                result.hits |= 1u128 << i;
            }
            if killed {
                result.astral_deaths += u16::from(u.job.is_astral());
                if u.rebirth {
                    self.revive(i);
                } else {
                    match u.job {
                        Job::Ooze => ooze |= 1 << u.tile,
                        Job::AirMinion => air |= 1 << u.tile,
                        Job::BombMinion => bombs |= 1 << u.tile,
                        Job::EarthMinion => earth = true,
                        Job::SoulMinion => soul = u.max_health(),
                        _ => {}
                    }
                }
            }
        }
        for (i, a) in stolen.into_iter().enumerate() {
            self.heal_living(i, a);
        }
        self.resolve_champion_rebirth(true);
        after_direct_events(self, &summary);
        for tile in BitIndexes(ooze) {
            self.spawn_slimes(tile);
        }
        self.check_outcome();
        champ_deaths += self.drain_minion_deaths(true, bombs, soul, earth, air, &mut result);
        (result, champ_deaths, summary)
    }

    pub(super) fn explode_bombs(&mut self, tiles: u32) -> PassiveDamage {
        if tiles == 0 {
            return PassiveDamage::default();
        }
        let area = BitIndexes(tiles).fold(0, |a, t| a | self.board.neighbors[t]);
        self.destroy_obstacles(self.blocked & area);
        let per = 2u16.saturating_add(self.bomb_damage_bonus);
        let targets: Vec<_> = (PARTY_SIZE..self.units.len())
            .filter_map(|i| {
                let u = self.units[i];
                let hits = (self.board.neighbors[usize::from(u.tile)] & tiles).count_ones();
                (u.health != 0 && hits != 0).then_some((i, per * hits as u16))
            })
            .collect();
        let prev = std::mem::replace(&mut self.damage_cause, upgrades::DamageSource::Bomb);
        let res = self.apply_event_damage(targets, false).0;
        self.damage_cause = prev;
        res
    }

    pub(in crate::legend) fn destroy_obstacles(&mut self, mask: u32) {
        if mask == 0 {
            return;
        }
        self.blocked &= !mask;
        for _ in BitIndexes(mask) {
            self.global_rng.next();
        }
        upgrades::dispatch(
            self,
            &upgrades::UpgradeEvent::ObstacleDestruction { tiles: mask },
        );
    }

    fn draw_central_tiles(&mut self, count: usize, start: u8, keep_paths: bool) -> Vec<usize> {
        let Some(center) = self.board.coords.iter().position(|xy| *xy == [3, 0]) else {
            return Vec::new();
        };
        let occ = self.occupancy();
        let leaders = if keep_paths {
            self.units
                .iter()
                .filter(|u| u.health != 0 && !u.job.is_minion())
                .fold(0, |m, u| m | (1 << u.tile))
        } else {
            0
        };
        let (free, mut selected, mut tiles) = (!(occ | self.blocked), 0, Vec::new());
        for radius in start..5 {
            let mut choices: Vec<_> = (0..TILE_COUNT)
                .filter(|&t| t != center && self.board.distance[center][t] <= radius)
                .chain([center])
                .filter(|&t| (free & !selected) & (1 << t) != 0)
                .collect();
            while tiles.len() < count && !choices.is_empty() {
                let t = choices.remove(self.rng.next() as usize % choices.len());
                let prop = selected | 1 << t;
                if keep_paths
                    && !super::pathing::connected(self.board, self.blocked | prop, leaders)
                {
                    continue;
                }
                selected = prop;
                tiles.push(t);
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

    pub(in crate::legend) fn heal_living(&mut self, i: usize, mut amount: u16) -> u16 {
        if amount == 0 || self.units[i].health == 0 {
            return 0;
        }
        if upgrades::intercept(
            self,
            &upgrades::UpgradeEvent::Heal { target: i, amount },
            &mut amount,
        ) {
            return 0;
        }
        let u = &mut self.units[i];
        let healed = amount.min(u.max_health() - u.health);
        if healed == 0 {
            return 0;
        }
        u.health += healed;
        if self.upgrades.wants(upgrades::EVT_HEAL_BATCH) {
            self.upgrade_heal_log.push((i, healed));
        }
        upgrades::dispatch(
            self,
            &upgrades::UpgradeEvent::Heal {
                target: i,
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
        let r = y.rem_euclid(2);
        let l = r - 1;
        [
            [x + r, y + 1],
            [x + l, y + 1],
            [x + l, y - 1],
            [x + r, y - 1],
        ]
        .into_iter()
        .filter_map(move |coords| {
            (if enemies_only { PARTY_SIZE } else { 0 }..self.units.len()).find(|&i| {
                let u = self.units[i];
                u.health != 0
                    && self.board.neighbors[tile] & (1 << u.tile) != 0
                    && self.board.coords[usize::from(u.tile)] == coords
            })
        })
    }

    fn open_tiles(&self) -> bool {
        (self.blocked | self.occupancy()).count_ones() < TILE_COUNT as u32
    }

    fn bombs(&self) -> impl Iterator<Item = usize> + '_ {
        (PARTY_SIZE..self.units.len())
            .filter(|&i| self.units[i].health != 0 && self.units[i].job == Job::BombMinion)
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
        self.apply_scroll_impacts(targets.into_iter().map(|(i, a)| (i, a, impact)))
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
        let rb = self.champion_rebirth_count();
        let (mut damage, cd, summary) = self.apply_event_impacts(targets, after_direct_events);
        if cd != 0 {
            damage.merge(self.last_rites(cd));
        }
        self.settle_shibboleth(rb.saturating_sub(self.champion_rebirth_count()));
        self.respond_to_astral_damage(damage);
        summary
    }

    fn dmg_where(
        &mut self,
        amt: u16,
        piercing: bool,
        pred: impl Fn(usize, &LegendUnit) -> bool,
    ) -> ScrollImpact {
        let ts: Vec<_> = self
            .units
            .iter()
            .enumerate()
            .filter(|&(i, u)| u.health != 0 && pred(i, u))
            .map(|(i, _)| (i, amt))
            .collect();
        self.apply_scroll_damage(ts, piercing)
    }

    fn exec_iter(&mut self, iter: impl Iterator<Item = usize>) -> ScrollImpact {
        let ts: Vec<_> = iter.map(|i| (i, 0)).collect();
        self.apply_scroll_impact(ts, EventImpact::Execute)
    }

    fn mod_champs(
        &mut self,
        mut f: impl FnMut(usize, &mut LegendUnit, &mut [(usize, Modifier, i16); 24], &mut usize),
    ) {
        let (mut changes, mut len) = ([(0, Modifier::Protect, 0); 24], 0);
        for i in 0..PARTY_SIZE {
            if self.units[i].health != 0 {
                f(i, &mut self.units[i], &mut changes, &mut len);
            }
        }
        self.upgrade_add_modifier_batch(&changes[..len], 1);
    }

    pub(super) fn execute_enemies(&mut self, targets: impl IntoIterator<Item = (usize, u16)>) {
        let mut iter = targets.into_iter().peekable();
        if iter.peek().is_some() {
            self.apply_scroll_impact(iter, EventImpact::Execute);
        }
    }

    fn refresh_skill(&mut self, actor: usize) {
        self.units[actor].used = false;
        self.actions -= 1;
    }

    #[inline]
    pub(in crate::legend) fn can_cast_scroll_idx(&self, idx: u8) -> bool {
        let (rule, id) = super::super::camp::scroll_cast_rule(idx);
        self.can_cast_scroll_rule(rule, id)
    }

    #[inline]
    fn can_cast_scroll_rule(&self, rule: u8, id: &str) -> bool {
        self.outcome == Outcome::Ongoing
            && match rule {
                1 => self.living_champions() != 0,
                2 => true,
                3 => self.recent_living_mover().is_some(),
                4 => self.guard_targets() != 0,
                5 => self.living_soul().is_some() || self.open_tiles(),
                6 => self.open_tiles(),
                7 => self.blocked != 0,
                8 => self.units.iter().any(|u| u.health == 1),
                9 => self.units[PARTY_SIZE..]
                    .iter()
                    .any(|u| u.health != 0 && u.job.is_minion()),
                10 => (0..PARTY_SIZE).any(|i| {
                    self.units[i].health != 0 && self.adjacent_units(i, true).next().is_some()
                }),
                11 => (0..PARTY_SIZE).any(|i| {
                    self.units[i].health != 0
                        && (self.units[i].health != self.turn_start_health[i]
                            || self.summons.has_used_summon(i))
                }),
                12 => self.units[PARTY_SIZE..].iter().any(|u| u.health != 0),
                13 => self.units[PARTY_SIZE..]
                    .iter()
                    .any(|u| u.health != 0 && u.job != Job::BombMinion),
                14 => {
                    self.units[..PARTY_SIZE]
                        .iter()
                        .any(|u| u.health != 0 && !u.used)
                        && self.astral_targets(id) != 0
                }
                15 => self.units[..PARTY_SIZE]
                    .iter()
                    .any(|u| u.health != 0 && u.used),
                16 => self
                    .recent_living_mover()
                    .is_some_and(|i| self.units[i].used),
                17 => self.occupancy() & self.champion_neighbors() != 0,
                18 => self.bombs().take(2).count() == 2 || self.open_tiles(),
                19 => self.health_parity_targets(id).next().is_some(),
                20 => self
                    .minions_adjacent_to(self.neighbors_where(|_, u| !u.job.is_minion()))
                    .next()
                    .is_some(),
                21 => self
                    .minions_adjacent_to(self.champion_neighbors())
                    .next()
                    .is_some(),
                22 => self
                    .minions_adjacent_to(
                        self.neighbors_where(|i, u| i >= PARTY_SIZE && u.job.is_astral()),
                    )
                    .next()
                    .is_some(),
                24 => self.astral_targets(id) != 0,
                _ => false,
            }
    }

    pub(in crate::legend) fn can_cast_scroll(&self, id: &str) -> bool {
        super::super::camp::scroll_cast_rule_by_id(id)
            .is_some_and(|r| self.can_cast_scroll_rule(r, id))
    }

    pub(in crate::legend) fn cast_scroll(&mut self, id: &'static str) -> ScrollRewards {
        self.last_scroll = Some(id);
        self.last_scroll_code = super::super::camp::scroll_code(id);
        let want_spell_cast = self.upgrades.wants(upgrades::EVT_SPELL_CAST);
        let mut health_before_buf = [0u16; 64];
        let health_before_len = self.snapshot_health(want_spell_cast, &mut health_before_buf);
        self.damage_cause = upgrades::DamageSource::Scroll(id);
        self.upgrade_heal_log.clear();
        let mods_before = self.engine_modifier_mask();
        let (mut reward_power, mut fixed_scroll, mut impact) =
            (None, None, ScrollImpact::default());
        // Queued casts can lose their targets before execution. Godot resets targeting and
        // skips the spell effect in that case, but the cast command still processes responses.
        match id {
            "SPELL_SACRIFICE_1" => {
                let living = self.living_champions();
                impact = self.apply_scroll_damage(BitIndexes(living.into()).map(|i| (i, 2)), false);
                self.extra_xp += 15 * living.count_ones();
            }
            "SPELL_RECKONING" => {
                self.channel_soul(3);
                if let Some(i) = self.living_soul() {
                    self.units[i].rebirth = true;
                    add_cap(&mut self.units[i].mark, 1);
                }
            }
            "SPELL_SMOKESCREEN" => {
                let adj = self.champion_neighbors() & self.blocked;
                self.destroy_obstacles(adj);
                let amt = if adj.count_ones() >= 3 { 2 } else { 1 };
                for i in 0..PARTY_SIZE {
                    self.heal_living(i, amt);
                }
            }
            "SPELL_BARRAGE" => {
                for _ in 0..2 {
                    let ts = self.draw_enemies(3, 1);
                    impact.merge(self.apply_scroll_damage(ts, false));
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
                        self.global_rng.randf_gt_half();
                    }
                }
                self.spawn_central_bombs_from(4, 2);
            }
            "SPELL_EARTH_SPIKE" => {
                impact =
                    self.dmg_where(1, false, |i, u| i >= PARTY_SIZE && u.job != Job::BombMinion);
                self.spawn_central_bombs(2);
            }
            "SPELL_DEMOLISH" => {
                if let Some(t) = self.draw_astral(self.astral_targets(id)) {
                    impact = self.apply_scroll_damage([(t, 4)], false);
                    let ts: Vec<_> = self
                        .adjacent_units(t, true)
                        .filter(|&i| self.units[i].job.is_minion())
                        .collect();
                    impact.merge(self.exec_iter(ts.into_iter()));
                }
            }
            "SPELL_INFERNO" => {
                let hits = 1 + self.units[..PARTY_SIZE]
                    .iter()
                    .filter(|u| u.health <= 4)
                    .count();
                for _ in 0..hits {
                    let Some(t) = self.draw_astral(self.astral_targets(id)) else {
                        break;
                    };
                    impact.merge(self.apply_scroll_damage([(t, 3)], false));
                }
            }
            "SPELL_HUNT" => {
                if let Some(t) = self.draw_astral(self.astral_targets(id)) {
                    add_cap(&mut self.units[t].mark, 1);
                }
            }
            "SPELL_INNER_FIRE" => {
                if let Some(i) = self.recent_living_mover() {
                    let g = self.upgrade_template_gain(1);
                    add_cap(&mut self.units[i].revenge, 2);
                    add_cap(&mut self.units[i].speed_up, g);
                }
            }
            "SPELL_COMMUNION" => {
                if let Some(i) = self.draw_lowest_champion() {
                    self.units[i].poison = true;
                    let ts = self.adjacent_units(i, false).map(|j| (j, 2)).collect();
                    impact = self.steal_from(i, ts);
                }
            }
            "SPELL_EQUINOX" => {
                if let Some(i) = self.recent_living_mover() {
                    let tiles = self.astral_targets(id);
                    let amt = if tiles.count_ones() == 1 { 4 } else { 1 };
                    let ts = (PARTY_SIZE..self.units.len())
                        .filter(|&j| {
                            self.units[j].health != 0 && tiles & (1 << self.units[j].tile) != 0
                        })
                        .map(|j| (j, amt))
                        .collect();
                    impact = self.steal_from(i, ts);
                }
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
                    let ts = self.adjacent_units(i, true).map(|j| (j, 1)).collect();
                    impact.merge(self.steal_from(i, ts));
                }
            }
            "SPELL_SOUL_CLEAVE" => {
                let t = self.draw_astral(self.astral_targets(id));
                let primary = t
                    .into_iter()
                    .map(|i| (i, 7, EventImpact::Damage { piercing: true }));
                let friendly = BitIndexes(self.living_champions().into())
                    .map(|i| (i, 2, EventImpact::Damage { piercing: false }));
                impact = self.apply_scroll_impacts(primary.chain(friendly));
            }
            "SPELL_TERRIFY" => {
                let ts: Vec<_> = self
                    .units
                    .iter()
                    .enumerate()
                    .filter(|(_, u)| u.health == 1)
                    .map(|(i, _)| i)
                    .collect();
                let amt = ts.len() as u16;
                impact = self.exec_iter(ts.into_iter());
                impact
                    .merge(self.dmg_where(amt, true, |i, u| i >= PARTY_SIZE && u.job.is_astral()));
            }
            "SPELL_PROLIFERATE" => {
                let mut mins: Vec<_> = (PARTY_SIZE..self.units.len())
                    .filter(|&i| self.units[i].job.is_minion() && self.units[i].health != 0)
                    .collect();
                let n = mins.len().min((self.turn + 1) as usize);
                let ts: Vec<_> = (0..n)
                    .map(|_| mins.remove(self.rng.next() as usize % mins.len()))
                    .collect();
                impact = self.exec_iter(ts.into_iter());
            }
            "SPELL_SMITE" => {
                for _ in 0..2 {
                    let hit = self
                        .apply_scroll_damage((PARTY_SIZE..self.units.len()).map(|i| (i, 1)), false);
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
            "SPELL_EUREKA" => {}
            "SPELL_CUBE" | "SPELL_CUBE_2" | "SPELL_SQUARE" | "SPELL_SQUARE_2" => {
                let amt = if matches!(id, "SPELL_CUBE" | "SPELL_CUBE_2") {
                    3
                } else {
                    2
                };
                let ts: Vec<_> = self.health_parity_targets(id).map(|i| (i, amt)).collect();
                impact = self.apply_scroll_damage(ts, false);
                if id == "SPELL_SQUARE_2" {
                    fixed_scroll = Some("SPELL_CUBE_2");
                }
            }
            "SPELL_MIASMA" => impact = self.dmg_where(2, false, |_, _| true),
            "SPELL_SHADOW_WAVE" => {
                impact = self.dmg_where(1, false, |i, u| i >= PARTY_SIZE && u.job.is_minion())
            }
            "SPELL_WHITE_WIND" => {
                impact = self.dmg_where(1, true, |_, u| u.job.is_astral());
                let g = self.upgrade_template_gain(1) as i16;
                self.mod_champs(|i, _, ch, n| {
                    ch[*n] = (i, Modifier::Haste, g);
                    *n += 1;
                });
            }
            "SPELL_RAZE" => {
                let mask = self.neighbors_where(|_, u| !u.job.is_minion());
                let ts: Vec<_> = self.minions_adjacent_to(mask).collect();
                impact = self.exec_iter(ts.into_iter());
            }
            "SPELL_SNEAK" | "SPELL_PANACEA" => {
                if let Some(t) = self.draw_lowest_champion() {
                    if id == "SPELL_SNEAK" {
                        let g = self.upgrade_template_gain(1) as i16;
                        self.upgrade_add_modifier(t, Modifier::SpeedUp, g, 1);
                    } else {
                        self.units[t].health = self.units[t].max_health();
                        self.upgrade_add_modifier(t, Modifier::Fatigue, 1, 1);
                    }
                }
            }
            "SPELL_AEGIS" => self.mod_champs(|i, u, ch, n| {
                let mut push = |m, v| {
                    ch[*n] = (i, m, v);
                    *n += 1;
                };
                push(Modifier::Protect, 1);
                for (f, m) in [
                    (u.fatigue, Modifier::Fatigue),
                    (u.curse, Modifier::Curse),
                    (u.poison, Modifier::Poison),
                    (u.confuse, Modifier::Confuse),
                ] {
                    if f {
                        push(m, -1);
                    }
                }
                if u.mark != 0 {
                    push(Modifier::Mark, -(u.mark as i16));
                }
                if u.damage_down != 0 {
                    push(Modifier::DamageDown, -(u.damage_down as i16));
                }
            }),
            "SPELL_INSANITY" => {
                let g = self.upgrade_template_gain(1) as i16;
                self.mod_champs(|i, u, ch, n| {
                    ch[*n] = (i, Modifier::SpeedUp, g);
                    *n += 1;
                    if !u.used {
                        ch[*n] = (i, Modifier::Confuse, 1);
                        *n += 1;
                    }
                });
            }
            "SPELL_FINAL_DRAFT" | "SPELL_SECOND_DRAFT" => {
                let second = id == "SPELL_SECOND_DRAFT";
                let (lim, amt) = if second {
                    (self.units.len(), 4)
                } else {
                    (PARTY_SIZE, 2)
                };
                for u in self.units[..lim].iter_mut().filter(|u| u.health != 0) {
                    let restored = amt.min(u.max_health().saturating_sub(u.health));
                    u.health += restored;
                    if second {
                        self.extra_xp += u32::from(restored);
                    }
                }
                if !second {
                    reward_power = Some(1);
                }
            }
            "SPELL_FREEZE" => {
                let amt = self.units[..PARTY_SIZE]
                    .iter()
                    .filter(|u| u.health != 0 && !u.used)
                    .count() as u16;
                impact = self.dmg_where(amt, true, |_, u| u.job.is_astral());
                self.extra_xp += 15 * impact.direct_deaths as u32;
            }
            "SPELL_DISTORTION" => {
                let ts: Vec<_> = self
                    .units
                    .iter()
                    .enumerate()
                    .filter(|(_, u)| u.health != 0)
                    .map(|(i, _)| (i, 2, EventImpact::Damage { piercing: false }))
                    .collect();
                impact = self.apply_scroll_impacts_with(ts, |b, d| {
                    for i in 0..PARTY_SIZE {
                        b.heal_living(i, d.direct_deaths as u16);
                    }
                });
            }
            "SPELL_CHAOS_BOLT" | "SPELL_DOUBLE_SHOCK" => {
                let (n, amt) = if id == "SPELL_CHAOS_BOLT" {
                    (3, 1)
                } else {
                    (2, 2)
                };
                let ts = self.draw_enemies(n, amt);
                impact = self.apply_scroll_damage(ts, false);
            }
            "SPELL_TRAP" | "SPELL_INCINERATE" => {
                if let Some(t) = self.draw_astral(self.astral_targets(id)) {
                    let amount = if id == "SPELL_TRAP" { 4 } else { 7 };
                    impact = self.apply_scroll_damage([(t, amount)], false);
                }
            }
            "SPELL_DEADEYE" => {
                if let Some(t) = self.draw_astral(self.astral_targets(id)) {
                    add_cap(&mut self.units[t].mark, (self.turn + 1).min(999) as u16);
                }
            }
            "SPELL_LIGHTNING_BLAST" | "SPELL_LIGHTNING_BLAST_2" => {
                let v2 = id == "SPELL_LIGHTNING_BLAST_2";
                let mask = if v2 {
                    self.champion_neighbors()
                } else {
                    self.occupancy()
                };
                let ts: Vec<_> = self
                    .units
                    .iter()
                    .enumerate()
                    .filter(|(_, u)| u.health != 0 && u.job.is_astral())
                    .map(|(i, u)| {
                        let t = usize::from(u.tile);
                        let adj = if v2 {
                            mask & (1 << t) != 0
                        } else {
                            mask & self.board.neighbors[t] != 0
                        };
                        (i, if adj { 2 } else { 4 })
                    })
                    .collect();
                impact = self.apply_scroll_damage(ts, false);
            }
            "SPELL_SHELTER" => {
                let enemies = self.units[PARTY_SIZE..]
                    .iter()
                    .filter(|u| u.health != 0)
                    .fold(0, |m, u| m | (1 << u.tile));
                for u in self.units[..PARTY_SIZE]
                    .iter_mut()
                    .filter(|u| u.health != 0)
                {
                    u.health = u.health.saturating_add(2).min(u.max_health());
                    if enemies & self.board.neighbors[usize::from(u.tile)] == 0 {
                        self.extra_xp += 15;
                    }
                }
            }
            "SPELL_CALM" => {
                for u in self.units[..PARTY_SIZE]
                    .iter_mut()
                    .filter(|u| u.health != 0)
                {
                    if u.fatigue
                        || u.curse
                        || u.poison
                        || u.confuse
                        || u.mark != 0
                        || u.damage_down != 0
                    {
                        (
                            u.fatigue,
                            u.curse,
                            u.poison,
                            u.confuse,
                            u.mark,
                            u.damage_down,
                        ) = (false, false, false, false, 0, 0);
                    } else {
                        self.extra_xp += 8;
                    }
                }
            }
            "SPELL_CHALLENGE_1" => {
                if let Some(i) = self.draw_astral(self.astral_targets(id)) {
                    self.units[i].protect = true;
                    self.extra_xp += 25;
                }
            }
            "SPELL_CHALLENGE_2" => {
                for u in self.units[PARTY_SIZE..]
                    .iter_mut()
                    .filter(|u| u.health != 0 && u.job.is_astral() && !u.protect)
                {
                    u.protect = true;
                    self.extra_xp += 40;
                }
            }
            "SPELL_QUELL" => {
                let mask = self.neighbors_where(|i, u| i >= PARTY_SIZE && u.job.is_astral());
                let ts: Vec<_> = self.minions_adjacent_to(mask).collect();
                impact = self.exec_iter(ts.into_iter());
            }
            "SPELL_COUNT_FATES" => {
                self.extra_xp += 3 * self.units.iter().filter(|u| u.health != 0).count() as u32
            }
            "SPELL_DETONATE" | "SPELL_DETONATE_2" => {
                let bombs: Vec<_> = self.bombs().collect();
                if bombs.len() >= 2 {
                    impact = self.exec_iter(bombs.into_iter());
                } else {
                    self.spawn_central_bombs(if id == "SPELL_DETONATE_2" { 2 } else { 1 });
                }
            }
            "SPELL_AGGREGATE" | "SPELL_AGGREGATE_2" => {
                impact = self.apply_scroll_damage((0..self.units.len()).map(|i| (i, 1)), false);
                reward_power = Some(if id == "SPELL_AGGREGATE_2" && impact.direct_deaths >= 2 {
                    3
                } else {
                    1
                });
            }
            "SPELL_AIM" => {
                for u in self.units[PARTY_SIZE..]
                    .iter_mut()
                    .filter(|u| u.health != 0 && u.job.is_astral())
                {
                    add_cap(&mut u.mark, 1);
                }
            }
            "SPELL_CONSUME" => {
                if let Some(t) = self.draw_astral(self.astral_targets(id)) {
                    impact = self.exec_iter([t].into_iter());
                }
            }
            "SPELL_CONSUME_2" => {
                let tiles = self.astral_targets(id);
                let ts: Vec<_> = (PARTY_SIZE..self.units.len())
                    .filter(|&i| {
                        self.units[i].health != 0 && tiles & (1 << self.units[i].tile) != 0
                    })
                    .collect();
                let amt = ts.len() as u16;
                impact = self.exec_iter(ts.into_iter());
                for u in self.units[..PARTY_SIZE]
                    .iter_mut()
                    .filter(|u| u.health != 0)
                {
                    u.health = (u.health + amt).min(u.max_health());
                }
            }
            "SPELL_PURIFY" => {
                let mask = self.champion_neighbors();
                let ts: Vec<_> = self.minions_adjacent_to(mask).collect();
                impact = self.exec_iter(ts.into_iter());
            }
            "SPELL_GUARD" => {
                let ties = self.guard_targets();
                if ties != 0
                    && let Some(t) =
                        BitIndexes(ties).nth((self.rng.next() % ties.count_ones()) as usize)
                {
                    self.units[t].protect = true;
                }
            }
            "SPELL_INTIMIDATE" | "SPELL_INTIMIDATE_2" => {
                if let Some(actor) = self.recent_living_mover() {
                    self.rng.next();
                    let bonus = id == "SPELL_INTIMIDATE_2"
                        && self.units[PARTY_SIZE..]
                            .iter()
                            .any(|u| u.job.is_astral() && u.health == 0);
                    add_cap(&mut self.units[actor].revenge, 3 + 2 * u16::from(bonus));
                }
            }
            "SPELL_ENFLAME" => {
                for u in self.units[..PARTY_SIZE]
                    .iter_mut()
                    .filter(|u| u.health != 0)
                {
                    add_cap(&mut u.revenge, 2);
                }
            }
            "SPELL_EVOKE" | "SPELL_EVOKE_2" => {
                let up = id == "SPELL_EVOKE_2";
                self.channel_soul(if up { 3 } else { 2 });
                if up && let Some(t) = self.living_soul() {
                    impact = self.apply_scroll_damage([(t, 1)], false);
                }
            }
            "SPELL_ECLIPSE" => {
                let asts = self.units[PARTY_SIZE..]
                    .iter()
                    .filter(|u| u.health != 0 && u.job.is_astral())
                    .fold(0, |m, u| m | (1 << u.tile));
                let ts: Vec<_> = self
                    .units
                    .iter()
                    .enumerate()
                    .skip(PARTY_SIZE)
                    .filter_map(|(i, u)| {
                        let hits = (asts & self.board.neighbors[usize::from(u.tile)]).count_ones()
                            as u16
                            + u16::from(u.job.is_astral());
                        (u.health != 0 && hits != 0).then_some((i, hits * 2))
                    })
                    .collect();
                impact = self.apply_scroll_damage(ts, false);
            }
            "SPELL_EARTHQUAKE" => impact = self.dmg_where(1, false, |i, _| i >= PARTY_SIZE),
            "SPELL_GUARD_2" => {
                if let Some(actor) = self.recent_living_mover() {
                    let nb = self.board.neighbors[usize::from(self.units[actor].tile)];
                    let mut ch = vec![(actor, Modifier::Protect, 1)];
                    for i in (0..PARTY_SIZE).filter(|&i| {
                        i != actor
                            && self.units[i].health != 0
                            && nb & (1 << self.units[i].tile) != 0
                    }) {
                        ch.push((i, Modifier::Protect, 1));
                    }
                    self.upgrade_add_modifier_batch(&ch, 1);
                }
            }
            "SPELL_HEROIZE" => {
                if let Some(actor) = self.recent_living_mover().filter(|&i| self.units[i].used) {
                    self.refresh_skill(actor);
                }
            }
            "SPELL_APPLAUSE" => {
                if let Some(a) = self.recent_living_mover() {
                    let g = self.upgrade_template_gain(2) as i16;
                    self.upgrade_add_modifier(a, Modifier::SpeedUp, g, 1);
                    if self.units[a].health <= 4 && self.units[a].used {
                        self.refresh_skill(a);
                    }
                }
            }
            "SPELL_PSYCHIC_WHIP" => {
                if let Some(a) = self.recent_living_mover() {
                    impact = self.apply_scroll_damage([(a, 3)], false);
                    if self.units[a].health != 0 {
                        self.refresh_skill(a);
                    }
                }
            }
            "SPELL_FORESIGHT" => {
                if let Some(a) = self.recent_living_mover() {
                    self.units[a].fatigue = true;
                    self.units[a].confuse = true;
                    self.refresh_skill(a);
                }
            }
            "SPELL_CRYSTALLIZE" => {
                for a in 0..PARTY_SIZE {
                    if self.units[a].health != 0 && self.units[a].used {
                        self.units[a].health = 1;
                        self.refresh_skill(a);
                    }
                }
            }
            "SPELL_REGENERATE" | "SPELL_REGENERATE_2" => {
                let amt = self.turn.min(u32::from(u16::MAX)) as u16;
                for u in self.units[..PARTY_SIZE]
                    .iter_mut()
                    .filter(|u| u.health != 0)
                {
                    u.health = u.health.saturating_add(amt).min(u.max_health());
                }
                if id == "SPELL_REGENERATE_2" {
                    impact =
                        self.dmg_where(amt, false, |i, u| i >= PARTY_SIZE && u.job.is_astral());
                }
            }
            "SPELL_INSPIRE" => {
                let g = self.upgrade_template_gain(1) as i16;
                self.mod_champs(|i, u, ch, n| {
                    ch[*n] = if u.used {
                        (i, Modifier::Protect, 1)
                    } else {
                        (i, Modifier::Haste, g)
                    };
                    *n += 1;
                });
            }
            "SPELL_FISSURE" => {
                let tiles = self.astral_targets(id);
                let ts: Vec<_> = (PARTY_SIZE..self.units.len())
                    .filter_map(|i| {
                        let u = self.units[i];
                        (u.health != 0 && tiles & (1 << u.tile) != 0)
                            .then(|| (i, 2 + u16::from(u.health <= u.max_health() / 2)))
                    })
                    .collect();
                impact = self.apply_scroll_damage(ts, false);
            }
            "SPELL_RUSH" | "SPELL_LUNGE" | "SPELL_WHIRLWIND" => {
                let lunge = id == "SPELL_LUNGE";
                let hg = self.upgrade_template_gain(if lunge { 2 } else { 1 }) as i16;
                let sg = self.upgrade_template_gain(u16::from(id == "SPELL_WHIRLWIND")) as i16;
                self.mod_champs(|i, u, ch, n| {
                    u.lunge |= lunge;
                    ch[*n] = (i, Modifier::Haste, hg);
                    *n += 1;
                    if sg != 0 {
                        ch[*n] = (i, Modifier::SpeedUp, sg);
                        *n += 1;
                    }
                });
            }
            "SPELL_CHILL" | "SPELL_LIGHTNING_BOLT" | "SPELL_LIGHTNING_BOLT_2" => {
                if let Some(t) = self.draw_astral(self.astral_targets(id)) {
                    let piercing = id == "SPELL_CHILL";
                    impact =
                        self.apply_scroll_damage([(t, if piercing { 2 } else { 3 })], piercing);
                }
            }
            "SPELL_PENANCE" => {
                let ch = self.draw_lowest_champion();
                let ast = self.draw_astral(self.astral_targets(id));
                impact = self.apply_scroll_damage(
                    ch.map(|i| (i, 1)).into_iter().chain(ast.map(|i| (i, 3))),
                    false,
                );
            }
            "SPELL_REPULSE" | "SPELL_REPULSE_2" => {
                let (first, tiles, amt) = if id == "SPELL_REPULSE_2" {
                    (0, self.champion_neighbors(), 3)
                } else {
                    (PARTY_SIZE, self.astral_targets(id), 2)
                };
                impact =
                    self.dmg_where(amt, false, |i, u| i >= first && tiles & (1 << u.tile) != 0);
            }
            _ => unreachable!("validated scroll"),
        }
        let flow = if self.passives.has(P_FLOW)
            && self.units[1].health != 0
            && self.outcome != Outcome::Defeat
        {
            impact.astral_deaths
        } else {
            0
        };
        let cap = self.react_to_captain_action(impact.dealt_damage, impact.minion_deaths);
        self.respond_to_astral_damage(cap);
        self.emit_modifier_changes(mods_before);
        if self.outcome == Outcome::Ongoing {
            self.apply_basilisk_poison();
            if want_spell_cast {
                let damaged: Vec<usize> = (0..health_before_len)
                    .filter(|&i| self.units[i].health < health_before_buf[i])
                    .collect();
                let astral_hits = damaged
                    .iter()
                    .filter(|&&i| self.units[i].job.is_astral())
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
            self.flush_heal_batch();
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
    use super::super::frame_check::{ExtraFmt, assert_frame};
    use super::super::passives::P_WAR_CRY;
    use super::*;
    use crate::legend::{LEGEND_CAST_SCROLL, LegendSetup};
    use crate::rng::Pcg32;
    use serde_json::{Value, json};

    fn parse_slots(spec: &'static str) -> [&'static str; 4] {
        let mut it = spec.split_ascii_whitespace();
        std::array::from_fn(|_| it.next().unwrap_or(""))
    }

    #[test]
    fn scroll_fixtures_match_the_original() {
        let fixtures: &[(&str, &'static str, bool)] = &[
            (
                include_str!("../../../tests/legend-scroll-effects-oracle.json"),
                "SPELL_GUARD_2 SPELL_HEROIZE SPELL_LUNGE SPELL_RUSH",
                false,
            ),
            (
                include_str!("../../../tests/legend-damage-scroll-oracle.json"),
                "SPELL_PENANCE SPELL_CHILL SPELL_REPULSE SPELL_LIGHTNING_BOLT",
                false,
            ),
            (
                include_str!("../../../tests/legend-channel-scroll-oracle.json"),
                "SPELL_INTIMIDATE SPELL_EVOKE SPELL_ENFLAME SPELL_EARTHQUAKE",
                false,
            ),
            (
                include_str!("../../../tests/legend-upgraded-scroll-oracle.json"),
                "SPELL_INTIMIDATE_2 SPELL_EVOKE_2 SPELL_ENFLAME SPELL_EARTHQUAKE",
                false,
            ),
            (
                include_str!("../../../tests/legend-tempo-scroll-oracle.json"),
                "SPELL_APPLAUSE SPELL_WHIRLWIND SPELL_FISSURE SPELL_INSPIRE",
                false,
            ),
            (
                include_str!("../../../tests/legend-whip-scroll-oracle.json"),
                "SPELL_PSYCHIC_WHIP SPELL_PENANCE SPELL_RUSH",
                true,
            ),
            (
                include_str!("../../../tests/legend-recovery-scroll-oracle.json"),
                "SPELL_REGENERATE SPELL_REGENERATE_2 SPELL_FORESIGHT SPELL_CRYSTALLIZE",
                false,
            ),
            (
                include_str!("../../../tests/legend-upgraded-target-1-oracle.json"),
                "SPELL_REPULSE_2 SPELL_LIGHTNING_BOLT_2 SPELL_REPULSE SPELL_LIGHTNING_BOLT",
                false,
            ),
            (
                include_str!("../../../tests/legend-upgraded-target-2-oracle.json"),
                "SPELL_REPULSE_2 SPELL_LIGHTNING_BOLT_2 SPELL_REPULSE SPELL_LIGHTNING_BOLT",
                false,
            ),
            (
                include_str!("../../../tests/legend-execution-execute-oracle.json"),
                "SPELL_CONSUME SPELL_CONSUME_2 SPELL_PURIFY SPELL_AIM",
                false,
            ),
            (
                include_str!("../../../tests/legend-execution-mark-oracle.json"),
                "SPELL_CONSUME SPELL_CONSUME_2 SPELL_PURIFY SPELL_AIM",
                false,
            ),
            (
                include_str!("../../../tests/legend-execution-consume-all-oracle.json"),
                "SPELL_CONSUME SPELL_CONSUME_2 SPELL_PURIFY SPELL_AIM",
                false,
            ),
            (
                include_str!("../../../tests/legend-aggregate-tier1-oracle.json"),
                "SPELL_AGGREGATE SPELL_AGGREGATE_2 SPELL_GUARD SPELL_RUSH",
                false,
            ),
            (
                include_str!("../../../tests/legend-aggregate-tier3-oracle.json"),
                "SPELL_AGGREGATE SPELL_AGGREGATE_2 SPELL_GUARD SPELL_RUSH",
                false,
            ),
            (
                include_str!("../../../tests/legend-detonate-oracle.json"),
                "SPELL_DETONATE SPELL_DETONATE_2 SPELL_DETONATE SPELL_DETONATE_2",
                false,
            ),
            (
                include_str!("../../../tests/legend-extra-xp-scroll-oracle.json"),
                "SPELL_CALM SPELL_COUNT_FATES SPELL_GUARD SPELL_CALM",
                false,
            ),
        ];
        for &(src, spec, sacred) in fixtures {
            replay_fixture(src, parse_slots(spec), sacred);
        }
        for trace in include_str!("../../../tests/legend-board-scroll-oracle.jsonl")
            .lines()
            .chain(include_str!("../../../tests/legend-extra-scroll-oracle.jsonl").lines())
        {
            let oracle: Value = serde_json::from_str(trace).unwrap();
            let c = oracle["case"].as_str().unwrap();
            let spec = match c.split('-').next().unwrap() {
                "parity" => "SPELL_CUBE SPELL_CUBE_2 SPELL_SQUARE SPELL_SQUARE_2",
                "raze" => "SPELL_RAZE SPELL_SHADOW_WAVE SPELL_RUSH",
                "field" => "SPELL_SNEAK SPELL_SHELTER SPELL_MIASMA SPELL_WHITE_WIND",
                "mending" => "SPELL_SECOND_DRAFT SPELL_FINAL_DRAFT SPELL_INSANITY SPELL_AEGIS",
                "frost" => "SPELL_FREEZE SPELL_DISTORTION SPELL_TRAP SPELL_PANACEA",
                "target" => "SPELL_DEADEYE SPELL_INCINERATE SPELL_CHAOS_BOLT SPELL_DOUBLE_SHOCK",
                "shock" => "SPELL_LIGHTNING_BLAST SPELL_LIGHTNING_BLAST_2 SPELL_RUSH",
                "soul" => "SPELL_RECKONING SPELL_SACRIFICE_1 SPELL_SMOKESCREEN SPELL_BARRAGE",
                "bombs" => "SPELL_SALVO SPELL_ERUPTION SPELL_EARTH_SPIKE SPELL_PROLIFERATE",
                "finishers" => "SPELL_TERRIFY SPELL_DEMOLISH SPELL_INFERNO SPELL_SMITE",
                "drain" => "SPELL_COMMUNION SPELL_EQUINOX SPELL_CALL_TO_ARMS SPELL_SOUL_CLEAVE",
                "mirror" => "SPELL_REFLECTION SPELL_INNER_FIRE SPELL_HUNT SPELL_HUNT",
                "draw" => "SPELL_EUREKA SPELL_GUARD SPELL_RUSH",
                "cast_chain" => "SPELL_INNER_FIRE SPELL_INNER_FIRE SPELL_HUNT SPELL_HUNT",
                "challenge2" => "SPELL_CHALLENGE_2 SPELL_MIASMA SPELL_RUSH",
                "bomb_sweep" => "SPELL_ERUPTION SPELL_FREEZE SPELL_DISTORTION",
                _ => panic!("unknown scroll fixture {c}"),
            };
            replay_fixture(trace, parse_slots(spec), false);
        }
    }

    #[test]
    fn chained_casts_update_last_scroll_to_the_last_child() {
        for line in
            include_str!("../../../tests/legend-cast-chain-last-scroll-oracle.jsonl").lines()
        {
            let r: Value = serde_json::from_str(line).unwrap();
            let c = r["case"].as_str().unwrap();
            let spec = if c == "cast_chain" {
                "SPELL_INNER_FIRE SPELL_INNER_FIRE SPELL_HUNT SPELL_HUNT"
            } else {
                "SPELL_EUREKA SPELL_GUARD SPELL_RUSH"
            };
            let (mut b, mut p) = scroll_fixture_env(parse_slots(spec));
            for step in r["casts"].as_array().unwrap() {
                let a = step[0].as_u64().unwrap() as u16;
                if let Some(s) = a.checked_sub(LEGEND_CAST_SCROLL) {
                    p.cast_battle_scroll(&mut b, usize::from(s));
                } else {
                    b.step(a).unwrap();
                }
                let last = step[2].as_str().unwrap();
                let exp = if last.is_empty() {
                    0
                } else {
                    crate::legend::camp::scroll_code(last)
                };
                assert_eq!(b.last_scroll_code(), exp, "{c} a{a} ({last})");
            }
        }
    }

    fn scroll_fixture_env(slots: [&'static str; 4]) -> (LegendBattle, crate::legend::LegendParty) {
        let roster = ["BASTION_JOB", "ACOLYTE_JOB", "GLADIATOR_JOB"];
        let b = LegendBattle::from_setup_with_roster(
            LegendSetup::from_seed(42).encounter(0, 0).unwrap(),
            Pcg32::new(42),
            Pcg32::new(42),
            roster,
        )
        .unwrap();
        let mut p = crate::legend::LegendParty::new(42, roster, 2, true).unwrap();
        p.set_scrolls_for_fixture(slots.map(|id| (!id.is_empty()).then_some(id)));
        (b, p)
    }

    #[test]
    fn astral_only_scrolls_are_unavailable_when_only_minions_remain() {
        let ids = [
            "SPELL_CHILL",
            "SPELL_DEMOLISH",
            "SPELL_HUNT",
            "SPELL_TRAP",
            "SPELL_DEADEYE",
            "SPELL_INCINERATE",
            "SPELL_CHALLENGE_1",
            "SPELL_CONSUME",
        ];
        let (mut b, _) = scroll_fixture_env([""; 4]);
        let tile = b.units[PARTY_SIZE].tile;
        for unit in &mut b.units[PARTY_SIZE..] {
            unit.health = 0;
        }
        b.units.push(LegendUnit::new(Job::BombMinion, tile, 1));
        for id in ids {
            // A secondary cast may run before the outer event settles victory.
            assert_eq!(b.outcome, Outcome::Ongoing);
            assert!(!b.can_cast_scroll(id), "{id}");
            let mut pending = b.clone();
            let rng_before = pending.rng;
            let xp_before = pending.extra_xp;
            pending.cast_scroll(id);
            assert_eq!(pending.rng, rng_before, "{id}");
            assert_eq!(pending.units.last().unwrap().health, 1, "{id}");
            assert_eq!(pending.extra_xp, xp_before, "{id}");
        }
    }

    #[test]
    fn lightning_bolt_rechecks_adjacency_when_a_queued_cast_resolves() {
        let ids = ["SPELL_LIGHTNING_BOLT", "SPELL_LIGHTNING_BOLT_2"];
        let (mut b, p) = scroll_fixture_env([ids[0], ids[1], "", ""]);
        let astral = PARTY_SIZE;
        for unit in &mut b.units[astral + 1..] {
            unit.health = 0;
        }
        let occupied_champions = b.units[..PARTY_SIZE]
            .iter()
            .fold(0, |mask, unit| mask | (1 << unit.tile));
        let candidates = !b.blocked & !occupied_champions;
        let isolated = BitIndexes(candidates & !b.champion_neighbors())
            .find(|&tile| tile < TILE_COUNT)
            .unwrap();
        let adjacent = BitIndexes(candidates & b.champion_neighbors())
            .next()
            .unwrap();
        b.units[astral].tile = isolated as u8;
        for idx in p.scroll_ids().iter().flatten() {
            assert!(b.can_cast_scroll_idx(*idx));
        }
        b.units[astral].tile = adjacent as u8;
        let health = b.units[astral].health;
        for (id, idx) in ids.into_iter().zip(p.scroll_ids().iter().flatten()) {
            assert!(!b.can_cast_scroll_idx(*idx), "{id}");
            let rng_before = b.rng;
            b.cast_scroll(id);
            assert_eq!(b.units[astral].health, health, "{id}");
            assert_eq!(b.rng, rng_before, "{id}");
            assert_eq!(b.last_scroll, Some(id));
        }
    }

    fn replay_fixture(source: &str, scroll_ids: [&'static str; 4], sacred_flame: bool) {
        let oracle: Value = serde_json::from_str(source).unwrap();
        let (mut b, mut p) = scroll_fixture_env(scroll_ids);
        if sacred_flame {
            b.summons
                .set_slot(8, Some(super::super::summon::ShiftSkill::SacredFlame));
        }
        if oracle.get("mark").is_some() && oracle.get("case").is_none() {
            b.passives.0 |= P_WAR_CRY;
            b.units[1].health -= 3;
            b.units[3].health = 2;
            b.units[4].health = 3;
            b.units[4].protect = true;
        }
        if oracle.get("extra_xp").is_some() && oracle.get("case").is_none() {
            (
                b.units[0].fatigue,
                b.units[0].protect,
                b.units[1].confuse,
                b.units[1].poison,
            ) = (true, true, true, true);
        }
        match oracle["case"].as_str() {
            Some(c) if c.starts_with("finishers") => {
                b.passives.0 |= P_WAR_CRY;
                (b.units[0].health, b.units[1].health, b.units[3].health) = (4, 3, 1);
            }
            Some("drain") => {
                b.units[1].health = 4;
                b.passives.0 |= P_WAR_CRY;
            }
            Some("mirror") => {
                b.units[0].health = 7;
                b.summons
                    .set_slot(0, Some(super::super::summon::ShiftSkill::Glide));
            }
            Some("mending") => {
                b.units[0].health -= 3;
                b.units[1].health -= 5;
                b.units[3].health -= 1;
                b.units[0].poison = true;
            }
            Some("frost") => {
                b.passives.0 |= P_WAR_CRY;
                (b.units[0].health, b.units[3].health, b.units[3].protect) = (6, 3, true);
            }
            Some("target") => {
                b.passives.0 |= P_WAR_CRY;
                b.units[3].health = 5;
            }
            _ => {}
        }
        for ((frame, scroll), detail) in oracle["frame"]
            .as_array()
            .unwrap()
            .iter()
            .zip(oracle["scroll"].as_array().unwrap())
            .zip(oracle["scroll_detail"].as_array().unwrap())
        {
            let idx = format!("{} {}", oracle["case"], frame[1]);
            if let Some(a) = frame[3].as_u64().map(|a| a as u16) {
                let basic = b.legal_actions();
                let legal: Vec<_> = basic
                    .iter()
                    .chain(p.scrolls().iter().enumerate().filter_map(|(s, sp)| {
                        sp.filter(|id| b.can_cast_scroll(id))
                            .map(|_| LEGEND_CAST_SCROLL + s as u16)
                    }))
                    .chain(b.summon_actions(basic))
                    .collect();
                assert_eq!(json!(legal), frame[2], "{idx}");
                if a >= crate::legend::LEGEND_CAST_SUMMON {
                    b.cast_summon(a).unwrap();
                } else if let Some(s) = a.checked_sub(LEGEND_CAST_SCROLL) {
                    p.cast_battle_scroll(&mut b, usize::from(s));
                } else {
                    b.step(a).unwrap();
                }
            }
            assert_frame(&b, frame, ExtraFmt::Full, &idx);
            assert_eq!(json!(p.scrolls()), scroll[2], "{idx}");
            let (fi, n, c) = (
                (frame[1].as_i64().unwrap() + 1) as usize,
                frame[4][4].as_array().unwrap().len(),
                &b.units[..PARTY_SIZE],
            );
            if let Some(v) = oracle.get("extra_xp") {
                assert_eq!(json!(b.extra_xp), v[fi][1], "XP {idx}");
            }
            if let Some(v) = oracle.get("status") {
                assert_eq!(
                    json!(
                        b.units[..n]
                            .iter()
                            .map(|u| json!([u.revenge, u.poison, u.protect]))
                            .collect::<Vec<_>>()
                    ),
                    v[fi][1],
                    "status {idx}"
                );
                assert_eq!(
                    json!(
                        b.living_soul()
                            .into_iter()
                            .map(|i| json!([b.units[i].mark, b.units[i].rebirth]))
                            .collect::<Vec<_>>()
                    ),
                    v[fi][2],
                    "Soul {idx}"
                );
            }
            for (k, actual, col) in [
                (
                    "speed",
                    json!(c.iter().map(|u| u.speed_up).collect::<Vec<_>>()),
                    2,
                ),
                (
                    "mark",
                    json!(b.units[..n].iter().map(|u| u.mark).collect::<Vec<_>>()),
                    1,
                ),
                (
                    "confuse",
                    json!(c.iter().map(|u| u.confuse).collect::<Vec<_>>()),
                    1,
                ),
                (
                    "revenge",
                    json!(b.units[..n].iter().map(|u| u.revenge).collect::<Vec<_>>()),
                    1,
                ),
            ] {
                if let Some(v) = oracle.get(k) {
                    assert_eq!(actual, v[fi][col], "{k} {idx}");
                }
            }
            for (actual, exp) in [
                (
                    json!(c.iter().map(|u| u.protect).collect::<Vec<_>>()),
                    &scroll[3],
                ),
                (
                    json!(c.iter().map(|u| u.haste).collect::<Vec<_>>()),
                    &scroll[4],
                ),
                (
                    json!(c.iter().map(|u| u.lunge).collect::<Vec<_>>()),
                    &detail[2],
                ),
                (
                    json!(c.iter().map(|u| u.fatigue).collect::<Vec<_>>()),
                    &detail[3],
                ),
                (json!(b.living_move_order().next().unwrap_or(0)), &detail[1]),
            ] {
                assert_eq!(&actual, exp, "{idx}");
            }
        }
    }
}
