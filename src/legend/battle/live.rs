//! Reconstruct a decision, without drawing opening rewards or firing start events.
use super::{
    BattlePassives, BattleSummons, Job, LegendBattle, LegendParty, LegendUnit, ShiftSkill,
};
use crate::MAX_MOVE_RANGE;
use crate::legend::camp::snap::spell_id;
use crate::legend::campaign::SUMMON_SLOTS_PER_CHAMPION;

fn flag(value: i32) -> Option<bool> {
    match value {
        0 => Some(false),
        1 => Some(true),
        _ => None,
    }
}

fn role(value: i32) -> Option<Option<usize>> {
    match value {
        0 => Some(None),
        1..=3 => Some(Some(value as usize - 1)),
        _ => None,
    }
}

impl LegendUnit {
    fn restore_modifiers(&mut self, row: &[i32; 20], earth_count: u16) -> Option<()> {
        self.protect = flag(row[0])?;
        self.fatigue = flag(row[1])?;
        self.curse = flag(row[2])?;
        self.poison = flag(row[3])?;
        self.confuse = flag(row[4])?;
        self.rebirth = flag(row[5])?;
        self.speed_up = row[6].try_into().ok()?;
        self.mark = row[7].try_into().ok()?;
        self.damage_up = row[8].try_into().ok()?;
        self.damage_down = row[9].try_into().ok()?;
        self.activated = flag(row[10])?;
        self.lunge = flag(row[11])?;
        self.haste = row[12].try_into().ok()?;
        self.ignore_obstacles = flag(row[13])?;
        // -1 means unavailable. Explicit zero is an override, not a missing value.
        if row[14] != -1 {
            self.skill_damage_1_bonus = row[14].try_into().ok()?;
        }
        if row[15] != -1 {
            self.skill_damage_2_bonus = row[15].try_into().ok()?;
        }
        if row[16] != -1 {
            self.summons_repeatable = flag(row[16])?;
        }
        if row[17] != -1 {
            self.execute_threshold_bonus = row[17].try_into().ok()?;
        }
        // The wire reports effective max HP. Earth HP is the one component
        // the simulator adds at read time; health_up is already in the base.
        self.earth_health = match row[18] {
            -1 if self.health != 0 && self.job.is_astral() => earth_count,
            -1 => 0,
            n => n.try_into().ok()?,
        };
        self.max_health = self.max_health.checked_sub(self.earth_health)?;
        if row[19] != -1 {
            self.health_up = row[19].try_into().ok()?;
        }
        Some(())
    }
}

impl LegendBattle {
    fn restore_upgrade_history(&mut self, bits: i32) -> Option<()> {
        // Wire order is independent of the equipped order and simulator slots.
        const IDS: [&str; 9] = [
            "RECALL",
            "LIBRARY_OBELISK",
            "WEATHERVANE",
            "TINKER_TOOLS",
            "ZEAL",
            "ICE_WITCH",
            "MEDITATION",
            "OASIS_CRYSTAL",
            "UNLEASH",
        ];
        if !(0..1 << IDS.len()).contains(&bits) {
            return None;
        }
        for (entry, memory) in self.upgrades.entries().iter().zip(&mut self.upgrade_memory) {
            let id = entry.id();
            let Some(bit) = IDS.iter().position(|&name| name == id) else {
                continue;
            };
            if bits & (1 << bit) != 0 {
                match id {
                    "RECALL" => memory.scratch = 1,
                    "TINKER_TOOLS" => memory.turn_flags |= 2,
                    _ => memory.turn_flags |= 1,
                }
            }
        }
        Some(())
    }

    pub(in crate::legend) fn install_live_party(
        &mut self,
        party: &LegendParty,
        codes: [[i16; SUMMON_SLOTS_PER_CHAMPION]; 3],
    ) -> Option<()> {
        if self.units[..3].iter().map(|u| u.job_id()).ne(party.jobs())
            || self.units[3..]
                .iter()
                .any(|u| u.job.champion_role().is_some())
        {
            return None;
        }
        self.summons = BattleSummons::from_live(codes, 0, 0, 0, 0)?;
        self.passives = BattlePassives::from_party(party);
        // Derive abilities just as at battle creation (including on a now-dead
        // hero), then put back the *observed* HP, already inclusive of upgrades.
        let hp =
            std::array::from_fn::<_, 3, _>(|i| (self.units[i].health, self.units[i].max_health));
        for (i, u) in self.units[..3].iter_mut().enumerate() {
            u.health = self.board.max_hp[i].into();
            u.max_health = u.health;
        }
        self.install_upgrades(party);
        for (u, observed) in self.units[..3].iter_mut().zip(hp) {
            (u.health, u.max_health) = observed;
        }
        self.turn_start_health = hp.map(|(health, _)| health);
        Some(())
    }

    pub(in crate::legend) fn calibrate_live_range(&mut self, i: usize, (range, bonus): (u8, i16)) {
        // Preserve a known static bonus when the observed range was capped.
        self.units[i].move_range_bonus = bonus;
        if (1..=MAX_MOVE_RANGE as u8).contains(&range) && self.champion_move_range(i) != range {
            let u = &mut self.units[i];
            let residual = i32::from(range) - i32::from(self.board.move_range[i])
                + i32::from(u.fatigue)
                - i32::from(u.haste)
                - i32::from(u.speed_up);
            u.move_range_bonus = residual.max(i32::from(i16::MIN)) as i16;
        }
    }

    pub(in crate::legend) fn restore_live_state(
        &mut self,
        party: &mut LegendParty,
        state: &[i32; 40],
        units: &[[i32; 20]],
        ranges: [(u8, i16); 3],
    ) -> Option<()> {
        // Refreshing a free action can make this negative. Leave headroom for
        // both increments and chained refunds throughout live search.
        if units.len() != self.units.len() || state[0].checked_abs()? > i32::MAX - 65_536 {
            return None;
        }
        self.actions = state[0];
        self.restore_upgrade_history(state[33])?;
        self.overkill = state[1].try_into().ok()?;
        self.extra_xp = state[2].try_into().ok()?;
        self.minions_killed = state[3].try_into().ok()?;
        self.last_scroll_code = state[4].try_into().ok()?;
        self.last_scroll = match self.last_scroll_code {
            0 => None,
            code => Some(spell_id(u8::try_from(code.checked_sub(1)?).ok()?)?),
        };
        self.party_level = match state[6] {
            0 => party.level(),
            level @ 1..=7 => level as u8,
            _ => return None,
        };
        party.set_live_level(self.party_level);

        let earth_count = self
            .units
            .iter()
            .filter(|u| u.job == Job::EarthMinion && u.health != 0)
            .count() as u16;
        for (unit, row) in self.units.iter_mut().zip(units) {
            unit.restore_modifiers(row, earth_count)?;
        }
        let mut recent_usage = 0;
        for (i, range) in ranges.into_iter().enumerate() {
            self.calibrate_live_range(i, range);
            let actor = role(state[8 + i])?;
            let slot = match state[30 + i] {
                0 => None,
                value @ 1..=12 => {
                    let slot = value as usize - 1;
                    if slot / SUMMON_SLOTS_PER_CHAMPION != actor? || state[15 + slot] == 0 {
                        return None;
                    }
                    recent_usage |= 1 << slot;
                    Some(slot)
                }
                _ => return None,
            };
            self.recent_movers[i] = actor.map(|actor| (actor, slot));
            self.turn_start_health[i] = state[11 + i].try_into().ok()?;
        }

        let temporary = state[14].try_into().ok()?;
        let mut codes = [[0; SUMMON_SLOTS_PER_CHAMPION]; 3];
        for (dst, &code) in codes.iter_mut().flatten().zip(&state[15..27]) {
            *dst = i16::try_from(code).ok()?;
        }
        self.summons = BattleSummons::from_live(
            codes,
            temporary,
            state[7].try_into().ok()?,
            if state[27] == -1 {
                recent_usage
            } else {
                state[27]
            },
            state[28],
        )?;
        party.set_live_summons(codes, temporary)?;

        let actor = role(state[29])?;
        match i16::try_from(state[5]).ok()? {
            0 => (),
            code if code > 0 => {
                let owner = self.units[..3]
                    .iter()
                    .position(|u| u.job.champion_code() == code)?;
                if actor.is_some_and(|a| a != owner) {
                    return None;
                }
                self.summons
                    .record_skill(ShiftSkill::Basic(self.basic_skill(owner)));
            }
            code => {
                let skill = ShiftSkill::from_live_code(code.checked_neg()?)?;
                self.summons.record_skill(skill);
                // Reflection can clear a summon move from the history. Only
                // associate the newest mover with a slot we can identify.
                if let Some(actor) = actor
                    && self.recent_movers[0] == Some((actor, None))
                    && let Some(slot) = self.summons.unique_slot(actor, skill)
                    && self.summons.used_this_turn(slot)
                {
                    self.recent_movers[0] = Some((actor, Some(slot)));
                }
            }
        }
        Some(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::TILE_COUNT;
    use crate::legend::battle::{frame_check::draft_campaign, job_code_of};
    use crate::legend::camp::{scroll_code, summon_code};
    use crate::legend::{
        LEGEND_CAST_SCROLL, LEGEND_CAST_SUMMON, LEGEND_FULL_ACTIONS, LEGEND_FULL_OBS,
        LEGEND_PREVIEW_DIM, LegendCampaign, LivePosition, LiveUnit,
    };

    const TEAM: [&str; 3] = ["TEMPLAR_JOB", "ORACLE_JOB", "GLADIATOR_JOB"];

    fn observe(c: &LegendCampaign) -> [i16; LEGEND_FULL_OBS] {
        let mut obs = [0; LEGEND_FULL_OBS];
        c.write_full_observation(&mut obs);
        obs
    }

    // Project only the live contract, without importing a simulator snapshot.
    fn project(c: &LegendCampaign) -> (LegendCampaign, [i32; 40], Vec<[i32; 20]>) {
        let b = c.battle();
        let party = c.party().unwrap();
        let obs = observe(c);
        let equipped: Vec<_> = obs[245..259]
            .chunks_exact(2)
            .filter(|pair| pair[0] != 0)
            .map(|pair| (pair[0], pair[1]))
            .collect();
        let units: Vec<_> = b
            .units()
            .iter()
            .map(|u| LiveUnit {
                job_id: u.job_id(),
                tile: u.tile,
                health: u.health,
                max_health: u.max_health(),
                used: u.used,
                revenge: u.revenge,
            })
            .collect();
        let mut live = LegendCampaign::from_live(LivePosition {
            scenario_index: obs[3] as u16,
            units: &units,
            turn: b.turn as u16,
            blocked: b.blocked,
            party_jobs: party.jobs(),
            leader: party.leader(),
            xp: c.progress().xp(),
            minion_job_code: b.minion_job.map(job_code_of),
            minions_per_turn: b.minions_per_turn,
            summon_codes: std::array::from_fn(|i| std::array::from_fn(|j| obs[233 + i * 4 + j])),
            equipped: &equipped,
            scroll_codes: obs[229..233].try_into().unwrap(),
            ..LivePosition::default()
        })
        .unwrap();
        for (i, u) in b.units[..3].iter().enumerate() {
            live.set_live_movement(
                i,
                b.champion_move_range(i),
                u8::from(u.fatigue),
                u.haste.min(255) as u8,
            );
        }
        let mut state = [0; 40];
        state[..7].copy_from_slice(&[
            b.actions,
            b.overkill as i32,
            b.extra_xp as i32,
            b.minions_killed.into(),
            obs[447].into(),
            obs[443].into(),
            b.party_level.into(),
        ]);
        for i in 0..3 {
            state[8 + i] = obs[273 + i].into();
            state[11 + i] = b.turn_start_health[i].into();
            state[30 + i] = b.recent_movers[i]
                .and_then(|(_, slot)| slot)
                .map_or(0, |slot| slot as i32 + 1);
        }
        let mut temporary = [0; 12];
        b.write_temporary_summons(&mut temporary);
        for i in 0..12 {
            state[7] |= i32::from(b.summon_spent(i)) << i;
            state[14] |= i32::from(temporary[i] != 0) << i;
            state[15 + i] = obs[233 + i].into();
            state[27] |= i32::from(b.summons.used_this_turn(i)) << i;
        }
        state[28] = -1;
        state[29] = state[8];
        let rows = b
            .units
            .iter()
            .map(|u| {
                [
                    u.protect.into(),
                    u.fatigue.into(),
                    u.curse.into(),
                    u.poison.into(),
                    u.confuse.into(),
                    u.rebirth.into(),
                    u.speed_up.into(),
                    u.mark.into(),
                    u.damage_up.into(),
                    u.damage_down.into(),
                    u.activated.into(),
                    u.lunge.into(),
                    u.haste.into(),
                    u.ignore_obstacles.into(),
                    -1,
                    -1,
                    -1,
                    -1,
                    u.earth_health.into(),
                    u.health_up.into(),
                ]
            })
            .collect();
        (live, state, rows)
    }

    fn check_projection(c: &LegendCampaign) -> LegendCampaign {
        let (mut live, state, rows) = project(c);
        assert!(live.restore_live_state(&state, &rows));
        assert_eq!(observe(&live), observe(c));
        assert_eq!(
            live.party().unwrap().equipped(),
            c.party().unwrap().equipped()
        );
        assert_eq!(
            live.party().unwrap().summons(),
            c.party().unwrap().summons()
        );
        assert_eq!(live.battle().scroll_inventory, c.battle().scroll_inventory);
        assert_eq!(live.battle().units(), c.battle().units());
        let outputs = |campaign: &LegendCampaign| {
            let mut mask = [0; LEGEND_FULL_ACTIONS.div_ceil(8)];
            let mut previews = vec![0; LEGEND_FULL_ACTIONS * LEGEND_PREVIEW_DIM];
            campaign.write_packed_mask_msb(&mut mask);
            campaign.write_battle_previews(&mut previews);
            (mask, previews)
        };
        let (mask, previews) = outputs(c);
        let (restored_mask, restored_previews) = outputs(&live);
        assert_eq!(restored_mask, mask);
        for action in 0..LEGEND_FULL_ACTIONS {
            let row = action * LEGEND_PREVIEW_DIM..(action + 1) * LEGEND_PREVIEW_DIM;
            assert_eq!(
                restored_previews[row.clone()],
                previews[row],
                "action {action}"
            );
        }
        live
    }

    #[test]
    fn full_projection_and_next_wave_match_with_aligned_rng() {
        for (team, leader) in [
            (TEAM, 0),
            (["BOMBARD_JOB", "DRUID_JOB", "HUNTER_JOB"], 0),
            (["BASTION_JOB", "ACOLYTE_JOB", "ARCHITECT_JOB"], 1),
            (["TYRANT_JOB", "SORCERER_JOB", "BUTCHER_JOB"], 2),
        ] {
            let mut c = draft_campaign(42, team, leader);
            let mut live = check_projection(&c);
            assert!(live.legal_actions().any(|a| a >= LEGEND_CAST_SUMMON));
            c.opening_fixture_parts().1.resample_tactical_rng(9);
            live.opening_fixture_parts().1.resample_tactical_rng(9);
            c.step(0).unwrap();
            live.step(0).unwrap();
            assert_eq!(live.battle().units(), c.battle().units());
            assert_eq!(observe(&live), observe(&c));
        }
    }

    #[test]
    fn midturn_projection_includes_status_history_and_counters() {
        let mut c = draft_campaign(42, TEAM, 0);
        let action = c
            .legal_actions()
            .find(|a| *a >= LEGEND_CAST_SUMMON)
            .unwrap();
        c.step(action).unwrap();
        let b = c.opening_fixture_parts().1;
        b.recent_movers[1] = Some((2, None));
        b.recent_movers[2] = Some((1, None));
        b.units[1].haste = 2;
        b.units[1].lunge = true;
        b.units[1].speed_up = 1;
        b.units[1].fatigue = true;
        b.units[2].haste = 300;
        let enemy = &mut b.units[3];
        enemy.mark = 2;
        enemy.protect = true;
        enemy.poison = true;
        enemy.curse = true;
        enemy.confuse = true;
        enemy.rebirth = true;
        enemy.activated = true;
        enemy.damage_up = 3;
        enemy.damage_down = 1;
        enemy.earth_health = 1;
        enemy.health_up = 2;
        b.extra_xp = 42;
        b.minions_killed = 5;
        b.overkill = 7;
        b.last_scroll = Some("SPELL_LUNGE");
        b.last_scroll_code = scroll_code("SPELL_LUNGE");
        let live = check_projection(&c);
        assert_eq!(live.battle().recent_movers, c.battle().recent_movers);
        assert_eq!(live.battle().last_scroll, Some("SPELL_LUNGE"));
        assert!(live.battle().summon_spent(0));
    }

    #[test]
    fn free_glide_then_psychic_whip_restores_negative_actions() {
        let mut c = draft_campaign(42, TEAM, 0);
        let (party, battle) = c.opening_fixture_parts();
        party.set_scrolls_for_fixture([Some("SPELL_PSYCHIC_WHIP"), None, None, None]);
        party.add_summon_for_fixture(2, "SKILL_GLIDE");
        assert!(battle.summons.add_for_upgrade(2, "SKILL_GLIDE"));
        battle.sync_scroll_inventory(party);
        let glide = c
            .legal_actions()
            .find(|&a| usize::from(a) >= usize::from(LEGEND_CAST_SUMMON) + 8 * TILE_COUNT)
            .unwrap();
        c.step(glide).unwrap();
        c.step(LEGEND_CAST_SCROLL).unwrap();
        assert_eq!(c.battle().actions(), -1);
        let (mut live, state, rows) = project(&c);
        assert!(live.restore_live_state(&state, &rows));
        assert_eq!(observe(&live)[7], -1);
    }

    #[test]
    fn reflection_clears_older_summon_but_keeps_newer_basic() {
        let mut c = draft_campaign(42, TEAM, 0);
        c.opening_fixture_parts().0.set_scrolls_for_fixture([
            Some("SPELL_REFLECTION"),
            None,
            None,
            None,
        ]);
        let (mut live, mut state, rows) = project(&c);
        state[8..11].copy_from_slice(&[2, 1, 3]);
        state[31] = 1;
        state[7] = 1;
        state[27] = -1;
        assert!(live.restore_live_state(&state, &rows));
        assert!(live.battle().summons.used_this_turn(0));
        assert_eq!(&observe(&live)[273..276], &[2, 1, 3]);
        live.step(LEGEND_CAST_SCROLL).unwrap();
        assert_eq!(&observe(&live)[273..276], &[2, 0, 0]);
    }

    #[test]
    fn restored_recall_persists_but_obelisk_resets_next_turn() {
        use crate::legend::upgrades::UpgradeEvent;
        let cast = || UpgradeEvent::SpellCast {
            spell: "SPELL_BARRAGE",
            power: 1,
            dealt_damage: false,
            deaths: 0,
            damaged: vec![],
            astral_hits: 0,
            empty_scroll_slot: true,
        };
        for (mage, id, bit) in [
            ("ORACLE_JOB", "RECALL", 0),
            ("SORCERER_JOB", "LIBRARY_OBELISK", 1),
        ] {
            let mut c = draft_campaign(42, [TEAM[0], mage, TEAM[2]], 0);
            c.opening_fixture_parts().0.equip_for_fixture(mage, id);
            let (mut live, mut state, rows) = project(&c);
            state[33] = 1 << bit;
            assert!(live.restore_live_state(&state, &rows));
            let battle = live.opening_fixture_parts().1;
            assert!(!battle.dispatch_upgrade_event(cast()), "{id}");
            battle.start_turn_for_fixture();
            assert_eq!(
                battle.dispatch_upgrade_event(cast()),
                id == "LIBRARY_OBELISK",
                "{id}"
            );
        }
    }

    #[test]
    fn reflection_refreshes_temporary_slots_and_invalidates_recent_summon() {
        let mut c = draft_campaign(42, TEAM, 0);
        c.opening_fixture_parts().0.set_scrolls_for_fixture([
            Some("SPELL_REFLECTION"),
            None,
            None,
            None,
        ]);
        let (mut live, mut state, rows) = project(&c);
        let slot = 7;
        state[15 + slot] = summon_code("SKILL_BLINK_STRIKE").into();
        state[5] = -state[15 + slot];
        state[8] = 2;
        state[29] = 2;
        for i in [7, 14, 27, 28] {
            state[i] = 1 << slot;
        }
        assert!(live.restore_live_state(&state, &rows));
        assert!(live.party().unwrap().summons()[1].is_empty());
        let cast = |a: &u16| usize::from(*a) >= usize::from(LEGEND_CAST_SUMMON) + slot * TILE_COUNT;
        assert!(!live.legal_actions().any(|a| cast(&a)));
        assert_eq!(observe(&live)[273], 2);
        live.step(LEGEND_CAST_SCROLL).unwrap();
        assert_eq!(observe(&live)[273], 0);
        assert!(!live.battle().summons.has_used_summon(1));
        let action = live.legal_actions().find(cast).unwrap();
        live.step(action).unwrap();
        assert!(live.battle().summon_spent(slot));
    }

    #[test]
    fn upgraded_basic_is_executable_history_and_unknown_bonuses_are_derived() {
        let mut c = draft_campaign(42, TEAM, 0);
        let party = c.opening_fixture_parts().0;
        party.equip_for_fixture(TEAM[0], "FLAMETONGUE");
        party.equip_for_fixture(TEAM[1], "DREAMCATCHER");
        let (mut live, mut state, mut rows) = project(&c);
        state[5] = 11;
        state[6] = 5;
        state[29] = 1;
        state[19] = summon_code("SKILL_TIME_LOOP").into();
        rows[2][14..18].copy_from_slice(&[3, 4, 0, 2]);
        assert!(live.restore_live_state(&state, &rows));
        let b = live.battle();
        assert_eq!(b.party_level, 5);
        assert_eq!(live.party().unwrap().level(), 5);
        let copied = b.summons.effective_skill(ShiftSkill::TimeLoop);
        assert_eq!(copied, ShiftSkill::Basic(b.basic_skill(0)));
        assert_eq!(b.basic_skill(0).upgrade, Some("FLAMETONGUE"));
        assert!(b.units[0].summons_repeatable && b.units[1].summons_repeatable);
        let u = b.units[2];
        assert!(!u.summons_repeatable);
        assert_eq!(
            (
                u.skill_damage_1_bonus,
                u.skill_damage_2_bonus,
                u.execute_threshold_bonus
            ),
            (3, 4, 2)
        );
        let action = live
            .legal_actions()
            .find(|&a| usize::from(a) >= usize::from(LEGEND_CAST_SUMMON) + 4 * TILE_COUNT)
            .unwrap();
        live.step(action).unwrap();
        assert!(!live.battle().summon_spent(4));
    }

    #[test]
    fn passive_and_upgrade_hooks_fire_next_turn_without_replaying_setup() {
        let team = ["BOMBARD_JOB", "DRUID_JOB", "BUTCHER_JOB"];
        let mut c = draft_campaign(42, team, 0);
        let (party, battle) = c.opening_fixture_parts();
        for (role, id) in [
            (0, "HEAVYWEIGHT"),
            (0, "MUNITIONS_CACHE"),
            (1, "DRYAD"),
            (2, "GLOOM"),
        ] {
            party.equip_for_fixture(team[role], id);
        }
        battle.install_upgrades(party);
        battle.units[0].health -= 1;
        let mut live = check_projection(&c);
        let b = live.battle();
        assert!(b.units[1].skill_damage_1_bonus > 0);
        assert!(b.units[2].execute_threshold_bonus > 0);
        assert!(b.bomb_damage_bonus > 0);
        assert_eq!(b.bomb_damage_bonus, c.battle().bomb_damage_bonus);
        let bombs = |b: &LegendBattle| b.units.iter().filter(|u| u.job == Job::BombMinion).count();
        let before = bombs(b);
        for game in [&mut c, &mut live] {
            let battle = game.opening_fixture_parts().1;
            battle.resample_tactical_rng(17);
            battle.start_turn_for_fixture();
        }
        assert_eq!(live.battle().units(), c.battle().units());
        assert!(bombs(live.battle()) > before + 1);
    }

    #[test]
    fn invalid_extension_does_not_partially_mutate_live_state() {
        let c = draft_campaign(42, TEAM, 0);
        let (mut live, state, rows) = project(&c);
        let before = observe(&live);
        assert!(!live.restore_live_state(&state[..39], &rows));
        assert!(!live.restore_live_state(&state, &rows[1..]));
        for (index, value) in [
            (0, i32::MIN),
            (0, i32::MAX),
            (4, 999),
            (5, -32768),
            (7, 4096),
            (9, 4),
            (16, -1),
            (27, -2),
            (29, 4),
            (30, 13),
            (31, 1),
            (33, 512),
        ] {
            let mut bad = state;
            bad[0] = 100;
            bad[index] = value;
            assert!(!live.restore_live_state(&bad, &rows));
            assert_eq!(observe(&live), before);
        }
        assert!(live.restore_live_state(&state, &rows));
    }
}
