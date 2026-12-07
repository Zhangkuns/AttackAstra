use super::passives::PassiveDamage;
use super::{Job, LegendBattle, LegendParty, Outcome, PARTY_SIZE};
use crate::MAX_MOVE_RANGE;
use crate::legend::LEGEND_CAST_SUMMON;
use crate::legend::camp::summon_code;
use crate::legend::campaign::{SUMMON_SLOTS, SUMMON_SLOTS_PER_CHAMPION};
use crate::rng::Pcg32;
use crate::{BitIndexes, LegalActions, StepError, TILE_COUNT};

// Keep both directions of the external skill identifier mapping in one table.
macro_rules! shift_skills {
    ($($variant:ident => $id:literal),+ $(,)?) => {
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        pub(super) enum ShiftSkill {
            Basic(super::BasicSkill),
            $($variant),+
        }

        impl ShiftSkill {
            fn from_id(id: &str) -> Option<Self> {
                match id {
                    $($id => Some(Self::$variant),)+
                    _ => None,
                }
            }

            pub(super) fn summon_id(self) -> Option<&'static str> {
                match self {
                    Self::Basic(_) => None,
                    $(Self::$variant => Some($id),)+
                }
            }
        }
    };
}

shift_skills! {
    TimeLoop => "SKILL_TIME_LOOP",
    Epiphany => "SKILL_EPIPHANY",
    Siphon => "SKILL_SIPHON",
    ClusterBomb => "SKILL_CLUSTER_BOMB",
    Earthshaker => "SKILL_EARTHSHAKER",
    OpenTheGate => "SKILL_OPEN_THE_GATE",
    ReversePolarity => "SKILL_REVERSE_POLARITY",
    Pursuit => "SKILL_PURSUIT",
    DestinyChain => "SKILL_DESTINY_CHAIN",
    Doom => "SKILL_DOOM",
    BloodRite => "SKILL_BLOOD_RITE",
    Rescue => "SKILL_RESCUE",
    SacredFlame => "SKILL_SACRED_FLAME",
    Judgement => "SKILL_JUDGEMENT",
    BlindingLight => "SKILL_BLINDING_LIGHT",
    HeavensSpear => "SKILL_HEAVENS_SPEAR",
    PlaneShift => "SKILL_PLANE_SHIFT",
    BornAgain => "SKILL_BORN_AGAIN",
    HopesReturn => "SKILL_HOPES_RETURN",
    MomentOfPeace => "SKILL_MOMENT_OF_PEACE",
    MercyAndFury => "SKILL_MERCY_AND_FURY",
    ValiantDive => "SKILL_VALIANT_DIVE",
    WonderGuard => "SKILL_WONDER_GUARD",
    Intercession => "SKILL_INTERCESSION",
    SkySplitter => "SKILL_SKY_SPLITTER",
    TempestCoil => "SKILL_TEMPEST_COIL",
    Twister => "SKILL_TWISTER",
    BlinkStrike => "SKILL_BLINK_STRIKE",
    Doppelganger => "SKILL_DOPPELGANGER",
    PhaseLeap => "SKILL_PHASE_LEAP",
    VortexPoint => "SKILL_VORTEX_POINT",
    Overgrowth => "SKILL_OVERGROWTH",
    Overwhelm => "SKILL_OVERWHELM",
    Stampede => "SKILL_STAMPEDE",
    VerdantBlitz => "SKILL_VERDANT_BLITZ",
    SilentCall => "SKILL_SILENT_CALL",
    Glide => "SKILL_GLIDE",
    PerfectForm => "SKILL_PERFECT_FORM",
    Lightspeed => "SKILL_LIGHTSPEED",
    Bloodlust => "SKILL_BLOODLUST",
    Sharpen => "SKILL_SHARPEN",
    BurningDevotion => "SKILL_BURNING_DEVOTION",
    Capitalize => "SKILL_CAPITALIZE",
    Osmosis => "SKILL_OSMOSIS",
    SolarBlade => "SKILL_SOLAR_BLADE",
    Gambit => "SKILL_GAMBIT",
    Martyrdom => "SKILL_MARTYRDOM",
    ConsecrateSelf => "SKILL_CONSECRATE_SELF",
    Flagellation => "SKILL_FLAGELLATION",
    Stalk => "SKILL_STALK",
    FlashOfTalons => "SKILL_FLASH_OF_TALONS",
    PredatorRush => "SKILL_PREDATOR_RUSH",
    RazorWing => "SKILL_RAZOR_WING",
    Geomancy => "SKILL_GEOMANCY",
    CombatStudy => "SKILL_COMBAT_STUDY",
    Breakthrough => "SKILL_BREAKTHROUGH",
    AberrantGrowth => "SKILL_ABERRANT_GROWTH",
    Transfigure => "SKILL_TRANSFIGURE",
    InvitationBeyond => "SKILL_INVITATION_BEYOND",
    VoidLink => "SKILL_VOID_LINK",
    CircleOfLife => "SKILL_CIRCLE_OF_LIFE",
    CullTheWeak => "SKILL_CULL_THE_WEAK",
    DeathsEcho => "SKILL_DEATHS_ECHO",
    Gauntlet => "SKILL_GAUNTLET",
    Equalize => "SKILL_EQUALIZE",
    Totality => "SKILL_TOTALITY",
    Sanctuary => "SKILL_SANCTUARY",
    IronBody => "SKILL_IRON_BODY",
    Motherlode => "SKILL_MOTHERLODE",
    Terraform => "SKILL_TERRAFORM",
    Nothingness => "SKILL_NOTHINGNESS",
    Duplicate => "SKILL_DUPLICATE",
    ManaRift => "SKILL_MANA_RIFT",
    Reincarnate => "SKILL_REINCARNATE",
    Esoterica => "SKILL_ESOTERICA",
    SleightOfHand => "SKILL_SLEIGHT_OF_HAND",
    StutterStep => "SKILL_STUTTER_STEP",
    TemporalShunt => "SKILL_TEMPORAL_SHUNT",
}

impl ShiftSkill {
    pub(super) fn swaps_on_teleport(self) -> bool {
        matches!(
            self,
            Self::ReversePolarity | Self::BlinkStrike | Self::Doppelganger
        )
    }

    pub(super) fn teleports_to_empty(self) -> bool {
        matches!(self, Self::PlaneShift | Self::PhaseLeap | Self::VortexPoint)
    }

    fn copies_previous(self) -> bool {
        matches!(
            self,
            Self::TimeLoop | Self::StutterStep | Self::TemporalShunt
        )
    }

    fn is_repeatable(self) -> bool {
        matches!(
            self,
            Self::Lightspeed | Self::ConsecrateSelf | Self::Nothingness
        )
    }

    pub(super) fn crosses_obstacles(self) -> bool {
        matches!(
            self,
            Self::ClusterBomb
                | Self::Capitalize
                | Self::Geomancy
                | Self::IronBody
                | Self::Motherlode
                | Self::Terraform
        )
    }

    pub(super) fn is_free(self) -> bool {
        matches!(
            self,
            Self::Rescue
                | Self::SacredFlame
                | Self::ClusterBomb
                | Self::Pursuit
                | Self::MomentOfPeace
                | Self::ValiantDive
                | Self::PhaseLeap
                | Self::Glide
                | Self::PerfectForm
                | Self::Capitalize
                | Self::Osmosis
                | Self::Gambit
                | Self::Geomancy
        )
    }
}

#[derive(Clone, Copy, Default)]
pub(super) struct BattleSummons {
    equipped: [Option<ShiftSkill>; SUMMON_SLOTS],
    equipped_mask: u16,
    temporary: [i16; SUMMON_SLOTS],
    spent: u16,
    used_since_reflection: u16,
    used_this_turn: u16,
    last_skill: Option<ShiftSkill>,
    last_skill_code: i16,
}

impl BattleSummons {
    #[inline]
    pub(super) fn set_slot(&mut self, slot: usize, skill: Option<ShiftSkill>) {
        self.equipped[slot] = skill;
        if skill.is_some() {
            self.equipped_mask |= 1 << slot;
        } else {
            self.equipped_mask &= !(1 << slot);
        }
    }

    pub(super) fn used_this_turn(&self, slot: usize) -> bool {
        self.used_this_turn & (1 << slot) != 0
    }

    pub(super) fn reset_turn_usage(&mut self) {
        self.used_this_turn = 0;
    }

    pub(super) fn has_used_summon(&self, actor: usize) -> bool {
        self.used_since_reflection & (0xf << (actor * SUMMON_SLOTS_PER_CHAMPION)) != 0
    }

    pub(super) fn refresh_summons(&mut self, actor: usize) {
        let mask = 0xf << (actor * SUMMON_SLOTS_PER_CHAMPION);
        self.used_since_reflection &= !mask;
        self.used_this_turn &= !mask;
        self.spent &= !mask;
    }

    pub(super) fn effective_skill(&self, skill: ShiftSkill) -> ShiftSkill {
        if skill.copies_previous() {
            self.last_skill
                .filter(|&previous| previous != skill)
                .unwrap_or(skill)
        } else {
            skill
        }
    }

    pub(super) fn record_skill(&mut self, skill: ShiftSkill) {
        self.last_skill = Some(skill);
        self.last_skill_code = match skill {
            ShiftSkill::Basic(basic) => basic.job.champion_code(),
            other => -summon_code(other.summon_id().expect("summon ID")),
        };
    }

    pub(in crate::legend) fn skill_ids(&self, owner: usize) -> Vec<&'static str> {
        let start = owner * SUMMON_SLOTS_PER_CHAMPION;
        self.equipped[start..start + SUMMON_SLOTS_PER_CHAMPION]
            .iter()
            .flatten()
            .filter_map(|skill| skill.summon_id())
            .collect()
    }

    fn clear_slot_flags(&mut self, slot: usize) {
        self.temporary[slot] = 0;
        let bit = !(1 << slot);
        self.spent &= bit;
        self.used_this_turn &= bit;
        self.used_since_reflection &= bit;
    }

    pub(in crate::legend) fn add_for_upgrade(&mut self, owner: usize, id: &'static str) -> bool {
        let Some(skill) = ShiftSkill::from_id(id) else {
            return false;
        };
        let start = owner * SUMMON_SLOTS_PER_CHAMPION;
        for slot in start..start + SUMMON_SLOTS_PER_CHAMPION {
            if self.equipped[slot].is_none() {
                self.set_slot(slot, Some(skill));
                return true;
            }
        }
        false
    }

    pub(in crate::legend) fn replace_for_upgrade(
        &mut self,
        owner: usize,
        used: &'static str,
        new: &'static str,
    ) -> bool {
        let Some(replacement) = ShiftSkill::from_id(new) else {
            return false;
        };
        let start = owner * SUMMON_SLOTS_PER_CHAMPION;
        for slot in start..start + SUMMON_SLOTS_PER_CHAMPION {
            if self.equipped[slot].and_then(ShiftSkill::summon_id) == Some(used) {
                self.set_slot(slot, Some(replacement));
                self.clear_slot_flags(slot);
                return true;
            }
        }
        false
    }

    pub(in crate::legend) fn remove_for_upgrade(
        &mut self,
        owner: usize,
        used: &'static str,
    ) -> bool {
        let start = owner * SUMMON_SLOTS_PER_CHAMPION;
        for slot in start..start + SUMMON_SLOTS_PER_CHAMPION {
            if self.equipped[slot].and_then(ShiftSkill::summon_id) == Some(used) {
                self.set_slot(slot, None);
                self.clear_slot_flags(slot);
                return true;
            }
        }
        false
    }

    pub(super) fn mark_used(&mut self, slot: usize, selected: ShiftSkill) {
        self.used_since_reflection |= 1 << slot;
        self.used_this_turn |= 1 << slot;
        if !selected.is_repeatable() {
            self.spent |= 1 << slot;
        }
    }

    pub(super) fn from_party(party: &LegendParty, rng: &mut Pcg32) -> Self {
        let mut result = Self::default();
        for (owner, skills) in party.summons().iter().enumerate() {
            let base = owner * SUMMON_SLOTS_PER_CHAMPION;
            for (off, &id) in skills.iter().enumerate() {
                result.set_slot(base + off, ShiftSkill::from_id(id));
            }
        }
        let (opening, opening_len) = party.opening_summons(rng);
        for &(owner, index, id) in &opening[..opening_len] {
            let slot = owner * SUMMON_SLOTS_PER_CHAMPION + party.summons()[owner].len();
            assert!(party.summons()[owner].len() < SUMMON_SLOTS_PER_CHAMPION);
            result.set_slot(slot, ShiftSkill::from_id(id));
            result.temporary[slot] = index as i16 + 1;
        }
        result
    }
}

impl LegendBattle {
    pub(super) fn living_soul(&self) -> Option<usize> {
        self.units
            .iter()
            .position(|unit| unit.job == Job::SoulMinion && unit.health != 0)
    }

    pub(super) fn channel_soul(&mut self, health: u16) {
        if let Some(index) = self.living_soul() {
            let soul = &mut self.units[index];
            let gain = health.min(999 - soul.max_health);
            soul.max_health += gain;
            soul.health_up += gain;
            soul.health += gain;
        } else if let Some(tile) = self.pick_spawn_nearest_champions() {
            let index = self.spawn(Job::SoulMinion, tile, health);
            self.units[index].health_up = health;
        }
    }

    pub(super) fn soul_death_damage(&mut self, health: u16) -> PassiveDamage {
        if health == 0 || self.outcome != Outcome::Ongoing {
            return PassiveDamage::default();
        }
        let targets: Vec<_> = self
            .units
            .iter()
            .enumerate()
            .filter_map(|(index, unit)| {
                (unit.health != 0 && unit.job.is_astral()).then_some((index, health))
            })
            .collect();
        self.apply_event_damage(targets, false).0
    }

    pub(super) fn contextual_summon_damage(
        &self,
        skill: ShiftSkill,
        destination: usize,
        swaps: &[(usize, u16); MAX_MOVE_RANGE],
    ) -> [u16; TILE_COUNT] {
        let occupied = self.occupancy();
        let adjacent = self.board.neighbors[destination] & occupied;
        let rays = self.board.rays[destination] & occupied;
        let victims = |tiles: u32| {
            self.units
                .iter()
                .filter(move |unit| unit.health != 0 && tiles & (1 << unit.tile) != 0)
        };
        let mut damage = [0; TILE_COUNT];
        match skill {
            ShiftSkill::Intercession => {
                let amount = (8 / rays.count_ones().max(1)).max(1) as u16;
                for tile in BitIndexes(rays) {
                    damage[tile] = amount;
                }
            }
            ShiftSkill::SkySplitter => {
                for unit in victims(adjacent).filter(|unit| !unit.job.is_minion()) {
                    damage[usize::from(unit.tile)] = 5;
                }
            }
            ShiftSkill::TempestCoil => {
                for &(index, _) in swaps.iter().filter(|&&(index, _)| index != usize::MAX) {
                    damage[usize::from(self.units[index].tile)] = 2;
                }
                // Rogue impacts preserve movement order, including when the path has empty steps.
                if let Some(&(index, _)) = swaps.iter().rfind(|&&(index, _)| index != usize::MAX) {
                    damage[usize::from(self.units[index].tile)] = 6;
                }
            }
            ShiftSkill::Twister => {
                let hits = swaps.iter().filter_map(|&(index, _)| self.units.get(index));
                let highest = hits.clone().map(|unit| unit.health).max();
                let lowest = hits.clone().map(|unit| unit.health).min();
                for unit in hits {
                    let extreme = Some(unit.health) == highest || Some(unit.health) == lowest;
                    damage[usize::from(unit.tile)] = 1 + 5 * u16::from(extreme);
                }
            }
            ShiftSkill::BlinkStrike => {
                let swapped = &self.units[swaps[0].0];
                let amount = 2 + 3 * u16::from(rays & (1 << swapped.tile) != 0);
                for tile in BitIndexes(rays) {
                    damage[tile] = amount;
                }
            }
            ShiftSkill::VortexPoint => {
                let amount = 1 + adjacent.count_ones() as u16;
                for tile in BitIndexes(adjacent) {
                    damage[tile] = amount;
                }
            }
            ShiftSkill::Overgrowth => {
                let all_astrals = self.units.iter().all(|unit| {
                    !unit.job.is_astral() || unit.health == 0 || rays & (1 << unit.tile) != 0
                });
                let amount = rays.count_ones() as u16 * if all_astrals { 2 } else { 1 };
                for tile in BitIndexes(rays) {
                    damage[tile] = amount;
                }
            }
            ShiftSkill::Overwhelm => {
                let bonus = adjacent.count_ones() >= 3
                    && self.units[..PARTY_SIZE]
                        .iter()
                        .all(|unit| unit.health == 0 || adjacent & (1 << unit.tile) == 0);
                for tile in BitIndexes(adjacent) {
                    damage[tile] = if bonus { 6 } else { 3 };
                }
            }
            ShiftSkill::Stampede => {
                let hits = swaps.iter().filter_map(|&(index, _)| self.units.get(index));
                let others = hits.clone().filter(|unit| !unit.job.is_astral()).count() as u16;
                for unit in hits {
                    damage[usize::from(unit.tile)] =
                        1 + 2 * others * u16::from(unit.job.is_astral());
                }
            }
            ShiftSkill::VerdantBlitz => {
                let amount = 2 + swaps
                    .iter()
                    .filter(|&&(index, _)| index != usize::MAX)
                    .count() as u16;
                for tile in BitIndexes(adjacent) {
                    damage[tile] = amount;
                }
            }
            _ => unreachable!("skill does not use contextual summon damage"),
        }
        damage
    }

    pub(in crate::legend) fn write_temporary_summons(&self, slots: &mut [i16]) {
        for (slot, code) in slots.iter_mut().zip(self.summons.temporary) {
            if code != 0 {
                *slot = code;
            }
        }
    }

    #[inline(always)]
    pub(in crate::legend) fn previous_skill_code(&self) -> i16 {
        self.summons.last_skill_code
    }

    #[inline(always)]
    pub(in crate::legend) fn summon_spent(&self, slot: usize) -> bool {
        self.summons.spent & (1 << slot) != 0
    }

    #[inline]
    fn summon_slot_tiles(&self, slot: usize, basic: LegalActions) -> u32 {
        let Some(skill) = self.summons.equipped[slot] else {
            return 0;
        };
        let actor = slot / SUMMON_SLOTS_PER_CHAMPION;
        let unit = self.units[actor];
        if self.outcome != Outcome::Ongoing
            || unit.health == 0
            || unit.used
            || self.summon_spent(slot)
        {
            return 0;
        }
        match self.summons.effective_skill(skill) {
            skill if skill.swaps_on_teleport() => self.occupancy() & !(1 << unit.tile),
            skill if skill.teleports_to_empty() => {
                ((1 << TILE_COUNT) - 1) & !(self.occupancy() | self.blocked)
            }
            skill if skill.crosses_obstacles() => {
                let from = usize::from(unit.tile);
                let range = self.champion_move_range(actor);
                self.board.unblocked_reach_within[from][usize::from(range)]
            }
            _ => ((basic.0 >> (1 + TILE_COUNT * actor)) as u32) & ((1 << TILE_COUNT) - 1),
        }
    }

    #[inline]
    pub(in crate::legend) fn summon_action_masks(
        &self,
        basic: LegalActions,
    ) -> ([u32; SUMMON_SLOTS], u16) {
        let mut tiles = [0u32; SUMMON_SLOTS];
        let mut active = 0u16;
        let ready = self.summons.equipped_mask & !self.summons.spent;
        if self.outcome != Outcome::Ongoing || ready == 0 {
            return (tiles, 0);
        }
        for slot in BitIndexes(u32::from(ready)) {
            let mask = self.summon_slot_tiles(slot, basic);
            if mask != 0 {
                tiles[slot] = mask;
                active |= 1 << slot;
            }
        }
        (tiles, active)
    }

    pub(in crate::legend) fn summon_actions(
        &self,
        basic: LegalActions,
    ) -> impl Iterator<Item = u16> + '_ {
        let (tiles, active) = self.summon_action_masks(basic);
        BitIndexes(u32::from(active)).flat_map(move |slot| {
            BitIndexes(tiles[slot])
                .map(move |tile| LEGEND_CAST_SUMMON + (slot * TILE_COUNT + tile) as u16)
        })
    }

    #[cfg(test)]
    pub(in crate::legend) fn cast_summon(&mut self, action: u16) -> Result<(), StepError> {
        self.cast_summon_with_inventory(action, None)
    }

    pub(in crate::legend) fn cast_summon_with_inventory(
        &mut self,
        action: u16,
        party: Option<&mut LegendParty>,
    ) -> Result<(), StepError> {
        if action < LEGEND_CAST_SUMMON {
            return Err(StepError::IllegalAction(action));
        }
        let offset = usize::from(action - LEGEND_CAST_SUMMON);
        let slot = offset / TILE_COUNT;
        let dest = offset % TILE_COUNT;
        if slot >= SUMMON_SLOTS {
            return Err(StepError::IllegalAction(action));
        }
        let actor = slot / SUMMON_SLOTS_PER_CHAMPION;
        let basic_tiles = if self.outcome == Outcome::Ongoing
            && self.units[actor].health != 0
            && !self.units[actor].used
        {
            u128::from(self.movement_tiles(actor)) << (1 + TILE_COUNT * actor)
        } else {
            0
        };
        if (self.summon_slot_tiles(slot, LegalActions(basic_tiles)) & (1u32 << dest)) == 0 {
            return Err(StepError::IllegalAction(action));
        }
        let skill = self.summons.equipped[slot].expect("legal summon");
        self.use_skill(actor, dest, skill, Some(slot), party);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::super::frame_check::{ExtraFmt, assert_frame, draft_campaign};
    use super::*;
    use crate::legend::LegendSetup;
    use crate::legend::camp::SCROLL_SLOTS;
    use crate::legend::campaign::{LEGEND_FULL_OBS, LEGEND_OBS};
    use crate::rng::Pcg32;
    use serde_json::{Value, json};

    fn std_party() -> LegendParty {
        LegendParty::new(
            42,
            ["TEMPLAR_JOB", "ACOLYTE_JOB", "GLADIATOR_JOB"],
            0,
            false,
        )
        .unwrap()
    }

    #[test]
    fn opening_captains_and_summon_inventory_match_original() {
        let catalog: Value =
            serde_json::from_str(include_str!("../../../data/legend-camp-catalog.json")).unwrap();
        let summon_catalog = catalog["summons"].as_array().unwrap();
        for line in include_str!("../../../tests/legend-opening-captain-oracle.jsonl").lines() {
            let (fixture, frames): (String, Vec<[Value; 3]>) = serde_json::from_str(line).unwrap();
            let (roster, leader) = if fixture.starts_with("oracle_") {
                (["BASTION_JOB", "ORACLE_JOB", "GLADIATOR_JOB"], 1)
            } else if fixture.starts_with("architect") {
                (["BASTION_JOB", "ACOLYTE_JOB", "ARCHITECT_JOB"], 2)
            } else if fixture == "tyrant" {
                (["TYRANT_JOB", "ACOLYTE_JOB", "ARCHITECT_JOB"], 0)
            } else if fixture == "druid" {
                (["BASTION_JOB", "DRUID_JOB", "GLADIATOR_JOB"], 1)
            } else if fixture.starts_with("sorcerer") {
                (["BASTION_JOB", "SORCERER_JOB", "BUTCHER_JOB"], 1)
            } else {
                (["BASTION_JOB", "ACOLYTE_JOB", "GLADIATOR_JOB"], 0)
            };
            let mut game = draft_campaign(42, roster, leader);
            if fixture == "architect_epiphany" {
                let (party, battle) = game.opening_fixture_parts();
                battle.units[4].health = 2;
                party.set_scrolls_for_fixture([
                    None,
                    None,
                    Some("SPELL_AGGREGATE"),
                    Some("SPELL_ECLIPSE"),
                ]);
            } else if fixture == "bastion_siphon" {
                let (party, battle) = game.opening_fixture_parts();
                party.add_summon_for_fixture(0, "SKILL_SIPHON");
                battle.summons.set_slot(1, Some(ShiftSkill::Siphon));
                battle.units[0].health = 5;
                battle.units[3].health = 2;
                battle.units[3].protect = true;
            } else if fixture == "tyrant" {
                for u in &mut game.opening_fixture_parts().1.units[6..] {
                    u.health = 1;
                }
            } else if fixture.starts_with("sorcerer") {
                let b = game.opening_fixture_parts().1;
                b.units[3].health = 1;
                if fixture == "sorcerer_final" {
                    b.units[4].health = 0;
                    b.units[5].health = 0;
                }
            }
            let persistent = game.party().unwrap().summons().clone();
            for [frame, summons, scrolls] in frames {
                let label = format!("{fixture} {}", frame[1]);
                if let Some(action) = frame[3].as_u64() {
                    assert_eq!(
                        json!(game.legal_actions().collect::<Vec<_>>()),
                        frame[2],
                        "{label}"
                    );
                    game.step(action as u16).unwrap();
                }
                let battle = game.battle();
                let legal = if battle.outcome == Outcome::Ongoing {
                    game.legal_actions().collect::<Vec<_>>()
                } else {
                    Vec::new()
                };
                assert_eq!(json!(legal), summons[2], "{label} legal");
                assert_frame(battle, &frame, ExtraFmt::Plain, &label);
                let protect: Vec<_> = battle.units[..3].iter().map(|u| u.protect).collect();
                assert_eq!(json!(protect), scrolls[3], "{label} Protect");
                let party = game.party().unwrap();
                assert_eq!(json!(party.scrolls()), scrolls[2], "{label} scrolls");
                assert_eq!(*party.summons(), persistent, "{label} summons");
                if battle.outcome != Outcome::Ongoing {
                    continue;
                }
                let mut obs = [0; LEGEND_FULL_OBS];
                game.write_full_observation(&mut obs);
                let observed: Vec<Vec<_>> = obs[LEGEND_OBS + 8..LEGEND_OBS + 20]
                    .chunks_exact(SUMMON_SLOTS_PER_CHAMPION)
                    .map(|slots| {
                        slots
                            .iter()
                            .filter(|&&c| c > 0)
                            .map(|&c| summon_catalog[c as usize - 1]["id"].as_str().unwrap())
                            .collect()
                    })
                    .collect();
                assert_eq!(json!(observed), summons[1], "{label} summon obs");
            }
        }
    }

    #[test]
    fn free_summons_spend_only_their_own_slot_and_match_original() {
        let battle = replay_summons(
            &[(0, ShiftSkill::Rescue), (8, ShiftSkill::SacredFlame)],
            include_str!("../../../tests/legend-free-summon-oracle.jsonl"),
        );
        assert!(battle.summon_spent(0) && battle.summon_spent(8));
    }

    #[test]
    fn signature_summons_match_original_through_end_turn() {
        replay_summons(
            &[
                (0, ShiftSkill::Judgement),
                (1, ShiftSkill::BlindingLight),
                (4, ShiftSkill::HeavensSpear),
                (5, ShiftSkill::PlaneShift),
            ],
            include_str!("../../../tests/legend-signature-summon-oracle.jsonl"),
        );
    }

    #[test]
    fn contextual_summons_match_original() {
        let traces = [
            include_str!("../../../tests/legend-contextual-summon-oracle.jsonl"),
            include_str!("../../../tests/legend-additional-summon-oracle.jsonl"),
            include_str!("../../../tests/legend-summon-modifiers-oracle.jsonl"),
            include_str!("../../../tests/legend-summon-inventory-oracle.jsonl"),
            include_str!("../../../tests/legend-summon-event-oracle.jsonl"),
            include_str!("../../../tests/legend-summon-board-oracle.jsonl"),
        ];
        for line in traces.into_iter().flat_map(str::lines) {
            let (fixture, slot, id, frames): (String, usize, String, Vec<[Value; 2]>) =
                serde_json::from_str(line).unwrap();
            let skill = ShiftSkill::from_id(&id).unwrap();
            let mut initial = initial_summon_battle();
            match skill {
                ShiftSkill::Doppelganger => initial.units[3].health = initial.units[2].health,
                ShiftSkill::Bloodlust | ShiftSkill::Capitalize | ShiftSkill::VoidLink => {
                    initial.units[2].health -= 4;
                }
                ShiftSkill::SolarBlade => initial.equipped_upgrades = 2,
                ShiftSkill::Martyrdom => initial.units[0].health -= 4,
                ShiftSkill::RazorWing | ShiftSkill::Breakthrough | ShiftSkill::Transfigure => {
                    initial.units[3].health = 2;
                }
                ShiftSkill::AberrantGrowth => initial.units[0].health -= 5,
                ShiftSkill::CircleOfLife | ShiftSkill::Gauntlet => {
                    initial.units[3].health = 2;
                    initial.units[4].health = if skill == ShiftSkill::CircleOfLife {
                        4
                    } else {
                        3
                    };
                }
                ShiftSkill::CullTheWeak => initial.units[..PARTY_SIZE]
                    .iter_mut()
                    .for_each(|u| u.health -= 3),
                ShiftSkill::SilentCall => {
                    initial.units[3].health = 5;
                    initial.units[4].health = 6;
                }
                _ => {}
            }
            replay_summon_frames(initial, &[(slot, skill)], frames, &fixture, None);
        }
    }

    #[test]
    fn every_catalog_summon_has_a_combat_action() {
        let catalog: Value =
            serde_json::from_str(include_str!("../../../data/legend-camp-catalog.json")).unwrap();
        for summon in catalog["summons"].as_array().unwrap() {
            let id = summon["id"].as_str().unwrap();
            assert!(ShiftSkill::from_id(id).is_some(), "missing {id}");
        }
    }

    #[test]
    fn inventory_and_copied_summons_match_original() {
        for line in include_str!("../../../tests/legend-summon-scroll-history-oracle.jsonl").lines()
        {
            let (path, mode, slot, frames): (String, String, usize, Vec<[Value; 2]>) =
                serde_json::from_str(line).unwrap();
            let (mut initial, mut party) = (initial_summon_battle(), std_party());
            let (skill, spell) = match path.as_str() {
                "vision/duplicate" => {
                    initial.units[0].health -= 3;
                    initial.units[3].health -= 3;
                    (ShiftSkill::Duplicate, Some("SPELL_GUARD"))
                }
                "vision/mana_rift" => {
                    initial.units[3].health = 2;
                    initial.units[3].rebirth = mode == "rebirth";
                    (ShiftSkill::ManaRift, Some("SPELL_RECKONING"))
                }
                "vision/reincarnate" => {
                    initial.last_scroll = match mode.as_str() {
                        "reflection" => Some("SPELL_REFLECTION"),
                        "whip" => Some("SPELL_PSYCHIC_WHIP"),
                        _ => None,
                    };
                    (
                        ShiftSkill::Reincarnate,
                        initial.last_scroll.is_none().then_some("SPELL_GUARD"),
                    )
                }
                "wit/esoterica" => (ShiftSkill::Esoterica, None),
                "wit/slight_of_hand" => {
                    if mode == "reflection" {
                        initial.last_scroll = Some("SPELL_REFLECTION");
                    }
                    let s = if mode == "reflection" {
                        "SPELL_REFLECTION"
                    } else {
                        "SPELL_GUARD"
                    };
                    (ShiftSkill::SleightOfHand, Some(s))
                }
                "vision/stutter_step" => (ShiftSkill::StutterStep, None),
                "vision/temporal_shunt" => (ShiftSkill::TemporalShunt, None),
                _ => unreachable!("unknown fixture {path}"),
            };
            party.set_scrolls_for_fixture([
                spell,
                (mode == "multiple").then_some("SPELL_RUSH"),
                None,
                None,
            ]);
            let mut equipped = vec![(slot, skill)];
            if mode == "copies" {
                equipped.push((0, ShiftSkill::StutterStep));
            }
            assert_eq!(json!(party.scrolls()), frames[0][1][8]);
            replay_summon_frames(
                initial,
                &equipped,
                frames,
                &format!("{path} {mode}"),
                Some(party),
            );
        }
    }

    #[test]
    fn copied_summons_and_inventory_edges_match_original() {
        for line in include_str!("../../../tests/legend-copy-inventory-oracle.jsonl").lines() {
            let (path, mode, slot, frames): (String, String, usize, Vec<[Value; 2]>) =
                serde_json::from_str(line).unwrap();
            let (mut initial, mut party) = (initial_summon_battle(), std_party());
            let equipped = match (path.as_str(), mode.as_str()) {
                ("honor/rescue", "copies") => {
                    party.set_scrolls_for_fixture([None; SCROLL_SLOTS]);
                    vec![(slot, ShiftSkill::Rescue), (1, ShiftSkill::StutterStep)]
                }
                ("vision/temporal_shunt", "nest") => {
                    party.set_scrolls_for_fixture([None; SCROLL_SLOTS]);
                    vec![
                        (slot, ShiftSkill::TemporalShunt),
                        (0, ShiftSkill::Rescue),
                        (1, ShiftSkill::StutterStep),
                    ]
                }
                ("vision/mana_rift", "default") => {
                    initial.units[3].health = 2;
                    party.set_scrolls_for_fixture([Some("SPELL_RECKONING"), None, None, None]);
                    vec![(slot, ShiftSkill::ManaRift)]
                }
                ("vision/mana_rift", "full") => {
                    initial.units[3].health = 2;
                    initial.last_scroll = Some("SPELL_RECKONING");
                    party.set_scrolls_for_fixture([
                        Some("SPELL_RECKONING"),
                        Some("SPELL_INTIMIDATE"),
                        Some("SPELL_RUSH"),
                        Some("SPELL_GUARD"),
                    ]);
                    vec![(slot, ShiftSkill::ManaRift)]
                }
                _ => unreachable!("unknown fixture {path} {mode}"),
            };
            assert_eq!(json!(party.scrolls()), frames[0][1][8], "{path} {mode}");
            replay_summon_frames(
                initial,
                &equipped,
                frames,
                &format!("{path} {mode}"),
                Some(party),
            );
        }
    }

    #[test]
    fn gambit_draws_into_the_run_inventory() {
        for line in include_str!("../../../tests/legend-gambit-oracle.jsonl").lines() {
            let frames: Vec<[Value; 2]> = serde_json::from_str(line).unwrap();
            let (mut battle, mut party) = (initial_summon_battle(), std_party());
            party.add_summon_for_fixture(1, "SKILL_GAMBIT");
            battle
                .summons
                .set_slot(4, ShiftSkill::from_id(party.summons()[1][0]));
            for [frame, summon] in frames {
                if let Some(a) = frame[3].as_u64().map(|a| a as u16) {
                    if a >= LEGEND_CAST_SUMMON {
                        party.cast_battle_summon(&mut battle, a).unwrap();
                    } else {
                        battle.step(a).unwrap();
                    }
                }
                let basic = battle.legal_actions();
                let legal: Vec<_> = basic.iter().chain(battle.summon_actions(basic)).collect();
                assert_eq!(json!(legal), summon[2], "frame {}", frame[1]);
                assert_eq!(json!(party.scrolls()), summon[8], "frame {}", frame[1]);
            }
        }
    }

    fn initial_summon_battle() -> LegendBattle {
        LegendBattle::from_setup(
            LegendSetup::from_seed(42).encounter(0, 0).unwrap(),
            Pcg32::new(42),
            Pcg32::new(42),
        )
        .unwrap()
    }

    fn replay_summons(equipped: &[(usize, ShiftSkill)], trace: &str) -> LegendBattle {
        replay_summon_frames(
            initial_summon_battle(),
            equipped,
            trace
                .lines()
                .map(|line| serde_json::from_str(line).unwrap()),
            "summon",
            None,
        )
    }

    fn replay_summon_frames(
        initial: LegendBattle,
        equipped: &[(usize, ShiftSkill)],
        frames: impl IntoIterator<Item = [Value; 2]>,
        fixture: &str,
        inventory: Option<LegendParty>,
    ) -> LegendBattle {
        let mut battle = initial.clone();
        let check_scrolls = inventory.is_some();
        let mut party = inventory.or_else(|| {
            fixture.starts_with("wit/").then(|| {
                let mut p = std_party();
                if fixture == "wit/breakthrough" {
                    p.set_scrolls_for_fixture([Some("SPELL_RECKONING"), None, None, None]);
                }
                p
            })
        });
        for [frame, summon] in frames {
            if frame[1] == -1 {
                battle = initial.clone();
                for &(slot, skill) in equipped {
                    battle.summons.set_slot(slot, Some(skill));
                }
            }
            let index = format!("{fixture} {} action {}", frame[1], frame[3]);
            let actions = |b: &LegendBattle, p: Option<&LegendParty>| {
                let basic = b.legal_actions();
                let mut out: Vec<_> = basic.iter().chain(b.summon_actions(basic)).collect();
                if check_scrolls && let Some(p) = p {
                    out.extend(p.scrolls().iter().enumerate().filter_map(|(s, id)| {
                        id.filter(|id| b.can_cast_scroll(id))
                            .map(|_| crate::legend::LEGEND_CAST_SCROLL + s as u16)
                    }));
                }
                out.sort_unstable();
                out
            };
            let sorted = |v: &Value| {
                let mut a: Vec<u16> = serde_json::from_value(v.clone()).unwrap();
                a.sort_unstable();
                json!(a)
            };
            if let Some(a) = frame[3].as_u64().map(|a| a as u16) {
                assert_eq!(
                    json!(actions(&battle, party.as_ref())),
                    sorted(&frame[2]),
                    "before {index}"
                );
                if a >= LEGEND_CAST_SUMMON {
                    if let Some(p) = &mut party {
                        p.cast_battle_summon(&mut battle, a).unwrap();
                    } else {
                        battle.cast_summon(a).unwrap();
                    }
                    if !equipped.iter().any(|&(s, sk)| {
                        usize::from(a - LEGEND_CAST_SUMMON) / TILE_COUNT == s && sk.is_repeatable()
                    }) {
                        assert_eq!(battle.cast_summon(a), Err(StepError::IllegalAction(a)));
                    }
                } else if check_scrolls && a >= crate::legend::LEGEND_CAST_SCROLL {
                    party.as_mut().unwrap().cast_battle_scroll(
                        &mut battle,
                        usize::from(a - crate::legend::LEGEND_CAST_SCROLL),
                    );
                } else {
                    battle.step(a).unwrap();
                }
            }
            if check_scrolls {
                let last = summon[12]
                    .as_array()
                    .unwrap()
                    .last()
                    .cloned()
                    .unwrap_or(Value::Null);
                assert_eq!(json!(battle.last_scroll), last, "last scroll {index}");
                assert_eq!(
                    json!(
                        battle.units[..3]
                            .iter()
                            .map(|u| u.fatigue)
                            .collect::<Vec<_>>()
                    ),
                    summon[13],
                    "fatigue {index}"
                );
            }
            assert_eq!(
                json!(actions(&battle, party.as_ref())),
                sorted(&summon[2]),
                "after {index}"
            );
            if let Some(p) = &party {
                assert_eq!(json!(p.scrolls()), summon[8], "inventory {index}");
            }
            let c = &battle.units[..3];
            assert_eq!(
                json!(c.iter().map(|u| u.protect).collect::<Vec<_>>()),
                summon[3],
                "{index}"
            );
            assert_eq!(
                json!(c.iter().map(|u| u.revenge).collect::<Vec<_>>()),
                summon[4],
                "{index}"
            );
            if let Some(v) = summon.get(5) {
                assert_eq!(
                    json!(c.iter().map(|u| u.haste).collect::<Vec<_>>()),
                    *v,
                    "haste {index}"
                );
            }
            if let Some(v) = summon.get(6) {
                assert_eq!(
                    json!(c.iter().map(|u| u.speed_up).collect::<Vec<_>>()),
                    *v,
                    "speed {index}"
                );
            }
            if let Some(v) = summon.get(9) {
                assert_eq!(
                    json!(c.iter().map(|u| u.rebirth).collect::<Vec<_>>()),
                    *v,
                    "rebirth {index}"
                );
            }
            if let Some(v) = summon.get(10) {
                let state: Vec<_> = battle
                    .living_soul()
                    .into_iter()
                    .map(|i| {
                        let u = battle.units[i];
                        [u.tile as u16, u.health, u.max_health()]
                    })
                    .collect();
                assert_eq!(json!(state), *v, "soul {index}");
            }
            if let Some(v) = summon.get(11) {
                assert_eq!(json!(battle.extra_xp), *v, "extra XP {index}");
            }
            if let Some(v) = summon
                .get(7)
                .filter(|m| m.as_array().is_some_and(|a| !a.is_empty()))
            {
                let mut marks: Vec<_> = battle.units[PARTY_SIZE..]
                    .iter()
                    .filter(|u| u.health != 0)
                    .map(|u| (u.tile, u.mark))
                    .collect();
                marks.sort_unstable();
                assert_eq!(json!(marks), *v, "marks {index}");
            }
            assert_frame(&battle, &frame, ExtraFmt::Bomb, &index);
        }
        battle
    }

    #[test]
    fn upgrade_summon_replace_remove_and_repeat_clear_the_right_slot() {
        let mut s = BattleSummons::default();
        assert!(s.add_for_upgrade(0, "SKILL_OPEN_THE_GATE"));
        assert_eq!(s.skill_ids(0), vec!["SKILL_OPEN_THE_GATE"]);
        assert!(s.replace_for_upgrade(0, "SKILL_OPEN_THE_GATE", "SKILL_SIPHON"));
        assert_eq!(s.skill_ids(0), vec!["SKILL_SIPHON"]);
        assert!(!s.replace_for_upgrade(0, "SKILL_OPEN_THE_GATE", "SKILL_SIPHON"));
        assert!(s.remove_for_upgrade(0, "SKILL_SIPHON"));
        assert!(s.skill_ids(0).is_empty());
        assert!(s.add_for_upgrade(0, "SKILL_SIPHON"));
        s.mark_used(0, ShiftSkill::Siphon);
        assert!(s.used_this_turn(0) && s.spent & 1 != 0);
        s.refresh_summons(0);
        assert!(!s.used_this_turn(0) && s.spent & 1 == 0);
    }
}
