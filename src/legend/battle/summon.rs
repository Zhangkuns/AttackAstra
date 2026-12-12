use super::passives::PassiveDamage;
use super::{Job, LegendBattle, LegendParty, Outcome, PARTY_SIZE};
use crate::MAX_MOVE_RANGE;
use crate::legend::LEGEND_CAST_SUMMON;
use crate::legend::camp::summon_code;
use crate::legend::campaign::{SUMMON_SLOTS, SUMMON_SLOTS_PER_CHAMPION};
use crate::rng::Pcg32;
use crate::{BitIndexes, LegalActions, StepError, TILE_COUNT};

pub(in crate::legend) mod snap;

macro_rules! shift_skills {
    ($($variant:ident => $id:literal),+ $(,)?) => {
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        pub(super) enum ShiftSkill {
            Basic(super::BasicSkill),
            $($variant),+
        }
        impl ShiftSkill {
            fn from_id(id: &str) -> Option<Self> {
                match id { $($id => Some(Self::$variant),)+ _ => None }
            }
            pub(super) fn summon_id(self) -> Option<&'static str> {
                match self { Self::Basic(_) => None, $(Self::$variant => Some($id),)+ }
            }
        }
    };
}

shift_skills! {
    TimeLoop => "SKILL_TIME_LOOP", Epiphany => "SKILL_EPIPHANY", Siphon => "SKILL_SIPHON",
    ClusterBomb => "SKILL_CLUSTER_BOMB", Earthshaker => "SKILL_EARTHSHAKER",
    OpenTheGate => "SKILL_OPEN_THE_GATE", ReversePolarity => "SKILL_REVERSE_POLARITY",
    Pursuit => "SKILL_PURSUIT", DestinyChain => "SKILL_DESTINY_CHAIN", Doom => "SKILL_DOOM",
    BloodRite => "SKILL_BLOOD_RITE", Rescue => "SKILL_RESCUE", SacredFlame => "SKILL_SACRED_FLAME",
    Judgement => "SKILL_JUDGEMENT", BlindingLight => "SKILL_BLINDING_LIGHT",
    HeavensSpear => "SKILL_HEAVENS_SPEAR", PlaneShift => "SKILL_PLANE_SHIFT",
    BornAgain => "SKILL_BORN_AGAIN", HopesReturn => "SKILL_HOPES_RETURN",
    MomentOfPeace => "SKILL_MOMENT_OF_PEACE", MercyAndFury => "SKILL_MERCY_AND_FURY",
    ValiantDive => "SKILL_VALIANT_DIVE", WonderGuard => "SKILL_WONDER_GUARD",
    Intercession => "SKILL_INTERCESSION", SkySplitter => "SKILL_SKY_SPLITTER",
    TempestCoil => "SKILL_TEMPEST_COIL", Twister => "SKILL_TWISTER",
    BlinkStrike => "SKILL_BLINK_STRIKE", Doppelganger => "SKILL_DOPPELGANGER",
    PhaseLeap => "SKILL_PHASE_LEAP", VortexPoint => "SKILL_VORTEX_POINT",
    Overgrowth => "SKILL_OVERGROWTH", Overwhelm => "SKILL_OVERWHELM",
    Stampede => "SKILL_STAMPEDE", VerdantBlitz => "SKILL_VERDANT_BLITZ",
    SilentCall => "SKILL_SILENT_CALL", Glide => "SKILL_GLIDE",
    PerfectForm => "SKILL_PERFECT_FORM", Lightspeed => "SKILL_LIGHTSPEED",
    Bloodlust => "SKILL_BLOODLUST", Sharpen => "SKILL_SHARPEN",
    BurningDevotion => "SKILL_BURNING_DEVOTION", Capitalize => "SKILL_CAPITALIZE",
    Osmosis => "SKILL_OSMOSIS", SolarBlade => "SKILL_SOLAR_BLADE", Gambit => "SKILL_GAMBIT",
    Martyrdom => "SKILL_MARTYRDOM", ConsecrateSelf => "SKILL_CONSECRATE_SELF",
    Flagellation => "SKILL_FLAGELLATION", Stalk => "SKILL_STALK",
    FlashOfTalons => "SKILL_FLASH_OF_TALONS", PredatorRush => "SKILL_PREDATOR_RUSH",
    RazorWing => "SKILL_RAZOR_WING", Geomancy => "SKILL_GEOMANCY",
    CombatStudy => "SKILL_COMBAT_STUDY", Breakthrough => "SKILL_BREAKTHROUGH",
    AberrantGrowth => "SKILL_ABERRANT_GROWTH", Transfigure => "SKILL_TRANSFIGURE",
    InvitationBeyond => "SKILL_INVITATION_BEYOND", VoidLink => "SKILL_VOID_LINK",
    CircleOfLife => "SKILL_CIRCLE_OF_LIFE", CullTheWeak => "SKILL_CULL_THE_WEAK",
    DeathsEcho => "SKILL_DEATHS_ECHO", Gauntlet => "SKILL_GAUNTLET",
    Equalize => "SKILL_EQUALIZE", Totality => "SKILL_TOTALITY", Sanctuary => "SKILL_SANCTUARY",
    IronBody => "SKILL_IRON_BODY", Motherlode => "SKILL_MOTHERLODE",
    Terraform => "SKILL_TERRAFORM", Nothingness => "SKILL_NOTHINGNESS",
    Duplicate => "SKILL_DUPLICATE", ManaRift => "SKILL_MANA_RIFT",
    Reincarnate => "SKILL_REINCARNATE", Esoterica => "SKILL_ESOTERICA",
    SleightOfHand => "SKILL_SLEIGHT_OF_HAND", StutterStep => "SKILL_STUTTER_STEP",
    TemporalShunt => "SKILL_TEMPORAL_SHUNT",
}

impl ShiftSkill {
    pub(super) fn from_live_code(code: i16) -> Option<Self> {
        let id = crate::legend::camp::snap::summon_id_by_code(code.try_into().ok()?)?;
        Self::from_id(id)
    }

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
pub(in crate::legend) struct BattleSummons {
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
    /// Use the reported slots verbatim. `from_party` would roll fresh opening
    /// summons and shift skills across any gaps in a live loadout.
    pub(super) fn from_live(
        codes: [[i16; SUMMON_SLOTS_PER_CHAMPION]; PARTY_SIZE],
        temporary: u16,
        spent: u16,
        this_turn: i32,
        since_reflection: i32,
    ) -> Option<Self> {
        let mut result = Self::default();
        for (slot, code) in codes.into_iter().flatten().enumerate() {
            if code != 0 {
                result.set_slot(slot, Some(ShiftSkill::from_live_code(code)?));
                if temporary & (1 << slot) != 0 {
                    result.temporary[slot] = code;
                }
            }
        }
        result.spent = spent;
        result.used_this_turn = match this_turn {
            -1 => 0,
            bits => bits.try_into().ok()?,
        };
        result.used_since_reflection = match since_reflection {
            -1 => spent | result.used_this_turn,
            bits => bits.try_into().ok()?,
        };
        let referenced = temporary | spent | result.used_this_turn | result.used_since_reflection;
        (referenced & !result.equipped_mask == 0).then_some(result)
    }

    pub(super) fn unique_slot(&self, actor: usize, skill: ShiftSkill) -> Option<usize> {
        let start = actor * SUMMON_SLOTS_PER_CHAMPION;
        let mut slots = (start..start + SUMMON_SLOTS_PER_CHAMPION)
            .filter(|&slot| self.equipped[slot] == Some(skill));
        let slot = slots.next()?;
        slots.next().is_none().then_some(slot)
    }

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
    pub(in crate::legend) fn refresh_summons(&mut self, actor: usize) {
        let mask = !(0xf << (actor * SUMMON_SLOTS_PER_CHAMPION));
        self.used_since_reflection &= mask;
        self.used_this_turn &= mask;
        self.spent &= mask;
    }
    pub(super) fn clear_turn_usage_slot(&mut self, slot: usize) {
        self.used_this_turn &= !(1 << slot);
    }
    pub(super) fn effective_skill(&self, skill: ShiftSkill) -> ShiftSkill {
        if skill.copies_previous() {
            self.last_skill.filter(|&p| p != skill).unwrap_or(skill)
        } else {
            skill
        }
    }
    pub(super) fn record_skill(&mut self, skill: ShiftSkill) {
        self.last_skill = Some(skill);
        self.last_skill_code = match skill {
            ShiftSkill::Basic(b) => b.job.champion_code(),
            other => -summon_code(other.summon_id().expect("summon ID")),
        };
    }
    pub(in crate::legend) fn skill_ids(&self, owner: usize) -> Vec<&'static str> {
        let s = owner * SUMMON_SLOTS_PER_CHAMPION;
        self.equipped[s..s + SUMMON_SLOTS_PER_CHAMPION]
            .iter()
            .flatten()
            .filter_map(|sk| sk.summon_id())
            .collect()
    }
    pub(in crate::legend) fn add_for_upgrade(&mut self, owner: usize, id: &'static str) -> bool {
        let Some(skill) = ShiftSkill::from_id(id) else {
            return false;
        };
        let s = owner * SUMMON_SLOTS_PER_CHAMPION;
        (s..s + SUMMON_SLOTS_PER_CHAMPION)
            .find(|&i| self.equipped[i].is_none())
            .is_some_and(|i| {
                self.set_slot(i, Some(skill));
                true
            })
    }
    pub(in crate::legend) fn replace_for_upgrade(
        &mut self,
        owner: usize,
        used: &'static str,
        new: &'static str,
    ) -> bool {
        let Some(rep) = ShiftSkill::from_id(new) else {
            return false;
        };
        let s = owner * SUMMON_SLOTS_PER_CHAMPION;
        (s..s + SUMMON_SLOTS_PER_CHAMPION)
            .find(|&i| self.equipped[i].and_then(ShiftSkill::summon_id) == Some(used))
            .is_some_and(|slot| {
                self.set_slot(slot, Some(rep));
                self.temporary[slot] = 0;
                let bit = !(1 << slot);
                self.spent &= bit;
                self.used_this_turn &= bit;
                self.used_since_reflection &= bit;
                true
            })
    }
    pub(super) fn mark_used(&mut self, slot: usize, selected: ShiftSkill, dreamcatcher: bool) {
        self.used_since_reflection |= 1 << slot;
        self.used_this_turn |= 1 << slot;
        if !selected.is_repeatable() && !(dreamcatcher && !selected.is_free()) {
            self.spent |= 1 << slot;
        }
    }
    pub(super) fn from_party(party: &LegendParty, rng: &mut Pcg32) -> Self {
        let mut res = Self::default();
        for (owner, skills) in party.summons().iter().enumerate() {
            let base = owner * SUMMON_SLOTS_PER_CHAMPION;
            for (off, &id) in skills.iter().enumerate() {
                res.set_slot(base + off, ShiftSkill::from_id(id));
            }
        }
        let (opening, len) = party.opening_summons(rng);
        for &(owner, index, id) in &opening[..len] {
            let slot = owner * SUMMON_SLOTS_PER_CHAMPION + party.summons()[owner].len();
            assert!(party.summons()[owner].len() < SUMMON_SLOTS_PER_CHAMPION);
            res.set_slot(slot, ShiftSkill::from_id(id));
            res.temporary[slot] = index as i16 + 1;
        }
        res
    }
}

impl LegendBattle {
    pub(super) fn living_soul(&self) -> Option<usize> {
        self.units
            .iter()
            .position(|u| u.job == Job::SoulMinion && u.health != 0)
    }

    pub(in crate::legend) fn channel_soul(&mut self, health: u16) {
        if let Some(i) = self.living_soul() {
            let s = &mut self.units[i];
            let g = health.min(999 - s.max_health);
            s.max_health += g;
            s.health_up += g;
            s.health += g;
        } else if let Some(tile) = self.pick_spawn_nearest_champions() {
            let i = self.spawn(Job::SoulMinion, tile, health);
            self.units[i].health_up = health;
        }
    }

    pub(super) fn soul_death_damage(&mut self, health: u16) -> PassiveDamage {
        if health == 0 || self.outcome != Outcome::Ongoing {
            return PassiveDamage::default();
        }
        self.damage_living_astrals(health, false)
    }

    pub(super) fn contextual_summon_damage(
        &self,
        skill: ShiftSkill,
        dest: usize,
        swaps: &[(usize, u16); MAX_MOVE_RANGE],
    ) -> [u16; TILE_COUNT] {
        let occ = self.occupancy();
        let (adj, rays) = (
            self.board.neighbors[dest] & occ,
            self.board.rays[dest] & occ,
        );
        let mut dmg = [0; TILE_COUNT];
        let mut fill = |mask: u32, amt: u16| {
            for t in BitIndexes(mask) {
                dmg[t] = amt;
            }
        };
        match skill {
            ShiftSkill::Intercession => fill(rays, (8 / rays.count_ones().max(1)).max(1) as u16),
            ShiftSkill::SkySplitter => {
                for u in self
                    .units
                    .iter()
                    .filter(|u| u.health != 0 && adj & (1 << u.tile) != 0 && !u.job.is_minion())
                {
                    dmg[usize::from(u.tile)] = 5;
                }
            }
            ShiftSkill::TempestCoil => {
                for &(i, _) in swaps.iter().filter(|&&(i, _)| i != usize::MAX) {
                    dmg[usize::from(self.units[i].tile)] = 2;
                }
                if let Some(&(i, _)) = swaps.iter().rfind(|&&(i, _)| i != usize::MAX) {
                    dmg[usize::from(self.units[i].tile)] = 6;
                }
            }
            ShiftSkill::Twister => {
                let hits = swaps.iter().filter_map(|&(i, _)| self.units.get(i));
                let (hi, lo) = (
                    hits.clone().map(|u| u.health).max(),
                    hits.clone().map(|u| u.health).min(),
                );
                for u in hits {
                    dmg[usize::from(u.tile)] =
                        1 + 5 * u16::from(Some(u.health) == hi || Some(u.health) == lo);
                }
            }
            ShiftSkill::BlinkStrike => fill(
                rays,
                2 + 3 * u16::from(rays & (1 << self.units[swaps[0].0].tile) != 0),
            ),
            ShiftSkill::VortexPoint => fill(adj, 1 + adj.count_ones() as u16),
            ShiftSkill::Overgrowth => {
                let all = self
                    .units
                    .iter()
                    .all(|u| !u.job.is_astral() || u.health == 0 || rays & (1 << u.tile) != 0);
                fill(rays, rays.count_ones() as u16 * if all { 2 } else { 1 });
            }
            ShiftSkill::Overwhelm => {
                let bonus = adj.count_ones() >= 3
                    && self.units[..PARTY_SIZE]
                        .iter()
                        .all(|u| u.health == 0 || adj & (1 << u.tile) == 0);
                fill(adj, if bonus { 6 } else { 3 });
            }
            ShiftSkill::Stampede => {
                let hits = swaps.iter().filter_map(|&(i, _)| self.units.get(i));
                let others = hits.clone().filter(|u| !u.job.is_astral()).count() as u16;
                for u in hits {
                    dmg[usize::from(u.tile)] = 1 + 2 * others * u16::from(u.job.is_astral());
                }
            }
            ShiftSkill::VerdantBlitz => fill(
                adj,
                2 + swaps.iter().filter(|&&(i, _)| i != usize::MAX).count() as u16,
            ),
            _ => unreachable!("skill does not use contextual summon damage"),
        }
        dmg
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
        let u = self.units[actor];
        if self.outcome != Outcome::Ongoing || u.health == 0 || u.used || self.summon_spent(slot) {
            return 0;
        }
        match self.summons.effective_skill(skill) {
            s if s.swaps_on_teleport() => self.occupancy() & !(1 << u.tile),
            s if s.teleports_to_empty() => {
                ((1 << TILE_COUNT) - 1) & !(self.occupancy() | self.blocked)
            }
            s if s.crosses_obstacles() => {
                self.board.unblocked_reach_within[usize::from(u.tile)]
                    [usize::from(self.champion_move_range(actor))]
            }
            _ => ((basic.0 >> (1 + TILE_COUNT * actor)) as u32) & ((1 << TILE_COUNT) - 1),
        }
    }

    #[inline]
    pub(in crate::legend) fn summon_action_masks(
        &self,
        basic: LegalActions,
    ) -> ([u32; SUMMON_SLOTS], u16) {
        let (mut tiles, mut active) = ([0u32; SUMMON_SLOTS], 0u16);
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
                .map(move |t| LEGEND_CAST_SUMMON + (slot * TILE_COUNT + t) as u16)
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
        let Some(off) = action.checked_sub(LEGEND_CAST_SUMMON).map(usize::from) else {
            return Err(StepError::IllegalAction(action));
        };
        let (slot, dest) = (off / TILE_COUNT, off % TILE_COUNT);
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
        let cat: Value =
            serde_json::from_str(include_str!("../../../data/legend-camp-catalog.json")).unwrap();
        let sum_cat = cat["summons"].as_array().unwrap();
        for line in include_str!("../../../tests/legend-opening-captain-oracle.jsonl").lines() {
            let (fix, frames): (String, Vec<[Value; 3]>) = serde_json::from_str(line).unwrap();
            let (roster, leader) = if fix.starts_with("oracle_") {
                (["BASTION_JOB", "ORACLE_JOB", "GLADIATOR_JOB"], 1)
            } else if fix.starts_with("architect") {
                (["BASTION_JOB", "ACOLYTE_JOB", "ARCHITECT_JOB"], 2)
            } else if fix == "tyrant" {
                (["TYRANT_JOB", "ACOLYTE_JOB", "ARCHITECT_JOB"], 0)
            } else if fix == "druid" {
                (["BASTION_JOB", "DRUID_JOB", "GLADIATOR_JOB"], 1)
            } else if fix.starts_with("sorcerer") {
                (["BASTION_JOB", "SORCERER_JOB", "BUTCHER_JOB"], 1)
            } else {
                (["BASTION_JOB", "ACOLYTE_JOB", "GLADIATOR_JOB"], 0)
            };
            let mut game = draft_campaign(42, roster, leader);
            if fix == "architect_epiphany" {
                let (p, b) = game.opening_fixture_parts();
                b.units[4].health = 2;
                p.set_scrolls_for_fixture([
                    None,
                    None,
                    Some("SPELL_AGGREGATE"),
                    Some("SPELL_ECLIPSE"),
                ]);
            } else if fix == "bastion_siphon" {
                let (p, b) = game.opening_fixture_parts();
                p.add_summon_for_fixture(0, "SKILL_SIPHON");
                b.summons.set_slot(1, Some(ShiftSkill::Siphon));
                (b.units[0].health, b.units[3].health, b.units[3].protect) = (5, 2, true);
            } else if fix == "tyrant" {
                game.opening_fixture_parts().1.units[6..]
                    .iter_mut()
                    .for_each(|u| u.health = 1);
            } else if fix.starts_with("sorcerer") {
                let b = game.opening_fixture_parts().1;
                b.units[3].health = 1;
                if fix == "sorcerer_final" {
                    (b.units[4].health, b.units[5].health) = (0, 0);
                }
            }
            let persistent = game.party().unwrap().summons().clone();
            for [frame, summons, scrolls] in frames {
                let lbl = format!("{fix} {}", frame[1]);
                if let Some(a) = frame[3].as_u64() {
                    assert_eq!(
                        json!(game.legal_actions().collect::<Vec<_>>()),
                        frame[2],
                        "{lbl}"
                    );
                    game.step(a as u16).unwrap();
                }
                let b = game.battle();
                let legal = if b.outcome == Outcome::Ongoing {
                    game.legal_actions().collect()
                } else {
                    Vec::new()
                };
                assert_eq!(json!(legal), summons[2], "{lbl} legal");
                assert_frame(b, &frame, ExtraFmt::Plain, &lbl);
                assert_eq!(
                    json!(b.units[..3].iter().map(|u| u.protect).collect::<Vec<_>>()),
                    scrolls[3],
                    "{lbl}"
                );
                let p = game.party().unwrap();
                assert_eq!(
                    (json!(p.scrolls()), p.summons()),
                    (scrolls[2].clone(), &persistent),
                    "{lbl}"
                );
                if b.outcome != Outcome::Ongoing {
                    continue;
                }
                let mut obs = [0; LEGEND_FULL_OBS];
                game.write_full_observation(&mut obs);
                let obs_s: Vec<Vec<_>> = obs[LEGEND_OBS + 8..LEGEND_OBS + 20]
                    .chunks_exact(SUMMON_SLOTS_PER_CHAMPION)
                    .map(|sl| {
                        sl.iter()
                            .filter(|&&c| c > 0)
                            .map(|&c| sum_cat[c as usize - 1]["id"].as_str().unwrap())
                            .collect()
                    })
                    .collect();
                assert_eq!(json!(obs_s), summons[1], "{lbl} obs");
            }
        }
    }

    #[test]
    fn free_and_signature_summons_match_original() {
        let b = replay_summons(
            &[(0, ShiftSkill::Rescue), (8, ShiftSkill::SacredFlame)],
            include_str!("../../../tests/legend-free-summon-oracle.jsonl"),
        );
        assert!(b.summon_spent(0) && b.summon_spent(8));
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
            let (fix, slot, id, frames): (String, usize, String, Vec<[Value; 2]>) =
                serde_json::from_str(line).unwrap();
            let skill = ShiftSkill::from_id(&id).unwrap();
            let mut b = initial_summon_battle();
            match skill {
                ShiftSkill::Doppelganger => b.units[3].health = b.units[2].health,
                ShiftSkill::Bloodlust | ShiftSkill::Capitalize | ShiftSkill::VoidLink => {
                    b.units[2].health -= 4
                }
                ShiftSkill::SolarBlade => b.equipped_upgrades = 2,
                ShiftSkill::Martyrdom => b.units[0].health -= 4,
                ShiftSkill::RazorWing | ShiftSkill::Breakthrough | ShiftSkill::Transfigure => {
                    b.units[3].health = 2
                }
                ShiftSkill::AberrantGrowth => b.units[0].health -= 5,
                ShiftSkill::CircleOfLife | ShiftSkill::Gauntlet => {
                    (b.units[3].health, b.units[4].health) = (
                        2,
                        if skill == ShiftSkill::CircleOfLife {
                            4
                        } else {
                            3
                        },
                    );
                }
                ShiftSkill::CullTheWeak => {
                    b.units[..PARTY_SIZE].iter_mut().for_each(|u| u.health -= 3)
                }
                ShiftSkill::SilentCall => (b.units[3].health, b.units[4].health) = (5, 6),
                _ => {}
            }
            replay_summon_frames(b, &[(slot, skill)], frames, &fix, None);
        }
    }

    #[test]
    fn every_catalog_summon_has_a_combat_action() {
        let cat: Value =
            serde_json::from_str(include_str!("../../../data/legend-camp-catalog.json")).unwrap();
        for s in cat["summons"].as_array().unwrap() {
            let id = s["id"].as_str().unwrap();
            assert!(ShiftSkill::from_id(id).is_some(), "missing {id}");
        }
    }

    #[test]
    fn inventory_and_copied_summons_match_original() {
        for (edge, line) in include_str!("../../../tests/legend-summon-scroll-history-oracle.jsonl")
            .lines()
            .map(|l| (false, l))
            .chain(
                include_str!("../../../tests/legend-copy-inventory-oracle.jsonl")
                    .lines()
                    .map(|l| (true, l)),
            )
        {
            let (path, mode, slot, frames): (String, String, usize, Vec<[Value; 2]>) =
                serde_json::from_str(line).unwrap();
            let (mut b, mut p) = (initial_summon_battle(), std_party());
            let eq = if edge {
                match (path.as_str(), mode.as_str()) {
                    ("honor/rescue", "copies") => {
                        p.set_scrolls_for_fixture([None; SCROLL_SLOTS]);
                        vec![(slot, ShiftSkill::Rescue), (1, ShiftSkill::StutterStep)]
                    }
                    ("vision/temporal_shunt", "nest") => {
                        p.set_scrolls_for_fixture([None; SCROLL_SLOTS]);
                        vec![
                            (slot, ShiftSkill::TemporalShunt),
                            (0, ShiftSkill::Rescue),
                            (1, ShiftSkill::StutterStep),
                        ]
                    }
                    ("vision/mana_rift", "default") => {
                        b.units[3].health = 2;
                        p.set_scrolls_for_fixture([Some("SPELL_RECKONING"), None, None, None]);
                        vec![(slot, ShiftSkill::ManaRift)]
                    }
                    ("vision/mana_rift", "full") => {
                        b.units[3].health = 2;
                        b.last_scroll = Some("SPELL_RECKONING");
                        p.set_scrolls_for_fixture([
                            Some("SPELL_RECKONING"),
                            Some("SPELL_INTIMIDATE"),
                            Some("SPELL_RUSH"),
                            Some("SPELL_GUARD"),
                        ]);
                        vec![(slot, ShiftSkill::ManaRift)]
                    }
                    _ => unreachable!("unknown {path} {mode}"),
                }
            } else {
                let (sk, sp) = match path.as_str() {
                    "vision/duplicate" => {
                        b.units[0].health -= 3;
                        b.units[3].health -= 3;
                        (ShiftSkill::Duplicate, Some("SPELL_GUARD"))
                    }
                    "vision/mana_rift" => {
                        b.units[3].health = 2;
                        b.units[3].rebirth = mode == "rebirth";
                        (ShiftSkill::ManaRift, Some("SPELL_RECKONING"))
                    }
                    "vision/reincarnate" => {
                        b.last_scroll = match mode.as_str() {
                            "reflection" => Some("SPELL_REFLECTION"),
                            "whip" => Some("SPELL_PSYCHIC_WHIP"),
                            _ => None,
                        };
                        (
                            ShiftSkill::Reincarnate,
                            b.last_scroll.is_none().then_some("SPELL_GUARD"),
                        )
                    }
                    "wit/esoterica" => (ShiftSkill::Esoterica, None),
                    "wit/slight_of_hand" => {
                        let s = if mode == "reflection" {
                            b.last_scroll = Some("SPELL_REFLECTION");
                            "SPELL_REFLECTION"
                        } else {
                            "SPELL_GUARD"
                        };
                        (ShiftSkill::SleightOfHand, Some(s))
                    }
                    "vision/stutter_step" => (ShiftSkill::StutterStep, None),
                    "vision/temporal_shunt" => (ShiftSkill::TemporalShunt, None),
                    _ => unreachable!("unknown {path}"),
                };
                p.set_scrolls_for_fixture([
                    sp,
                    (mode == "multiple").then_some("SPELL_RUSH"),
                    None,
                    None,
                ]);
                let mut v = vec![(slot, sk)];
                if mode == "copies" {
                    v.push((0, ShiftSkill::StutterStep));
                }
                v
            };
            assert_eq!(json!(p.scrolls()), frames[0][1][8], "{path} {mode}");
            replay_summon_frames(b, &eq, frames, &format!("{path} {mode}"), Some(p));
        }
    }

    #[test]
    fn gambit_draws_into_the_run_inventory() {
        for line in include_str!("../../../tests/legend-gambit-oracle.jsonl").lines() {
            let frames: Vec<[Value; 2]> = serde_json::from_str(line).unwrap();
            let (mut b, mut p) = (initial_summon_battle(), std_party());
            p.add_summon_for_fixture(1, "SKILL_GAMBIT");
            b.summons
                .set_slot(4, ShiftSkill::from_id(p.summons()[1][0]));
            for [frame, summon] in frames {
                if let Some(a) = frame[3].as_u64().map(|a| a as u16) {
                    if a >= LEGEND_CAST_SUMMON {
                        p.cast_battle_summon(&mut b, a).unwrap();
                    } else {
                        b.step(a).unwrap();
                    }
                }
                let basic = b.legal_actions();
                let legal: Vec<_> = basic.iter().chain(b.summon_actions(basic)).collect();
                assert_eq!(
                    (json!(legal), json!(p.scrolls())),
                    (summon[2].clone(), summon[8].clone()),
                    "f{}",
                    frame[1]
                );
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

    fn replay_summons(eq: &[(usize, ShiftSkill)], trace: &str) -> LegendBattle {
        replay_summon_frames(
            initial_summon_battle(),
            eq,
            trace.lines().map(|l| serde_json::from_str(l).unwrap()),
            "summon",
            None,
        )
    }

    fn replay_summon_frames(
        initial: LegendBattle,
        eq: &[(usize, ShiftSkill)],
        frames: impl IntoIterator<Item = [Value; 2]>,
        fix: &str,
        inv: Option<LegendParty>,
    ) -> LegendBattle {
        let (mut b, chk) = (initial.clone(), inv.is_some());
        let mut p = inv.or_else(|| {
            fix.starts_with("wit/").then(|| {
                let mut p = std_party();
                if fix == "wit/breakthrough" {
                    p.set_scrolls_for_fixture([Some("SPELL_RECKONING"), None, None, None]);
                }
                p
            })
        });
        let sorted = |v: &Value| {
            let mut a: Vec<u16> = serde_json::from_value(v.clone()).unwrap();
            a.sort_unstable();
            json!(a)
        };
        for [frame, sum] in frames {
            if frame[1] == -1 {
                b = initial.clone();
                for &(s, sk) in eq {
                    b.summons.set_slot(s, Some(sk));
                }
            }
            let idx = format!("{fix} {} a{}", frame[1], frame[3]);
            let acts = |b: &LegendBattle, p: Option<&LegendParty>| {
                let basic = b.legal_actions();
                let mut out: Vec<_> = basic.iter().chain(b.summon_actions(basic)).collect();
                if chk && let Some(p) = p {
                    out.extend(p.scrolls().iter().enumerate().filter_map(|(s, id)| {
                        id.filter(|id| b.can_cast_scroll(id))
                            .map(|_| crate::legend::LEGEND_CAST_SCROLL + s as u16)
                    }));
                }
                out.sort_unstable();
                out
            };
            if let Some(a) = frame[3].as_u64().map(|a| a as u16) {
                assert_eq!(
                    json!(acts(&b, p.as_ref())),
                    sorted(&frame[2]),
                    "before {idx}"
                );
                if a >= LEGEND_CAST_SUMMON {
                    if let Some(p) = &mut p {
                        p.cast_battle_summon(&mut b, a).unwrap();
                    } else {
                        b.cast_summon(a).unwrap();
                    }
                    if !eq.iter().any(|&(s, sk)| {
                        usize::from(a - LEGEND_CAST_SUMMON) / TILE_COUNT == s && sk.is_repeatable()
                    }) {
                        assert_eq!(b.cast_summon(a), Err(StepError::IllegalAction(a)));
                    }
                } else if chk && a >= crate::legend::LEGEND_CAST_SCROLL {
                    p.as_mut().unwrap().cast_battle_scroll(
                        &mut b,
                        usize::from(a - crate::legend::LEGEND_CAST_SCROLL),
                    );
                } else {
                    b.step(a).unwrap();
                }
            }
            if chk {
                let last = sum[12]
                    .as_array()
                    .unwrap()
                    .last()
                    .cloned()
                    .unwrap_or(Value::Null);
                assert_eq!(
                    (
                        json!(b.last_scroll),
                        json!(b.units[..3].iter().map(|u| u.fatigue).collect::<Vec<_>>())
                    ),
                    (last, sum[13].clone()),
                    "{idx}"
                );
            }
            assert_eq!(json!(acts(&b, p.as_ref())), sorted(&sum[2]), "after {idx}");
            if let Some(p) = &p {
                assert_eq!(json!(p.scrolls()), sum[8], "inv {idx}");
            }
            let c = &b.units[..3];
            for (slot, val) in [
                (3, json!(c.iter().map(|u| u.protect).collect::<Vec<_>>())),
                (4, json!(c.iter().map(|u| u.revenge).collect::<Vec<_>>())),
                (5, json!(c.iter().map(|u| u.haste).collect::<Vec<_>>())),
                (6, json!(c.iter().map(|u| u.speed_up).collect::<Vec<_>>())),
                (9, json!(c.iter().map(|u| u.rebirth).collect::<Vec<_>>())),
                (
                    10,
                    json!(
                        b.living_soul()
                            .into_iter()
                            .map(|i| [
                                b.units[i].tile as u16,
                                b.units[i].health,
                                b.units[i].max_health()
                            ])
                            .collect::<Vec<_>>()
                    ),
                ),
                (11, json!(b.extra_xp)),
            ] {
                if let Some(exp) = sum.get(slot) {
                    assert_eq!(val, *exp, "s{slot} {idx}");
                }
            }
            if let Some(v) = sum
                .get(7)
                .filter(|m| m.as_array().is_some_and(|a| !a.is_empty()))
            {
                let mut marks: Vec<_> = b.units[PARTY_SIZE..]
                    .iter()
                    .filter(|u| u.health != 0)
                    .map(|u| (u.tile, u.mark))
                    .collect();
                marks.sort_unstable();
                assert_eq!(json!(marks), *v, "marks {idx}");
            }
            assert_frame(&b, &frame, ExtraFmt::Bomb, &idx);
        }
        b
    }

    #[test]
    fn upgrade_summon_replace_remove_and_repeat_clear_the_right_slot() {
        let mut s = BattleSummons::default();
        assert!(
            s.add_for_upgrade(0, "SKILL_OPEN_THE_GATE")
                && s.skill_ids(0) == vec!["SKILL_OPEN_THE_GATE"]
        );
        assert!(
            s.replace_for_upgrade(0, "SKILL_OPEN_THE_GATE", "SKILL_SIPHON")
                && s.skill_ids(0) == vec!["SKILL_SIPHON"]
        );
        assert!(!s.replace_for_upgrade(0, "SKILL_OPEN_THE_GATE", "SKILL_SIPHON"));
        s.mark_used(0, ShiftSkill::Siphon, false);
        assert!(s.used_this_turn(0) && s.spent & 1 != 0);
        s.refresh_summons(0);
        assert!(!s.used_this_turn(0) && s.spent & 1 == 0);
    }

    #[test]
    fn dreamcatcher_preserves_free_summon_consumption_through_copy_and_turn_end() {
        let mut party =
            LegendParty::new(42, ["TEMPLAR_JOB", "ORACLE_JOB", "GLADIATOR_JOB"], 0, false).unwrap();
        party.clear_summons_for_fixture();
        party.equip_for_fixture("ORACLE_JOB", "DREAMCATCHER");
        let mut b = LegendBattle::from_party_deferred(
            LegendSetup::from_seed(42).encounter(0, 0).unwrap(),
            Pcg32::new(42),
            Pcg32::new(42),
            &mut party,
        )
        .unwrap();
        b.start_turn_for_fixture();
        let bomb = SUMMON_SLOTS_PER_CHAMPION;
        let copy = bomb + 1;
        let spear = bomb + 2;
        b.summons.set_slot(bomb, Some(ShiftSkill::ClusterBomb));
        b.summons.set_slot(copy, Some(ShiftSkill::TimeLoop));
        b.summons.set_slot(spear, Some(ShiftSkill::HeavensSpear));
        let action = |b: &LegendBattle, slot: usize| {
            let tiles = b.summon_action_masks(b.legal_actions()).0[slot];
            assert_ne!(tiles, 0, "no legal targets for summon slot {slot}");
            LEGEND_CAST_SUMMON + (slot * TILE_COUNT + tiles.trailing_zeros() as usize) as u16
        };

        let counted_actions = b.actions();
        b.cast_summon(action(&b, bomb)).unwrap();
        assert!(b.summon_spent(bomb));
        assert_eq!(b.summon_action_masks(b.legal_actions()).0[bomb], 0);
        assert_eq!(
            b.summons.effective_skill(ShiftSkill::TimeLoop),
            ShiftSkill::ClusterBomb
        );
        b.cast_summon(action(&b, copy)).unwrap();
        assert!(b.summon_spent(bomb));
        assert!(!b.summon_spent(copy) && !b.summons.used_this_turn(copy));
        assert_eq!(b.actions(), counted_actions);

        let mut paid = b.clone();
        paid.cast_summon(action(&paid, spear)).unwrap();
        assert!(!paid.summon_spent(spear) && !paid.summons.used_this_turn(spear));
        paid.step(0).unwrap();
        assert_ne!(paid.summon_action_masks(paid.legal_actions()).0[spear], 0);

        b.cast_summon(action(&b, copy)).unwrap();
        assert!(b.units()[1].used);
        assert_eq!(b.actions(), counted_actions + 1);
        assert_eq!(b.summon_action_masks(b.legal_actions()).0[copy], 0);
    }

    #[test]
    fn dreamcatcher_reuses_paid_summons_but_preserves_free_summon_usage() {
        let mut s = BattleSummons::default();
        s.set_slot(0, Some(ShiftSkill::HeavensSpear));
        s.set_slot(1, Some(ShiftSkill::ClusterBomb));
        s.set_slot(2, Some(ShiftSkill::TimeLoop));

        s.set_slot(3, Some(ShiftSkill::HeavensSpear));
        s.mark_used(0, ShiftSkill::HeavensSpear, true);
        assert!(s.used_this_turn(0) && s.spent & 1 == 0);
        s.clear_turn_usage_slot(0);
        assert!(!s.used_this_turn(0) && s.has_used_summon(0));

        s.mark_used(1, ShiftSkill::ClusterBomb, true);
        s.mark_used(3, ShiftSkill::HeavensSpear, false);
        s.mark_used(0, ShiftSkill::HeavensSpear, true);
        s.clear_turn_usage_slot(0);
        assert!(s.used_this_turn(3) && s.spent & (1 << 3) != 0);

        s.mark_used(2, ShiftSkill::TimeLoop, true);
        assert!(s.used_this_turn(2) && s.spent & (1 << 2) == 0);
        s.clear_turn_usage_slot(2);
        assert!(!s.used_this_turn(2));
        assert!(s.used_this_turn(1) && s.spent & (1 << 1) != 0);
    }
}
