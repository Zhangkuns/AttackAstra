//! Seeded encounter selection and combat for the all-unlocked Legend training target.
mod battle;
mod camp;
mod campaign;
mod coach_search;
pub(crate) use coach_search::coach_search_line_filtered;
mod deep_search;
mod seed;
pub mod snapshot;
mod tactics;
mod teacher;
pub(crate) mod tree_search;
mod upgrades;
use crate::rng::Pcg32;
pub use battle::{LegendBattle, LegendUnit};
pub use camp::{
    LegendCampError, LegendChampion, LegendParty, LegendReward, LegendUpgrade, legend_champions,
};
pub use campaign::{
    LEGEND_CAST_SCROLL, LEGEND_CAST_SUMMON, LEGEND_CONTINUE, LEGEND_FULL_ACTIONS, LEGEND_FULL_OBS,
    LEGEND_OPEN_SCROLL, LEGEND_OPEN_SUMMON, LEGEND_OPEN_UPGRADE, LEGEND_PICK_CHAMPION,
    LEGEND_PICK_LEADER, LEGEND_PICK_SCROLL, LEGEND_PICK_SUMMON, LEGEND_PICK_UPGRADE,
    LEGEND_SKIP_SCROLL, LEGEND_PREVIEW_DIM, LEGEND_TILE_MODIFIER_WIDTH, LEGEND_V4_OBS, LegendBatch,
    LegendCampaign, LegendPhase, LivePosition, LiveUnit, legend_scroll_action,
};
pub(crate) use campaign::{LEGEND_OBS, LEGEND_V2_OBS, LEGEND_V3_OBS, LEGEND_V5_OBS};
pub use deep_search::{CandidateScore, SearchConfig, SearchResult, legend_deep_search};
pub use coach_search::{
    COACH_WIDTH, CoachCandidate, CoachSearch, coach_search_line, coach_search_slot,
};
pub use campaign::{TOTAL_LEN as LEGEND_SNAPSHOT_LEN, layout_rows};

/// Catalog id for a `Job` discriminator, for callers that speak the wire numbering
/// (the live-position FFI) instead of the catalog's string table.
pub fn job_id_for_code(code: u8) -> Option<&'static str> {
    battle::job_from_code(code).map(|job| job.id())
}

/// CRC-32 of a snapshot payload, for a client that must re-seal a buffer it edited.
///
/// Exposed because the header's checksum is part of the format's contract, and a
/// caller patching one field (a test, or a future migration) has to recompute it or
/// the failure it sees is `Checksum` rather than the thing it was testing.
pub fn snapshot_crc32(bytes: &[u8]) -> u32 {
    snapshot::crc32_of(bytes)
}
pub use snapshot::{SnapshotError, snapshot_len};
use serde::Deserialize;
use std::sync::OnceLock;
pub use tactics::{legend_one_step_action, legend_tactical_action};
pub use teacher::{
    BattleTeacher, CampaignStats, SEARCH_SEED_SALT, TEAM_SEED_SALT, TeacherDecision,
    legend_camp_action, legend_leader_action, legend_teacher_decision, mix_seed, play_campaign,
};

const REGIONAL: [(&str, &str, &str); 6] = [
    ("MOUNTAIN_BIOME", "ZOMBIE_JOB", "GOLEM_JOB"),
    ("RUINS_BIOME", "TROLL_JOB", "OGRE_JOB"),
    ("HARBOR_BIOME", "SIREN_JOB", "BANSHEE_JOB"),
    ("SWAMP_BIOME", "BASILISK_JOB", "BEHEMOTH_JOB"),
    ("FOREST_BIOME", "UNICORN_JOB", "TREANT_JOB"),
    ("DESERT_BIOME", "MANTICORE_JOB", "WURM_JOB"),
];
const SCENARIO_POOLS: [&[u16]; 4] = [
    &[1, 10, 11, 12, 13, 16, 17, 22, 23, 24, 25, 28],
    &[0, 2, 3, 4, 5, 6, 8, 14, 20, 21, 27, 32, 33, 36],
    &[7, 9, 19, 26, 29, 30, 31, 34, 35, 41, 44],
    &[37, 38, 39, 40, 42, 43, 45, 46, 47, 48, 49],
];
const SINGLES: [&str; 5] = [
    "DWARF_JOB",
    "IMP_JOB",
    "ELF_JOB",
    "GIANT_JOB",
    "COCKATRICE_JOB",
];
const GLOBALS: [&str; 3] = ["FAIRY_JOB", "GARGOYLE_JOB", "OOZE_JOB"];

type SpawnSlots = [Vec<[i16; 2]>; 3];
type SpawnTileSlots = [Vec<u8>; 3];

fn spawn_candidates(scenario: u16) -> &'static SpawnSlots {
    static CATALOG: OnceLock<[Option<SpawnSlots>; 64]> = OnceLock::new();
    let table = CATALOG.get_or_init(|| {
        let entries: Vec<(u16, SpawnSlots)> =
            serde_json::from_str(include_str!("../data/legend-campaign-spawns.json"))
                .expect("valid Legend spawns");
        let mut t: [Option<SpawnSlots>; 64] = std::array::from_fn(|_| None);
        for (sc, slots) in entries {
            t[usize::from(sc)] = Some(slots);
        }
        t
    });
    table[usize::from(scenario)]
        .as_ref()
        .expect("spawn candidates")
}

fn spawn_tile_candidates(scenario: u16) -> &'static SpawnTileSlots {
    static TILES: OnceLock<[Option<SpawnTileSlots>; 64]> = OnceLock::new();
    let table = TILES.get_or_init(|| {
        std::array::from_fn(|sc| {
            let b = legend_board(sc as u16)?;
            let slots = spawn_candidates(sc as u16);
            Some(std::array::from_fn(|s| {
                slots[s]
                    .iter()
                    .map(|&c| b.coords.iter().position(|p| p.map(i16::from) == c).unwrap() as u8)
                    .collect()
            }))
        })
    });
    table[usize::from(scenario)].as_ref().expect("spawn tiles")
}

pub fn legend_board(scenario: u16) -> Option<&'static crate::Board> {
    static BOARDS: OnceLock<[Option<&'static crate::Board>; 64]> = OnceLock::new();
    let table = BOARDS.get_or_init(|| {
        #[derive(Deserialize)]
        struct MapData {
            index: u16,
            #[serde(flatten)]
            board: crate::BoardData,
        }
        static LATER: OnceLock<Vec<(u16, crate::Board)>> = OnceLock::new();
        let later = LATER.get_or_init(|| {
            let data: Vec<MapData> =
                serde_json::from_str(include_str!("../data/legend-later-maps.json")).unwrap();
            data.into_iter()
                .map(|e| (e.index, crate::Board::from_legend_map(e.board)))
                .collect()
        });
        let mut t = [None; 64];
        for m in crate::squire_maps() {
            if usize::from(m.original_index) < t.len() {
                t[usize::from(m.original_index)] = Some(&m.board);
            }
        }
        for (idx, b) in later {
            if usize::from(*idx) < t.len() {
                t[usize::from(*idx)] = Some(b);
            }
        }
        t
    });
    table.get(usize::from(scenario)).copied().flatten()
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct LegendEnemyStart {
    pub job_id: &'static str,
    pub coordinates: [i16; 2],
    pub health: u16,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct LegendRegion {
    pub biome_id: &'static str,
    pub scenario_indices: [u16; 3],
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct LegendEncounter {
    pub region: usize,
    pub encounter: usize,
    pub biome_id: &'static str,
    pub scenario_index: u16,
    pub minions_per_turn: u8,
    pub spawn_jobs: Vec<&'static str>,
    pub enemies: Vec<LegendEnemyStart>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct LegendSetup {
    seed: u64,
    regions: [LegendRegion; 4],
    boss_indices: [u8; 3],
    common_enemy_ids: [&'static str; 6],
    first_enemy_ids: [&'static str; 3],
}

#[derive(Clone, Copy)]
pub(in crate::legend) struct InlineEncounter {
    pub(in crate::legend) encounter: usize,
    pub(in crate::legend) biome_id: &'static str,
    pub(in crate::legend) scenario_index: u16,
    pub(in crate::legend) minions_per_turn: u8,
    pub(in crate::legend) enemies: [(battle::Job, u8, u16); 3],
    pub(in crate::legend) enemy_len: usize,
}

impl LegendSetup {
    pub fn from_seed(seed: u64) -> Self {
        let mut world = Pcg32::new(seed);
        let mut biomes = REGIONAL;
        let mut len = biomes.len();
        let regional: [(&str, &str, &str); 3] = std::array::from_fn(|_| {
            let i = world.bounded(len as u32) as usize;
            let picked = biomes[i];
            biomes.copy_within(i + 1..len, i);
            len -= 1;
            picked
        });
        let boss_indices = draw_modulo(&mut world, &[0, 1, 2]);
        let regions = std::array::from_fn(|i| LegendRegion {
            biome_id: regional.get(i).map_or("BOSS_BIOME", |b| b.0),
            scenario_indices: draw_modulo(&mut world, SCENARIO_POOLS[i]),
        });
        let mut e1 = Pcg32::new(seed);
        e1.next();
        let s: [_; 4] = draw_modulo(&mut e1, &SINGLES);
        let mut e2 = Pcg32::new(seed);
        e2.next();
        let g: [_; 2] = draw_modulo(&mut e2, &GLOBALS);
        Self {
            seed,
            regions,
            boss_indices,
            common_enemy_ids: [s[0], s[1], s[2], s[3], g[0], g[1]],
            first_enemy_ids: [regional[0].1, s[0], g[0]],
        }
    }

    pub fn regions(&self) -> &[LegendRegion; 4] {
        &self.regions
    }

    /// A setup whose stored scenario for one encounter is the live board's.
    ///
    /// The encoder writes `obs[3] = regions[r].scenario_indices[e]`, so a client-built
    /// position needs a setup that reports the live index rather than the one this
    /// crate's RNG would have drawn. Nothing else in the setup changes what the
    /// observation reads -- the biome only selects the minion job, and a client that
    /// knows it reports it separately.
    pub(in crate::legend) fn from_live(scenario_index: u16, regions: [LegendRegion; 4]) -> Self {
        let _ = scenario_index;
        Self {
            // No seed is meaningful here: the position was not generated by this
            // crate, and `restore` is never called on a campaign built this way.
            seed: 0,
            regions,
            boss_indices: [0, 1, 2],
            common_enemy_ids: ["DWARF_JOB"; 6],
            first_enemy_ids: ["TROLL_JOB", "DWARF_JOB", "FAIRY_JOB"],
        }
    }

    pub fn boss_indices(&self) -> &[u8; 3] {
        &self.boss_indices
    }
    pub fn common_enemy_ids(&self) -> &[&'static str; 6] {
        &self.common_enemy_ids
    }
    pub fn first_enemy_ids(&self) -> &[&'static str; 3] {
        &self.first_enemy_ids
    }
    pub fn first_enemy_starts(&self) -> [LegendEnemyStart; 3] {
        self.encounter(0, 0).unwrap().enemies.try_into().unwrap()
    }

    fn encounter_jobs(
        &self,
        region: usize,
        encounter: usize,
    ) -> Option<(&'static str, u16, u8, [&'static str; 3], usize)> {
        let cur = self.regions.get(region)?;
        let sc = *cur.scenario_indices.get(encounter)?;
        let reg: [_; 3] = std::array::from_fn(|i| {
            REGIONAL
                .iter()
                .find(|e| e.0 == self.regions[i].biome_id)
                .unwrap()
        });
        let (sm, lg, c) = (
            |i: usize| reg[i].1,
            |i: usize| reg[i].2,
            self.common_enemy_ids,
        );
        let (mpt, jobs): (u8, &[_]) = match (region, encounter) {
            (0, 0) => (2, &self.first_enemy_ids),
            (0, 1) => (2, &[sm(0), c[5], c[1]]),
            (0, 2) => (3, &[sm(0), c[2], lg(0)]),
            (1, 0) => (2, &[sm(1), c[3], c[0]]),
            (1, 1) => (2, &[sm(1), c[4], c[5]]),
            (1, 2) => (3, &[lg(1), sm(1), c[4]]),
            (2, 0) => (2, &[sm(2), c[5], c[4]]),
            (2, 1) => (2, &[lg(2), c[1], sm(2)]),
            (2, 2) => (2, &[lg(2), sm(2), c[5]]),
            (3, 0) => (0, &[sm(0), sm(1), sm(2)]),
            (3, 1) => (0, &[lg(0), lg(1), lg(2)]),
            (3, 2) => (
                0,
                match self.boss_indices[0] {
                    0 => &["ANGEL_JOB", "DEVIL_JOB", "GOBLIN_JOB"],
                    1 => &["LICH_JOB"],
                    2 => &["CERBERUS_JOB"; 3],
                    _ => unreachable!(),
                },
            ),
            _ => unreachable!(),
        };
        let mut out = [""; 3];
        out[..jobs.len()].copy_from_slice(jobs);
        Some((cur.biome_id, sc, mpt, out, jobs.len()))
    }

    pub(in crate::legend) fn encounter_inline(
        &self,
        region: usize,
        encounter: usize,
    ) -> Option<InlineEncounter> {
        let (biome_id, sc, mpt, jobs, enemy_len) = self.encounter_jobs(region, encounter)?;
        let tiles = spawn_tile_candidates(sc);
        let off =
            (self.seed as i64).wrapping_sub(999).unsigned_abs() + (3 * region + encounter) as u64;
        let mut ranked = [(0u8, battle::Job::Goblin, 0u8, 0u16); 3];
        for (slot, &id) in jobs[..enemy_len].iter().enumerate() {
            let (hp, rank) = scaled_enemy(id, region as u16);
            let tile = tiles[slot][(off % tiles[slot].len() as u64) as usize];
            let job = battle::Job::enemy_for_id(id)?;
            let mut pos = slot;
            while pos > 0 && ranked[pos - 1].0 > rank {
                ranked[pos] = ranked[pos - 1];
                pos -= 1;
            }
            ranked[pos] = (rank, job, tile, hp);
        }
        Some(InlineEncounter {
            encounter,
            biome_id,
            scenario_index: sc,
            minions_per_turn: mpt,
            enemies: std::array::from_fn(|i| (ranked[i].1, ranked[i].2, ranked[i].3)),
            enemy_len,
        })
    }

    pub fn encounter(&self, region: usize, encounter: usize) -> Option<LegendEncounter> {
        let (biome_id, sc, mpt, jobs, enemy_len) = self.encounter_jobs(region, encounter)?;
        let cands = spawn_candidates(sc);
        let off =
            (self.seed as i64).wrapping_sub(999).unsigned_abs() + (3 * region + encounter) as u64;
        let mut enemies: Vec<_> = jobs[..enemy_len]
            .iter()
            .enumerate()
            .map(|(slot, &job_id)| LegendEnemyStart {
                job_id,
                coordinates: cands[slot][(off % cands[slot].len() as u64) as usize],
                health: scaled_enemy(job_id, region as u16).0,
            })
            .collect();
        enemies.sort_by_key(|e| enemy_stats(e.job_id).2);
        Some(LegendEncounter {
            region,
            encounter,
            biome_id,
            scenario_index: sc,
            minions_per_turn: mpt,
            spawn_jobs: jobs[..enemy_len].to_vec(),
            enemies,
        })
    }
}

fn scaled_enemy(id: &str, region: u16) -> (u16, u8) {
    let (base, factor, rank) = enemy_stats(id);
    let scaling = match factor {
        1 => 1 + region + u16::from(region >= 1),
        2 => 2 + 2 * region,
        3 => 1 + 2 * region + u16::from(region >= 2),
        _ => unreachable!(),
    };
    (base + scaling, rank)
}

fn enemy_stats(id: &str) -> (u16, u8, u8) {
    match id {
        "ANGEL_JOB" => (23, 2, 0),
        "DEVIL_JOB" => (25, 2, 1),
        "CERBERUS_JOB" => (20, 3, 2),
        "BASILISK_JOB" => (11, 2, 3),
        "TROLL_JOB" => (12, 2, 4),
        "ZOMBIE_JOB" => (4, 1, 5),
        "UNICORN_JOB" => (13, 2, 6),
        "MANTICORE_JOB" => (14, 2, 7),
        "SIREN_JOB" => (13, 2, 8),
        "GOBLIN_JOB" => (14, 2, 11),
        "DWARF_JOB" => (7, 1, 12),
        "ELF_JOB" => (11, 2, 13),
        "COCKATRICE_JOB" => (8, 1, 14),
        "GIANT_JOB" => (18, 3, 15),
        "IMP_JOB" => (14, 2, 16),
        "LICH_JOB" => (17, 2, 17),
        "OGRE_JOB" => (16, 2, 18),
        "BANSHEE_JOB" => (15, 2, 19),
        "TREANT_JOB" => (15, 2, 20),
        "BEHEMOTH_JOB" => (16, 2, 21),
        "GOLEM_JOB" => (12, 2, 22),
        "WURM_JOB" => (15, 2, 23),
        "FAIRY_JOB" => (11, 1, 24),
        "GARGOYLE_JOB" => (5, 1, 25),
        "OOZE_JOB" => (8, 1, 26),
        _ => unreachable!("unexpected Legend enemy: {id}"),
    }
}

fn draw_modulo<T: Copy, const N: usize>(rng: &mut Pcg32, pool: &[T]) -> [T; N] {
    let mut buf = [pool[0]; 16];
    let mut len = pool.len();
    buf[..len].copy_from_slice(pool);
    std::array::from_fn(|_| {
        let i = rng.next() as usize % len;
        let picked = buf[i];
        buf.copy_within(i + 1..len, i);
        len -= 1;
        picked
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn all_legend_maps_have_three_spawn_slots() {
        for &sc in SCENARIO_POOLS.iter().flat_map(|p| p.iter()) {
            assert!(
                spawn_candidates(sc).iter().all(|s| !s.is_empty()),
                "scenario {sc}"
            );
        }
    }
}
