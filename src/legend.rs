//! Seeded encounter selection and combat for the all-unlocked Legend training target.
mod battle;
mod camp;
mod campaign;
mod tactics;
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
    LEGEND_SKIP_SCROLL, LEGEND_TILE_MODIFIER_WIDTH, LEGEND_V4_OBS, LegendBatch, LegendCampaign,
    LegendPhase, legend_scroll_action,
};
pub(crate) use campaign::{LEGEND_OBS, LEGEND_V2_OBS, LEGEND_V3_OBS, LEGEND_V5_OBS};
use serde::Deserialize;
use std::sync::OnceLock;
pub use tactics::{legend_one_step_action, legend_tactical_action};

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

#[derive(Deserialize)]
struct SpawnCandidates(u16, SpawnSlots);

fn spawn_candidates(scenario: u16) -> &'static SpawnSlots {
    static CATALOG: OnceLock<[Option<SpawnSlots>; 64]> = OnceLock::new();
    let table = CATALOG.get_or_init(|| {
        let entries: Vec<SpawnCandidates> =
            serde_json::from_str(include_str!("../data/legend-campaign-spawns.json"))
                .expect("valid embedded Legend spawn candidates");
        let mut table: [Option<SpawnSlots>; 64] = std::array::from_fn(|_| None);
        for entry in entries {
            table[usize::from(entry.0)] = Some(entry.1);
        }
        table
    });
    table[usize::from(scenario)]
        .as_ref()
        .expect("every Legend scenario has spawn candidates")
}

fn spawn_tile_candidates(scenario: u16) -> &'static SpawnTileSlots {
    static TILES: OnceLock<[Option<SpawnTileSlots>; 64]> = OnceLock::new();
    let table = TILES.get_or_init(|| {
        std::array::from_fn(|sc| {
            let board = legend_board(sc as u16)?;
            let slots = spawn_candidates(sc as u16);
            Some(std::array::from_fn(|s| {
                slots[s]
                    .iter()
                    .map(|&c| {
                        board
                            .coords
                            .iter()
                            .position(|p| p.map(i16::from) == c)
                            .expect("spawn tile on board") as u8
                    })
                    .collect()
            }))
        })
    });
    table[usize::from(scenario)]
        .as_ref()
        .expect("every Legend scenario has board tiles")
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
        static LATER_MAPS: OnceLock<Vec<(u16, crate::Board)>> = OnceLock::new();
        let later = LATER_MAPS.get_or_init(|| {
            let data: Vec<MapData> =
                serde_json::from_str(include_str!("../data/legend-later-maps.json"))
                    .expect("valid embedded Legend maps");
            data.into_iter()
                .map(|entry| (entry.index, crate::Board::from_legend_map(entry.board)))
                .collect()
        });
        let mut table = [None; 64];
        for map in crate::squire_maps() {
            if usize::from(map.original_index) < table.len() {
                table[usize::from(map.original_index)] = Some(&map.board);
            }
        }
        for (index, board) in later {
            if usize::from(*index) < table.len() {
                table[usize::from(*index)] = Some(board);
            }
        }
        table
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

/// The setup of a single encounter for the fixed Templar, Acolyte and Gladiator party.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct LegendEncounter {
    pub region: usize,
    pub encounter: usize,
    pub biome_id: &'static str,
    pub scenario_index: u16,
    pub minions_per_turn: u8,
    /// Job IDs in scenario spawn-slot order.
    pub spawn_jobs: Vec<&'static str>,
    /// Starts in creation order.
    pub enemies: Vec<LegendEnemyStart>,
}

/// The deterministic inputs to a full Legend route.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct LegendSetup {
    seed: u64,
    regions: [LegendRegion; 4],
    boss_indices: [u8; 3],
    common_enemy_ids: [&'static str; 6],
    /// Enemy jobs in scenario spawn-slot order, before event ordering.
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
    pub(in crate::legend) fn encounter_inline(
        &self,
        region: usize,
        encounter: usize,
    ) -> Option<InlineEncounter> {
        let current = self.regions.get(region)?;
        let scenario_index = *current.scenario_indices.get(encounter)?;
        let regional: [_; 3] = std::array::from_fn(|i| {
            let route = &self.regions[i];
            REGIONAL
                .iter()
                .find(|entry| entry.0 == route.biome_id)
                .unwrap()
        });
        let small = |i: usize| regional[i].1;
        let large = |i: usize| regional[i].2;
        let common = self.common_enemy_ids;
        let (minions_per_turn, jobs): (u8, &[_]) = match (region, encounter) {
            (0, 0) => (2, &self.first_enemy_ids),
            (0, 1) => (2, &[small(0), common[5], common[1]]),
            (0, 2) => (3, &[small(0), common[2], large(0)]),
            (1, 0) => (2, &[small(1), common[3], common[0]]),
            (1, 1) => (2, &[small(1), common[4], common[5]]),
            (1, 2) => (3, &[large(1), small(1), common[4]]),
            (2, 0) => (2, &[small(2), common[5], common[4]]),
            (2, 1) => (2, &[large(2), common[1], small(2)]),
            (2, 2) => (2, &[large(2), small(2), common[5]]),
            (3, 0) => (0, &[small(0), small(1), small(2)]),
            (3, 1) => (0, &[large(0), large(1), large(2)]),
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
        let tile_candidates = spawn_tile_candidates(scenario_index);
        let offset =
            (self.seed as i64).wrapping_sub(999).unsigned_abs() + (3 * region + encounter) as u64;
        let reg16 = region as u16;
        let mut ranked = [(0u8, battle::Job::Goblin, 0u8, 0u16); 3];
        let enemy_len = jobs.len();
        for (slot, &job_id) in jobs.iter().enumerate() {
            let (base, factor, rank) = enemy_stats(job_id);
            let scaling = match factor {
                1 => 1 + reg16 + u16::from(reg16 >= 1),
                2 => 2 + 2 * reg16,
                3 => 1 + 2 * reg16 + u16::from(reg16 >= 2),
                _ => unreachable!(),
            };
            let tile =
                tile_candidates[slot][(offset % tile_candidates[slot].len() as u64) as usize];
            let job = battle::Job::enemy_for_id(job_id)?;
            let mut pos = slot;
            while pos > 0 && ranked[pos - 1].0 > rank {
                ranked[pos] = ranked[pos - 1];
                pos -= 1;
            }
            ranked[pos] = (rank, job, tile, base + scaling);
        }
        let enemies = std::array::from_fn(|i| (ranked[i].1, ranked[i].2, ranked[i].3));
        Some(InlineEncounter {
            encounter,
            biome_id: current.biome_id,
            scenario_index,
            minions_per_turn,
            enemies,
            enemy_len,
        })
    }

    pub fn from_seed(seed: u64) -> Self {
        let mut world = Pcg32::new(seed);
        let mut biomes = REGIONAL;
        let mut biome_len = biomes.len();
        let regional: [(&str, &str, &str); 3] = std::array::from_fn(|_| {
            let index = world.bounded(biome_len as u32) as usize;
            let picked = biomes[index];
            biomes.copy_within(index + 1..biome_len, index);
            biome_len -= 1;
            picked
        });
        // Bosses are drawn before maps, including a draw for the last boss.
        let boss_indices = draw_modulo(&mut world, &[0, 1, 2]);
        let regions = std::array::from_fn(|i| LegendRegion {
            biome_id: regional.get(i).map_or("BOSS_BIOME", |b| b.0),
            scenario_indices: draw_modulo(&mut world, SCENARIO_POOLS[i]),
        });

        // The original builds each pool from a separate copy of the initial
        // world RNG; a zero-slot entry for score 1 consumes a draw in both.
        let mut enemy_rng = Pcg32::new(seed);
        enemy_rng.next();
        let singles: [_; 4] = draw_modulo(&mut enemy_rng, &SINGLES);
        let mut enemy_rng = Pcg32::new(seed);
        enemy_rng.next();
        let globals: [_; 2] = draw_modulo(&mut enemy_rng, &GLOBALS);
        Self {
            seed,
            regions,
            boss_indices,
            common_enemy_ids: [
                singles[0], singles[1], singles[2], singles[3], globals[0], globals[1],
            ],
            first_enemy_ids: [regional[0].1, singles[0], globals[0]],
        }
    }

    pub fn regions(&self) -> &[LegendRegion; 4] {
        &self.regions
    }

    pub fn boss_indices(&self) -> &[u8; 3] {
        &self.boss_indices
    }

    pub fn common_enemy_ids(&self) -> &[&'static str; 6] {
        &self.common_enemy_ids
    }

    /// Enemy jobs in scenario spawn-slot order, before event ordering.
    pub fn first_enemy_ids(&self) -> &[&'static str; 3] {
        &self.first_enemy_ids
    }

    /// First encounter using the fixed champion deployments from the oracle.
    /// Returned in the order in which the game creates the enemies.
    pub fn first_enemy_starts(&self) -> [LegendEnemyStart; 3] {
        self.encounter(0, 0).unwrap().enemies.try_into().unwrap()
    }

    /// Setup along the original linear route, using zero-based region and encounter indices.
    pub fn encounter(&self, region: usize, encounter: usize) -> Option<LegendEncounter> {
        let current = self.regions.get(region)?;
        let scenario_index = *current.scenario_indices.get(encounter)?;
        let regional: [_; 3] = std::array::from_fn(|i| {
            let route = &self.regions[i];
            REGIONAL
                .iter()
                .find(|entry| entry.0 == route.biome_id)
                .unwrap()
        });
        let small = |i: usize| regional[i].1;
        let large = |i: usize| regional[i].2;
        let common = self.common_enemy_ids;
        // Each common slot cycles its own filtered pool. The boss region uses
        // enemies from the preceding three regions in route order.
        let (minions_per_turn, jobs): (u8, &[_]) = match (region, encounter) {
            (0, 0) => (2, &self.first_enemy_ids),
            (0, 1) => (2, &[small(0), common[5], common[1]]),
            (0, 2) => (3, &[small(0), common[2], large(0)]),
            (1, 0) => (2, &[small(1), common[3], common[0]]),
            (1, 1) => (2, &[small(1), common[4], common[5]]),
            (1, 2) => (3, &[large(1), small(1), common[4]]),
            (2, 0) => (2, &[small(2), common[5], common[4]]),
            (2, 1) => (2, &[large(2), common[1], small(2)]),
            (2, 2) => (2, &[large(2), small(2), common[5]]),
            (3, 0) => (0, &[small(0), small(1), small(2)]),
            (3, 1) => (0, &[large(0), large(1), large(2)]),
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
        let candidates = spawn_candidates(scenario_index);
        let offset =
            (self.seed as i64).wrapping_sub(999).unsigned_abs() + (3 * region + encounter) as u64;
        let mut enemies: Vec<_> = jobs
            .iter()
            .enumerate()
            .map(|(slot, &job_id)| {
                let (base, factor, _) = enemy_stats(job_id);
                let region = region as u16;
                let scaling = match factor {
                    1 => 1 + region + u16::from(region >= 1),
                    2 => 2 + 2 * region,
                    3 => 1 + 2 * region + u16::from(region >= 2),
                    _ => unreachable!(),
                };
                LegendEnemyStart {
                    job_id,
                    coordinates: candidates[slot]
                        [(offset % candidates[slot].len() as u64) as usize],
                    health: base + scaling,
                }
            })
            .collect();
        enemies.sort_by_key(|enemy| enemy_stats(enemy.job_id).2);
        Some(LegendEncounter {
            region,
            encounter,
            biome_id: current.biome_id,
            scenario_index,
            minions_per_turn,
            spawn_jobs: jobs.to_vec(),
            enemies,
        })
    }
}

// Base HP, Legend scaling factor, and shipped enemy-order rank (zero based).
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
        let index = rng.next() as usize % len;
        let picked = buf[index];
        buf.copy_within(index + 1..len, index);
        len -= 1;
        picked
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_legend_maps_have_three_spawn_slots() {
        for &scenario in SCENARIO_POOLS.iter().flat_map(|pool| pool.iter()) {
            assert!(
                spawn_candidates(scenario)
                    .iter()
                    .all(|slot| !slot.is_empty()),
                "scenario {scenario}"
            );
        }
    }
}
