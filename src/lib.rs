pub mod batch;
pub mod camp;
mod ffi;
pub mod legend;
mod rng;
pub mod route;
pub mod settlement;
pub mod upgrades;

use rng::Pcg32;
use serde::{Deserialize, Serialize};
use std::sync::OnceLock;

pub const SCENARIO: &str = "simple-arena";
pub const TILE_COUNT: usize = 31;
pub const UNIT_COUNT: usize = 4;
pub const ACTION_COUNT: usize = 1 + 3 * TILE_COUNT;
pub const EPISODE_LIMIT: usize = 256;
pub const JOBS: [&str; UNIT_COUNT] = ["TEMPLAR_JOB", "ACOLYTE_JOB", "GLADIATOR_JOB", "GOBLIN_JOB"];

const EMPTY: u8 = u8::MAX;

#[derive(Deserialize)]
struct BoardData {
    tiles: Vec<TileData>,
    units: [(String, [i8; 2], u8, u8); UNIT_COUNT],
}

#[derive(Deserialize)]
struct ScenarioData {
    index: u16,
    scenario: String,
    spawns: Vec<[i8; 2]>,
    #[serde(flatten)]
    board: BoardData,
}

#[derive(Deserialize)]
struct TileData {
    pos: [i8; 2],
    blocked: bool,
    neighbors: Vec<[i8; 2]>,
    rays: [Vec<[i8; 2]>; 4],
    distance: Vec<u8>,
    paths: Vec<Vec<u8>>,
}

const MAX_MOVE_RANGE: usize = 9;

#[derive(Clone, Copy, Default)]
struct Path {
    len: u8,
    steps: [u8; MAX_MOVE_RANGE],
}

pub struct Board {
    pub coords: [[i8; 2]; TILE_COUNT],
    blocked: u32,
    neighbors: [u32; TILE_COUNT],
    rays: [u32; TILE_COUNT],
    directional_rays: [[u32; 4]; TILE_COUNT],
    free_degree: [u8; TILE_COUNT],
    distance: [[u8; TILE_COUNT]; TILE_COUNT],
    paths: [[Path; TILE_COUNT]; TILE_COUNT],
    legal: [[u32; TILE_COUNT]; 3],
    reach_within: [[u32; MAX_MOVE_RANGE + 1]; TILE_COUNT],
    unblocked_reach_within: [[u32; MAX_MOVE_RANGE + 1]; TILE_COUNT],
    base_obs: [i16; TILE_COUNT * 7],
    initial_pos: [u8; UNIT_COUNT],
    pub max_hp: [u8; UNIT_COUNT],
    pub move_range: [u8; UNIT_COUNT],
}

pub fn board() -> &'static Board {
    static DATA: OnceLock<Board> = OnceLock::new();
    DATA.get_or_init(|| {
        Board::from_data(serde_json::from_str(include_str!("../data/simple-arena.json")).unwrap())
    })
}

pub struct SquireMap {
    pub original_index: u16,
    pub original_id: String,
    pub board: Board,
    spawns: Vec<u8>,
}

/// Original progress-zero scenario order, instantiated on the Ruins tile layout.
pub fn squire_maps() -> &'static [SquireMap] {
    static MAPS: OnceLock<Vec<SquireMap>> = OnceLock::new();
    MAPS.get_or_init(|| {
        let data: Vec<ScenarioData> =
            serde_json::from_str(include_str!("../data/squire-ruins-maps.json")).unwrap();
        data.into_iter()
            .map(|data| {
                let board = Board::from_data(data.board);
                let spawns: Vec<_> = data
                    .spawns
                    .into_iter()
                    .map(|pos| board.coords.iter().position(|&p| p == pos).unwrap() as u8)
                    .collect();
                assert!(!spawns.is_empty());
                assert!(spawns.iter().all(
                    |&i| board.blocked & (1 << i) == 0 && !board.initial_pos[..3].contains(&i)
                ));
                SquireMap {
                    original_index: data.index,
                    original_id: data.scenario,
                    board,
                    spawns,
                }
            })
            .collect()
    })
}

impl Board {
    pub fn blocked_tiles(&self) -> u32 {
        self.blocked
    }

    fn from_data(raw: BoardData) -> Self {
        assert_eq!(raw.units[3].0, JOBS[3]);
        Self::from_legend_map(raw)
    }

    fn from_legend_map(raw: BoardData) -> Self {
        assert_eq!(raw.tiles.len(), TILE_COUNT);
        let coords = std::array::from_fn(|i| raw.tiles[i].pos);
        let index = |pos| coords.iter().position(|&p| p == pos).unwrap();
        let blocked = raw
            .tiles
            .iter()
            .enumerate()
            .fold(0, |b, (i, tile)| b | (u32::from(tile.blocked) << i));
        let neighbors = std::array::from_fn(|i| {
            raw.tiles[i]
                .neighbors
                .iter()
                .fold(0, |b, &p| b | (1 << index(p)))
        });
        let directional_rays = std::array::from_fn(|i| {
            std::array::from_fn(|direction| {
                raw.tiles[i].rays[direction]
                    .iter()
                    .fold(0, |mask, &p| mask | (1 << index(p)))
            })
        });
        let rays =
            directional_rays.map(|directions| directions.into_iter().fold(0, |all, ray| all | ray));
        let distance =
            std::array::from_fn(|i| raw.tiles[i].distance.as_slice().try_into().unwrap());
        let paths = std::array::from_fn(|i| {
            std::array::from_fn(|j| {
                let path = &raw.tiles[i].paths[j];
                let mut p = Path::default();
                if !path.is_empty() && path.len() <= p.steps.len() {
                    p.len = path.len() as u8;
                    p.steps[..path.len()].copy_from_slice(path);
                }
                p
            })
        });
        let move_range = std::array::from_fn(|i| raw.units[i].3);
        let reach_within = std::array::from_fn(|from| {
            std::array::from_fn(|range| {
                (0..TILE_COUNT).fold(0u32, |b, to| {
                    let len = paths[from][to].len as usize;
                    b | (u32::from(from != to && len != 0 && len <= range) << to)
                })
            })
        });
        let unblocked_reach_within = std::array::from_fn(|from| {
            let mut masks = [0u32; MAX_MOVE_RANGE + 1];
            let mut reached = 1u32 << from;
            let mut frontier = reached;
            for mask in masks.iter_mut().skip(1) {
                let mut next = 0u32;
                let mut f = frontier;
                while f != 0 {
                    let t = f.trailing_zeros() as usize;
                    f &= f - 1;
                    next |= neighbors[t];
                }
                frontier = next & !reached;
                reached |= frontier;
                *mask = reached & !(1u32 << from);
            }
            masks
        });
        let legal = std::array::from_fn(|actor| {
            let range = usize::from(move_range[actor]);
            std::array::from_fn(|i| reach_within[i][range])
        });
        for (i, job) in JOBS[..3].iter().enumerate() {
            assert_eq!(&raw.units[i].0, job);
        }
        let mut base_obs = [0i16; TILE_COUNT * 7];
        for (tile, [x, y]) in coords.iter().copied().enumerate() {
            let start = tile * 7;
            base_obs[start] = i16::from(x);
            base_obs[start + 1] = i16::from(y);
            base_obs[start + 2] = ((blocked >> tile) & 1) as i16;
        }
        Board {
            coords,
            blocked,
            neighbors,
            rays,
            directional_rays,
            free_degree: std::array::from_fn(|i| (neighbors[i] & !blocked).count_ones() as u8),
            distance,
            paths,
            legal,
            reach_within,
            unblocked_reach_within,
            base_obs,
            initial_pos: std::array::from_fn(|i| index(raw.units[i].1) as u8),
            max_hp: std::array::from_fn(|i| raw.units[i].2),
            move_range,
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u8)]
pub enum Outcome {
    Ongoing = 0,
    Victory = 1,
    Defeat = 2,
}

/// Verified passives in the arena fixtures. Equip one before starting battle.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
#[repr(u8)]
pub enum ArenaUpgrade {
    #[default]
    None = 0,
    Pathos = 1,
    LastRites = 2,
    AxeBoomerang = 3,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum StepError {
    EpisodeOver,
    IllegalAction(u16),
}

impl std::fmt::Display for StepError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match *self {
            Self::EpisodeOver => f.write_str("episode is over"),
            Self::IllegalAction(id) => write!(f, "illegal action {id}"),
        }
    }
}

impl std::error::Error for StepError {}

/// Public state: turn, outcome code, action count, total overkill, and per-unit (x, y, hp, used).
/// Seed, RNG state and future random targets are intentionally absent.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct Observation(
    pub u16,
    pub u8,
    pub u16,
    pub u16,
    pub [[i16; 4]; UNIT_COUNT],
);

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Step {
    pub reward: i8,
    pub terminated: bool,
    pub truncated: bool,
}

/// Action 0 ends the turn; 1 + actor * TILE_COUNT + destination uses a basic skill.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct LegalActions(u128);

impl LegalActions {
    /// Least significant bit is action zero. Bits beyond ACTION_COUNT are zero.
    pub fn words(self) -> [u64; 2] {
        [self.0 as u64, (self.0 >> 64) as u64]
    }

    pub fn contains(self, action: u16) -> bool {
        action < ACTION_COUNT as u16 && (self.0 >> action) & 1 != 0
    }

    pub fn iter(self) -> impl Iterator<Item = u16> {
        let mut mask = self.0;
        std::iter::from_fn(move || {
            if mask == 0 {
                return None;
            }
            let id = mask.trailing_zeros() as u16;
            mask &= mask - 1;
            Some(id)
        })
    }

    pub fn select(self, random: u32) -> Option<u16> {
        let count = self.0.count_ones();
        if count == 0 {
            None
        } else {
            self.iter().nth((random % count) as usize)
        }
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Environment {
    rng: Pcg32,
    pos: [u8; UNIT_COUNT],
    hp: [u8; UNIT_COUNT],
    used: u8,
    turn: u16,
    steps: u16,
    actions: u16,
    overkill: u16,
    outcome: Outcome,
    fire_waves: bool,
    wisps: [(u8, u8); 2], // (tile, hp); one spawn per turn, two-turn maximum lifetime
    minions_killed: u16,
    upgrade: ArenaUpgrade,
    squire_map: Option<u8>,
}

impl Environment {
    pub fn new(seed: u64) -> Self {
        Self::with_fire_waves(seed, false)
    }

    /// Simple Arena geometry and roster with one original Fire Wisp reinforcement per turn.
    pub fn fire_waves(seed: u64) -> Self {
        Self::with_fire_waves(seed, true)
    }

    fn with_fire_waves(seed: u64, fire_waves: bool) -> Self {
        Self::arena(seed, fire_waves, ArenaUpgrade::None)
    }

    pub fn arena(seed: u64, fire_waves: bool, upgrade: ArenaUpgrade) -> Self {
        Self::initialize(seed, fire_waves, upgrade, None)
    }

    /// First Squire encounter rules, conditioned on a Ruins start and explicit map.
    /// The seed is used as both run and fresh battle seed for this replay boundary.
    pub fn squire_ruins(seed: u64, map: usize, upgrade: ArenaUpgrade) -> Option<Self> {
        if map >= squire_maps().len() {
            return None;
        }
        Some(Self::initialize(
            seed,
            true,
            upgrade,
            Some(u8::try_from(map).ok()?),
        ))
    }

    pub fn squire_map(&self) -> Option<usize> {
        self.squire_map.map(usize::from)
    }

    fn board(&self) -> &'static Board {
        self.squire_map()
            .map_or_else(board, |i| &squire_maps()[i].board)
    }

    fn initialize(
        seed: u64,
        fire_waves: bool,
        upgrade: ArenaUpgrade,
        squire_map: Option<u8>,
    ) -> Self {
        let map = squire_map.map(|i| &squire_maps()[usize::from(i)]);
        let b = map.map_or_else(board, |m| &m.board);
        let mut pos = b.initial_pos;
        if let Some(map) = map {
            let offset = (seed as i64).wrapping_sub(999).unsigned_abs();
            pos[3] = map.spawns[(offset % map.spawns.len() as u64) as usize];
        }
        let mut env = Self {
            rng: Pcg32::new(seed),
            pos,
            hp: b.max_hp,
            used: 0,
            turn: 1,
            steps: 0,
            actions: 0,
            overkill: 0,
            outcome: Outcome::Ongoing,
            fire_waves,
            wisps: [(0, 0); 2],
            minions_killed: 0,
            upgrade,
            squire_map,
        };
        if fire_waves {
            env.spawn_wisp(b);
        }
        env
    }

    pub fn reset(&mut self, seed: u64) {
        *self = Self::initialize(seed, self.fire_waves, self.upgrade, self.squire_map);
    }

    pub fn wisps(&self) -> impl Iterator<Item = (u8, u8)> {
        let mut wisps = self.wisps;
        wisps.sort_unstable();
        wisps.into_iter().filter(|&(_, hp)| hp != 0)
    }

    /// A settlement token is available only after a battle won by the player.
    pub fn victory_xp(&self) -> Option<settlement::VictoryXp> {
        (self.outcome == Outcome::Victory).then(|| {
            settlement::VictoryXp::simple_arena(
                self.minions_killed,
                self.overkill,
                self.actions,
                self.hp[..3].iter().filter(|&&hp| hp != 0).count() as u8,
            )
        })
    }

    pub fn outcome(&self) -> Outcome {
        self.outcome
    }

    pub fn truncated(&self) -> bool {
        self.outcome == Outcome::Ongoing && self.steps as usize >= EPISODE_LIMIT
    }

    pub fn finished(&self) -> bool {
        self.outcome != Outcome::Ongoing || self.truncated()
    }

    pub fn legal_actions(&self) -> LegalActions {
        if self.finished() {
            return LegalActions(0);
        }
        let mut mask = 1;
        let b = self.board();
        for actor in 0..3 {
            if self.hp[actor] != 0 && (self.used >> actor) & 1 == 0 {
                mask |=
                    (b.legal[actor][self.pos[actor] as usize] as u128) << (1 + TILE_COUNT * actor);
            }
        }
        LegalActions(mask)
    }

    pub fn observation(&self) -> Observation {
        let b = self.board();
        Observation(
            self.turn,
            self.outcome as u8,
            self.actions,
            self.overkill,
            std::array::from_fn(|i| {
                let [x, y] = b.coords[self.pos[i] as usize];
                [
                    x.into(),
                    y.into(),
                    self.hp[i].into(),
                    ((self.used >> i) & 1).into(),
                ]
            }),
        )
    }

    pub fn step(&mut self, action: u16) -> Result<Step, StepError> {
        self.step_with_legal(action, self.legal_actions())
    }

    fn step_with_legal(&mut self, action: u16, legal: LegalActions) -> Result<Step, StepError> {
        if legal.0 == 0 {
            return Err(StepError::EpisodeOver);
        }
        if !legal.contains(action) {
            return Err(StepError::IllegalAction(action));
        }
        self.steps += 1;
        if action == 0 {
            self.end_turn();
        } else {
            let n = usize::from(action - 1);
            self.use_skill(n / TILE_COUNT, n % TILE_COUNT);
        }
        Ok(Step {
            reward: match self.outcome {
                Outcome::Ongoing => 0,
                Outcome::Victory => 1,
                Outcome::Defeat => -1,
            },
            terminated: self.outcome != Outcome::Ongoing,
            truncated: self.truncated(),
        })
    }

    fn use_skill(&mut self, actor: usize, destination: usize) {
        let b = self.board();
        let start = self.pos[actor];
        let path = b.paths[start as usize][destination];
        let mut swaps = [0; UNIT_COUNT];
        let mut wisp_swaps = [0; 2];
        let mut previous = start;
        for (k, &tile) in path.steps[..path.len as usize].iter().enumerate() {
            for (i, swap) in swaps.iter_mut().enumerate() {
                if self.hp[i] != 0 && self.pos[i] == tile {
                    self.pos[i] = previous;
                    *swap = k as u8 + 1;
                    break;
                }
            }
            if self.fire_waves {
                for ((pos, hp), swap) in self.wisps.iter_mut().zip(&mut wisp_swaps) {
                    if *hp != 0 && *pos == tile {
                        *pos = previous;
                        *swap = k as u8 + 1;
                        break;
                    }
                }
            }
            previous = tile;
        }
        self.pos[actor] = destination as u8;
        let area = if actor == 0 {
            b.neighbors[destination]
        } else {
            b.rays[destination]
        };
        let mut targets = 0u8;
        for (i, &p) in self.pos.iter().enumerate() {
            if self.hp[i] != 0 && (area >> p) & 1 != 0 {
                targets |= 1 << i;
            }
        }
        let allies = (targets & 0b0111).count_ones() as u8;
        let mut friendly_fire = false;
        let mut champion_deaths = 0;
        for (i, &swapped_at) in swaps.iter().enumerate() {
            let damage = match actor {
                0 if (targets >> i) & 1 != 0 => 2 + if swapped_at != 0 { 3 } else { 0 },
                1 if (targets >> i) & 1 != 0 => {
                    if i < 3 {
                        1
                    } else {
                        3 + allies
                    }
                }
                2 => swapped_at,
                _ => 0,
            };
            if damage != 0 {
                self.damage(i, damage, true);
                if i < 3 {
                    friendly_fire = true;
                    champion_deaths += u8::from(self.hp[i] == 0);
                }
            }
        }
        if self.fire_waves {
            for ((pos, hp), swapped_at) in self.wisps.iter_mut().zip(wisp_swaps) {
                if *hp == 0 {
                    continue;
                }
                let in_area = (area >> *pos) & 1 != 0;
                let amount = match actor {
                    0 if in_area => 2 + 3 * u8::from(swapped_at != 0),
                    1 if in_area => 3 + allies,
                    2 => swapped_at,
                    _ => 0,
                };
                self.overkill += u16::from(amount.saturating_sub(*hp));
                *hp = hp.saturating_sub(amount);
                self.minions_killed += u16::from(*hp == 0);
            }
        }
        self.used |= 1 << actor;
        self.actions += 1;
        self.check_outcome();
        self.acolyte_response(friendly_fire, champion_deaths);
        if self.upgrade == ArenaUpgrade::AxeBoomerang
            && actor != 2
            && self.hp[2] != 0
            && self.outcome == Outcome::Ongoing
        {
            if swaps[3] != 0 {
                self.damage(3, 1, true);
            }
            for ((_, hp), moved) in self.wisps.iter_mut().zip(wisp_swaps) {
                if moved != 0 && *hp != 0 {
                    *hp -= 1;
                    self.minions_killed += u16::from(*hp == 0);
                }
            }
            self.check_outcome();
        }
    }

    fn acolyte_response(&mut self, friendly_fire: bool, champion_deaths: u8) {
        if self.hp[1] == 0 || self.outcome != Outcome::Ongoing {
            return;
        }
        let (hits, damage) = match self.upgrade {
            ArenaUpgrade::Pathos if friendly_fire => (1, 2),
            ArenaUpgrade::LastRites => (champion_deaths, 4),
            _ => return,
        };
        for _ in 0..hits {
            self.damage(3, damage, true);
            self.check_outcome();
            if self.outcome != Outcome::Ongoing {
                break;
            }
        }
    }

    fn damage(&mut self, i: usize, amount: u8, player: bool) {
        let hp = self.hp[i];
        if player && i == 3 {
            self.overkill += u16::from(amount.saturating_sub(hp));
        }
        self.hp[i] = hp.saturating_sub(amount);
    }

    fn check_outcome(&mut self) {
        if self.hp[..3] == [0; 3] {
            self.outcome = Outcome::Defeat;
        } else if self.hp[3] == 0 {
            self.outcome = Outcome::Victory;
        }
    }

    fn end_turn(&mut self) {
        let b = self.board();
        let mut wisp_occupancy = 0;
        if self.fire_waves {
            for (pos, hp) in &mut self.wisps {
                self.minions_killed += u16::from(*hp == 1);
                *hp = hp.saturating_sub(1);
                if *hp != 0 {
                    wisp_occupancy |= 1 << *pos;
                }
            }
        }
        let from = self.pos[3] as usize;
        let mut candidates = [EMPTY; 3];
        let mut count = 0;
        let mut best = EMPTY;
        for i in 0..3 {
            if self.hp[i] == 0 {
                continue;
            }
            let distance = b.distance[from][self.pos[i] as usize];
            if distance < best {
                best = distance;
                count = 0;
            }
            if distance == best {
                candidates[count] = i as u8;
                count += 1;
            }
        }
        let target = candidates[(self.rng.next() % count as u32) as usize] as usize;
        self.rng.next(); // The single-target skill samples the selected list again at execution.
        self.damage(target, 2 + u8::from(wisp_occupancy != 0), false);
        self.check_outcome();
        self.acolyte_response(false, u8::from(self.hp[target] == 0));
        if self.outcome == Outcome::Victory {
            return;
        }
        let mut occupied = wisp_occupancy;
        let mut living = [0; 3];
        let mut n = 0;
        for i in 0..3 {
            if self.hp[i] != 0 {
                occupied |= 1 << self.pos[i];
                living[n] = self.pos[i] as usize;
                n += 1;
            }
        }
        let mut best_tiles = 0u32;
        let mut best_score = u32::MAX;
        let mut mask = b.neighbors[from] & !(occupied | b.blocked);
        while mask != 0 {
            let tile = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            let sum: u32 = living[..n]
                .iter()
                .map(|&i| u32::from(b.distance[tile][i]))
                .sum();
            let average = if n == 0 { 0 } else { sum.div_ceil(n as u32) };
            let score = average + u32::from(4 - b.free_degree[tile]);
            if score < best_score {
                best_score = score;
                best_tiles = 0;
            }
            if score == best_score {
                best_tiles |= 1 << tile;
            }
        }
        match best_tiles.count_ones() {
            0 => {}
            1 => self.pos[3] = best_tiles.trailing_zeros() as u8,
            count => {
                let k = self.rng.bounded(count);
                for _ in 0..k {
                    best_tiles &= best_tiles - 1;
                }
                self.pos[3] = best_tiles.trailing_zeros() as u8;
            }
        }
        if self.outcome == Outcome::Ongoing {
            self.turn += 1;
            for i in 0..3 {
                if self.hp[i] != 0 {
                    self.used &= !(1 << i);
                }
            }
            if self.fire_waves {
                self.spawn_wisp(b);
            }
        }
    }

    fn spawn_wisp(&mut self, b: &Board) {
        let mut occupied = 0u32;
        for (&pos, &hp) in self
            .pos
            .iter()
            .zip(&self.hp)
            .chain(self.wisps.iter().map(|(p, h)| (p, h)))
        {
            if hp != 0 {
                occupied |= 1 << pos;
            }
        }
        let free = ((1 << TILE_COUNT) - 1) & !(occupied | b.blocked);
        let mut best = (0, 0);
        let mut ties = 0u32;
        for tile in BitIndexes(free) {
            let degree = (b.neighbors[tile] & free).count_ones();
            let sum: u32 = BitIndexes(occupied)
                .map(|p| u32::from(b.distance[tile][p]))
                .sum();
            let score = (degree, u32::MAX - sum);
            if score > best {
                best = score;
                ties = 0;
            }
            if score == best {
                ties |= 1 << tile;
            }
        }
        let picked = match ties.count_ones() {
            0 => return,
            1 => ties.trailing_zeros() as usize,
            n => BitIndexes(ties).nth(self.rng.bounded(n) as usize).unwrap(),
        };
        let slot = self.wisps.iter_mut().find(|(_, hp)| *hp == 0).unwrap();
        *slot = (picked as u8, 2);
    }
}

struct BitIndexes(u32);

impl Iterator for BitIndexes {
    type Item = usize;

    fn next(&mut self) -> Option<usize> {
        if self.0 == 0 {
            return None;
        }
        let bit = self.0.trailing_zeros() as usize;
        self.0 &= self.0 - 1;
        Some(bit)
    }
}

/// Deterministic benchmark policy, independent of game randomness.
pub fn policy_action(state: &mut u32, legal: LegalActions) -> Option<u16> {
    *state = state.wrapping_mul(1664525).wrapping_add(1013904223);
    legal.select(*state)
}

pub fn fold_observation(mut digest: u32, action: u16, o: Observation) -> u32 {
    let header = [
        u32::from(action),
        o.0.into(),
        o.1.into(),
        o.2.into(),
        o.3.into(),
    ];
    for n in header
        .into_iter()
        .chain(o.4.into_iter().flatten().map(|n| n as u32))
    {
        digest = digest.wrapping_mul(31).wrapping_add(n);
    }
    digest
}

pub fn rollout(seed: u64, mut on_step: impl FnMut(usize, LegalActions, u16, Observation)) -> usize {
    let mut env = Environment::new(seed);
    let mut policy = seed as u32;
    for i in 0..EPISODE_LIMIT {
        let legal = env.legal_actions();
        let Some(action) = policy_action(&mut policy, legal) else {
            return i;
        };
        env.step_with_legal(action, legal).unwrap();
        on_step(i, legal, action, env.observation());
    }
    EPISODE_LIMIT
}
