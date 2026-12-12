//! Inner loop of the policy-guided Python search. Python retains root scheduling
//! and supplies model evaluations in the order requested by this engine.
use super::{
    LEGEND_FULL_ACTIONS as ACTIONS, LEGEND_FULL_OBS as OBS, LEGEND_PREVIEW_DIM, LegendBatch,
};
use crate::StepError;
use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hash, Hasher};

const PREVIEW: usize = ACTIONS * LEGEND_PREVIEW_DIM;

#[derive(Default)]
struct StateHasher(u64);

impl Hasher for StateHasher {
    fn finish(&self) -> u64 {
        self.0
    }

    fn write(&mut self, bytes: &[u8]) {
        let (words, tail) = bytes.as_chunks::<8>();
        for word in words {
            self.write_u64(u64::from_ne_bytes(*word));
        }
        for &byte in tail {
            self.write_u64(u64::from(byte));
        }
    }

    fn write_u64(&mut self, value: u64) {
        self.0 = (self.0.rotate_left(5) ^ value).wrapping_mul(0x517c_c1b7_2722_0a95);
    }
}

#[derive(Eq, Hash, PartialEq)]
struct StateKey {
    obs: [i16; OBS],
    legal: [u8; ACTIONS.div_ceil(8)],
}

impl StateKey {
    fn new(obs: &[i16], actions: &[u16]) -> Self {
        let mut legal = [0; ACTIONS.div_ceil(8)];
        for &action in actions {
            let action = usize::from(action);
            legal[action / 8] |= 1 << (7 - action % 8);
        }
        Self {
            obs: obs.try_into().expect("observation width"),
            legal,
        }
    }
}

#[derive(Default)]
struct Edge {
    visits: u32,
    total: f64,
    welford_mean: f64,
    welford_m2: f64,
    children: HashMap<StateKey, usize, BuildHasherDefault<StateHasher>>,
}

struct Node {
    actions: Box<[u16]>,
    log_prior: Box<[f64]>,
    value: f64,
    edges: Vec<(usize, usize)>,
}

fn normalize_log_policy(values: &mut [f64]) {
    let max = values
        .iter()
        .copied()
        .reduce(f64::max)
        .expect("legal actions");
    let sum = values
        .iter_mut()
        .map(|x| {
            *x -= max;
            x.exp()
        })
        .sum::<f64>();
    let log_sum = sum.ln();
    for x in values {
        *x -= log_sum;
    }
}

impl Node {
    fn new(actions: Vec<u16>, logits: &[f32], value: f64) -> Self {
        let mut log_prior: Box<[_]> = actions
            .iter()
            .map(|&a| f64::from(logits[usize::from(a)]))
            .collect();
        normalize_log_policy(&mut log_prior);
        Self {
            actions: actions.into_boxed_slice(),
            log_prior,
            value,
            edges: Vec::new(),
        }
    }

    fn select(&mut self, arena: &mut Vec<Edge>) -> (u16, usize) {
        let mut action_scores = [0.0; ACTIONS];
        let mut visits = [0; ACTIONS];
        let scores = &mut action_scores[..self.actions.len()];
        let n = self
            .edges
            .iter()
            .map(|&(_, edge)| u64::from(arena[edge].visits))
            .sum::<u64>();
        let total = self
            .edges
            .iter()
            .map(|&(_, edge)| arena[edge].total)
            .sum::<f64>();
        let denom = (1 + n) as f64;
        scores.fill((self.value + total) / denom);
        for &(index, id) in &self.edges {
            let edge = &arena[id];
            if edge.visits > 0 {
                scores[index] = edge.total / f64::from(edge.visits);
                visits[index] = edge.visits;
            }
        }
        let min = scores.iter().copied().reduce(f64::min).unwrap();
        let spread = scores.iter().copied().reduce(f64::max).unwrap() - min;
        for (q, &prior) in scores.iter_mut().zip(&self.log_prior) {
            *q = prior
                + if spread > 1e-12 {
                    (*q - min) / spread
                } else {
                    0.0
                };
        }
        normalize_log_policy(scores);
        let mut chosen = 0;
        let mut best = f64::NEG_INFINITY;
        for (index, (&logp, &n)) in scores.iter().zip(&visits).enumerate() {
            let score = logp.exp() - f64::from(n) / denom;
            if score > best {
                chosen = index;
                best = score;
            }
        }
        let edge = self
            .edges
            .iter()
            .find(|&&(index, _)| index == chosen)
            .map(|&(_, id)| id)
            .unwrap_or_else(|| {
                let id = arena.len();
                arena.push(Edge::default());
                self.edges.push((chosen, id));
                id
            });
        (self.actions[chosen], edge)
    }
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct Config {
    pub clear: f64,
    pub xp_scale: f64,
    pub xp_cap: f64,
    pub timeout_penalty: f64,
    pub max_battle_actions: u32,
    pub max_decisions: u32,
    pub timeout_as_defeat: u8,
    pub leaf_critic_outside: u8,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct Root {
    pub obs: [i16; OBS],
    pub battle_actions: u32,
    pub decisions: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct Lane {
    pub seed: u64,
    pub source_slot: u32,
    pub root: u32,
    pub root_edge: u32,
    pub action: u16,
}

fn cleared(obs: &[i16]) -> i32 {
    if obs[0] == 2 {
        12
    } else {
        (i32::from(obs[1]) * 3 + i32::from(obs[2]) + i32::from(obs[0] == 1)).min(12)
    }
}

impl Config {
    fn boundary(&self, before: &[i16], after: &[i16], native_reward: f64, timeout: bool) -> f64 {
        let delta = cleared(after) - cleared(before);
        let xp = if delta > 0 {
            self.xp_cap.min(f64::from(
                (i32::from(after[4]) - i32::from(before[4])).max(0),
            ))
        } else {
            0.0
        };
        native_reward
            + self.clear * f64::from(delta)
            + self.xp_scale * xp
            + if timeout && self.timeout_as_defeat != 0 {
                self.timeout_penalty
            } else {
                0.0
            }
    }
}

#[derive(Default)]
struct Simulation {
    root: usize,
    action: u16,
    path: Vec<usize>,
    steps: u64,
    reward: f64,
}

impl Simulation {
    fn backup(&mut self, value: f64, edges: &mut [Edge]) {
        let total = self.reward + value;
        for id in self.path.drain(..) {
            let edge = &mut edges[id];
            edge.visits += 1;
            edge.total += total;
            let delta = total - edge.welford_mean;
            edge.welford_mean += delta / f64::from(edge.visits);
            edge.welford_m2 += delta * (total - edge.welford_mean);
        }
    }
}

struct Leaf {
    slot: usize,
    head: usize,
    state: Option<(StateKey, Vec<u16>)>,
}

pub(crate) struct Output<'a> {
    pub obs: &'a mut [i16],
    pub legal: &'a mut [u8],
    pub previews: Option<&'a mut [i16]>,
}

pub(crate) const PV_MAX_LEN: usize = 8;
pub(crate) const STATS: usize = 7;
const ROOTS: usize = 0;
const SIMS: usize = 1;
const ACTION_STEPS: usize = 2;
const AUTO: usize = 3;
const INTERIOR: usize = 4;
const LEAVES: usize = 5;
const BATCHES: usize = 6;

pub(crate) struct TreeSearch {
    pub capacity: usize,
    pub root_edges: usize,
    config: Config,
    roots: Vec<Root>,
    edges: Vec<Edge>,
    nodes: Vec<Node>,
    sims: Vec<Simulation>,
    n_lanes: usize,
    actions: Vec<Option<u16>>,
    results: Vec<Option<Result<(), StepError>>>,
    obs: Vec<i16>,
    legal: Vec<u8>,
    leaves: Vec<Leaf>,
    leaf_slots: Vec<u32>,
    source_slots: Vec<usize>,
    seeds: Vec<u64>,
    stats: [u64; STATS],
}

impl TreeSearch {
    pub fn new(capacity: usize) -> Self {
        Self {
            capacity,
            root_edges: 0,
            config: Config::default(),
            roots: Vec::new(),
            edges: Vec::new(),
            nodes: Vec::new(),
            sims: (0..capacity).map(|_| Simulation::default()).collect(),
            n_lanes: 0,
            actions: vec![None; capacity],
            results: vec![None; capacity],
            obs: vec![0; capacity * OBS],
            legal: vec![0; capacity * ACTIONS],
            leaves: Vec::new(),
            leaf_slots: Vec::with_capacity(capacity),
            source_slots: Vec::with_capacity(capacity),
            seeds: Vec::with_capacity(capacity),
            stats: [0; STATS],
        }
    }

    pub fn reset(&mut self, roots: &[Root], root_edges: usize, config: Config) {
        self.roots.clear();
        self.roots.extend_from_slice(roots);
        self.nodes.clear();
        self.edges.clear();
        self.edges.resize_with(root_edges, Edge::default);
        self.root_edges = root_edges;
        self.config = config;
        self.leaves.clear();
        for sim in &mut self.sims[..self.n_lanes] {
            sim.path.clear();
        }
        self.n_lanes = 0;
        self.stats = [0; STATS];
        self.stats[ROOTS] = roots.len() as u64;
    }

    pub fn start_chunk(
        &mut self,
        source: &LegendBatch,
        scratch: &mut LegendBatch,
        lanes: &[Lane],
        output: Output<'_>,
    ) -> Result<usize, i32> {
        if self.n_lanes != 0
            || lanes.is_empty()
            || lanes.len() > self.capacity
            || lanes.iter().any(|lane| {
                lane.root as usize >= self.roots.len()
                    || lane.root_edge as usize >= self.root_edges
                    || usize::from(lane.action) >= ACTIONS
            })
        {
            return Err(-1);
        }
        self.source_slots.clear();
        self.source_slots
            .extend(lanes.iter().map(|lane| lane.source_slot as usize));
        self.seeds.clear();
        self.seeds.extend(lanes.iter().map(|lane| lane.seed));
        if !scratch.fork_battles_from(source, &self.source_slots, &self.seeds) {
            return Err(-3);
        }
        self.n_lanes = lanes.len();
        for (sim, lane) in self.sims.iter_mut().zip(lanes) {
            sim.root = lane.root as usize;
            sim.action = lane.action;
            sim.path.push(lane.root_edge as usize);
            sim.steps = 0;
            sim.reward = 0.0;
        }
        self.stats[SIMS] += lanes.len() as u64;
        self.advance(scratch, output)
    }

    pub fn pending(&self) -> usize {
        self.leaves.len()
    }

    pub fn step_leaves(
        &mut self,
        scratch: &mut LegendBatch,
        logits: &[f32],
        values: &[f32],
        output: Output<'_>,
    ) -> Result<usize, i32> {
        if self.leaves.is_empty()
            || logits.len() != self.leaves.len() * ACTIONS
            || values.len() != self.leaves.len() * 2
        {
            return Err(-1);
        }
        for (row, leaf) in self.leaves.drain(..).enumerate() {
            let sim = &mut self.sims[leaf.slot];
            let value = f64::from(values[2 * row + leaf.head]);
            if let Some((key, candidates)) = leaf.state {
                let edge = &mut self.edges[*sim.path.last().expect("leaf path")];
                let node = Node::new(candidates, &logits[row * ACTIONS..][..ACTIONS], value);
                // Python overwrites the child when two lanes visit the same unseen leaf in this batch.
                if let Some(id) = edge.children.get(&key) {
                    self.nodes[*id] = node;
                } else {
                    edge.children.insert(key, self.nodes.len());
                    self.nodes.push(node);
                }
            }
            sim.backup(value, &mut self.edges);
        }
        self.advance(scratch, output)
    }

    pub fn sync_roots(
        &self,
        visits: &mut [u32],
        totals: &mut [f64],
        stats: &mut [u64; STATS],
    ) -> bool {
        if self.n_lanes != 0 || visits.len() != self.root_edges || totals.len() != self.root_edges {
            return false;
        }
        for ((visit, total), edge) in visits.iter_mut().zip(totals).zip(&self.edges) {
            *visit = edge.visits;
            *total = edge.total;
        }
        *stats = self.stats;
        true
    }

    pub fn sync_roots_v2(
        &self,
        visits: &mut [u32],
        totals: &mut [f64],
        variances: &mut [f64],
        stats: &mut [u64; STATS],
    ) -> bool {
        if variances.len() != self.root_edges || !self.sync_roots(visits, totals, stats) {
            return false;
        }
        for (variance, edge) in variances.iter_mut().zip(&self.edges) {
            *variance = (edge.welford_m2 / f64::from(edge.visits.max(1))).max(0.0);
        }
        true
    }

    // A stochastic edge may reach several public states. Follow the most
    // visited continuation, breaking state ties by creation order.
    fn continuation(&self, edge: &Edge) -> Option<(u16, usize)> {
        let &node_id = edge.children.values().max_by_key(|&&id| {
            let visits: u64 = self.nodes[id]
                .edges
                .iter()
                .map(|&(_, e)| u64::from(self.edges[e].visits))
                .sum();
            (visits, std::cmp::Reverse(id))
        })?;
        let node = &self.nodes[node_id];
        node.edges
            .iter()
            .filter(|&&(_, e)| self.edges[e].visits > 0)
            .map(|&(i, e)| (node.actions[i], e))
            .max_by(|&(a, i), &(b, j)| {
                let (x, y) = (&self.edges[i], &self.edges[j]);
                x.visits
                    .cmp(&y.visits)
                    .then_with(|| {
                        (x.total / f64::from(x.visits)).total_cmp(&(y.total / f64::from(y.visits)))
                    })
                    .then_with(|| b.cmp(&a))
            })
    }

    pub fn extract_pv(
        &self,
        ids: &[u32],
        actions: &[u16],
        pv: &mut [i16],
        lengths: &mut [u8],
    ) -> bool {
        let n = self.roots.len();
        if self.n_lanes != 0
            || ids.len() != n
            || actions.len() != n
            || lengths.len() != n
            || n.checked_mul(PV_MAX_LEN) != Some(pv.len())
        {
            return false;
        }
        pv.fill(-1);
        for (i, row) in pv.chunks_exact_mut(PV_MAX_LEN).enumerate() {
            let mut id = ids[i] as usize;
            if id >= self.root_edges
                || usize::from(actions[i]) >= ACTIONS
                || self.edges[id].visits == 0
            {
                return false;
            }
            row[0] = actions[i] as i16;
            lengths[i] = 1;
            for cell in &mut row[1..] {
                let Some((action, next)) = self.continuation(&self.edges[id]) else {
                    break;
                };
                *cell = action as i16;
                lengths[i] += 1;
                id = next;
            }
        }
        true
    }

    fn advance(&mut self, scratch: &mut LegendBatch, mut output: Output<'_>) -> Result<usize, i32> {
        loop {
            self.actions.fill(None);
            let mut active = false;
            for (action, sim) in self.actions.iter_mut().zip(&self.sims[..self.n_lanes]) {
                if !sim.path.is_empty() {
                    *action = Some(sim.action);
                    active = true;
                }
            }
            if !active {
                self.n_lanes = 0;
                return Ok(0);
            }
            scratch
                .step_and_observe_active(
                    &self.actions,
                    &mut self.results,
                    &mut self.obs,
                    &mut self.legal,
                    OBS,
                    ACTIONS,
                )
                .map_err(|_| -1)?;
            for (slot, sim) in self.sims[..self.n_lanes].iter_mut().enumerate() {
                let Some(&last_edge) = sim.path.last() else {
                    continue;
                };
                if !matches!(self.results[slot], Some(Ok(()))) {
                    return Err(-4);
                }
                sim.steps += 1;
                self.stats[ACTION_STEPS] += 1;
                let root = &self.roots[sim.root];
                let obs = &self.obs[slot * OBS..][..OBS];
                let phase = obs[0];
                // The Legend transition ABI has no truncated steps. The action
                // cap is imposed here, as in Python's Advisor.simulate.
                let native_reward = match phase {
                    2 => 1.0,
                    3 => -1.0,
                    _ => 0.0,
                };
                let timeout = phase == 0
                    && u64::from(root.battle_actions) + sim.steps
                        >= u64::from(self.config.max_battle_actions);
                let campaign_limit =
                    u64::from(root.decisions) + sim.steps >= u64::from(self.config.max_decisions);
                let terminal =
                    native_reward != 0.0 || (timeout && self.config.timeout_as_defeat != 0);
                if terminal || phase != 0 || timeout {
                    sim.reward = self.config.boundary(&root.obs, obs, native_reward, timeout);
                }
                if terminal {
                    sim.backup(0.0, &mut self.edges);
                    continue;
                }
                let legal = &self.legal[slot * ACTIONS..][..ACTIONS];
                let mut candidates = [0; ACTIONS];
                let mut count = 0;
                for (action, &allowed) in legal.iter().enumerate() {
                    if allowed != 0 {
                        candidates[count] = action as u16;
                        count += 1;
                    }
                }
                if count == 0 {
                    return Err(-5);
                }
                let head = usize::from(phase != 0 || self.config.leaf_critic_outside != 0);
                if phase == 1 || timeout || campaign_limit {
                    self.leaves.push(Leaf {
                        slot,
                        head,
                        state: None,
                    });
                } else if count == 1 {
                    sim.action = candidates[0];
                    self.stats[AUTO] += 1;
                } else {
                    let actions = &candidates[..count];
                    let key = StateKey::new(obs, actions);
                    if let Some(&id) = self.edges[last_edge].children.get(&key) {
                        let (action, edge) = self.nodes[id].select(&mut self.edges);
                        sim.action = action;
                        sim.path.push(edge);
                        self.stats[INTERIOR] += 1;
                    } else {
                        self.leaves.push(Leaf {
                            slot,
                            head,
                            state: Some((key, actions.to_vec())),
                        });
                    }
                }
            }
            let n = self.leaves.len();
            if n == 0 {
                continue;
            }
            self.stats[LEAVES] += n as u64;
            self.stats[BATCHES] += 1;
            self.leaf_slots.clear();
            for (row, leaf) in self.leaves.iter().enumerate() {
                output.obs[row * OBS..][..OBS].copy_from_slice(&self.obs[leaf.slot * OBS..][..OBS]);
                output.legal[row * ACTIONS..][..ACTIONS]
                    .copy_from_slice(&self.legal[leaf.slot * ACTIONS..][..ACTIONS]);
                self.leaf_slots.push(leaf.slot as u32);
            }
            if let Some(previews) = output.previews.as_deref_mut()
                && !scratch.battle_previews_slots(&self.leaf_slots, &mut previews[..n * PREVIEW])
            {
                return Err(-1);
            }
            return Ok(n);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn population_variance_and_pv_ties() {
        let mut tree = TreeSearch::new(1);
        tree.root_edges = 1;
        tree.edges.resize_with(4, Edge::default);
        for value in [2.0, 4.0, 6.0] {
            let mut sim = Simulation {
                path: vec![0],
                reward: 1.0,
                ..Simulation::default()
            };
            sim.backup(value, &mut tree.edges);
        }
        let mut variance = [0.0];
        assert!(tree.sync_roots_v2(&mut [0], &mut [0.0], &mut variance, &mut [0; STATS]));
        assert_eq!(variance[0], 8.0 / 3.0);
        let mut node = Node::new(vec![8, 3], &[0.0; ACTIONS], 0.0);
        node.edges = vec![(0, 1), (1, 2)];
        tree.nodes.push(node);
        let mut other = Node::new(vec![4], &[0.0; ACTIONS], 0.0);
        other.edges = vec![(0, 3)];
        tree.nodes.push(other);
        for id in [1, 0] {
            tree.edges[0]
                .children
                .insert(StateKey::new(&[0; OBS], &[id as u16]), id);
        }
        tree.edges[1].visits = 1;
        tree.edges[2].visits = 1;
        tree.edges[3].visits = 2;
        assert_eq!(tree.continuation(&tree.edges[0]), Some((3, 2)));
        tree.edges[1].total = 1.0;
        assert_eq!(tree.continuation(&tree.edges[0]), Some((8, 1)));
        tree.roots.push(Root {
            obs: [0; OBS],
            battle_actions: 0,
            decisions: 0,
        });
        let mut pv = [0; PV_MAX_LEN];
        let mut lengths = [0];
        assert!(tree.extract_pv(&[0], &[4], &mut pv, &mut lengths));
        assert_eq!(lengths, [2]);
        assert_eq!(pv, [4, 8, -1, -1, -1, -1, -1, -1]);
        assert!(!tree.extract_pv(&[0], &[4], &mut pv[1..], &mut lengths));
        assert!(!tree.extract_pv(&[0], &[4], &mut pv, &mut []));
        tree.n_lanes = 1;
        assert!(!tree.extract_pv(&[0], &[4], &mut pv, &mut lengths));
        tree.n_lanes = 0;
        tree.edges[0].visits = 0;
        assert!(!tree.extract_pv(&[0], &[4], &mut pv, &mut lengths));
    }

    #[test]
    fn select_breaks_ties_then_penalizes_visits() {
        let mut node = Node::new(vec![3, 8], &[0.0; ACTIONS], 0.0);
        let mut edges = Vec::new();
        let (action, id) = node.select(&mut edges);
        assert_eq!(action, 3);
        edges[id].visits = 1;
        assert_eq!(node.select(&mut edges).0, 8);
    }

    #[test]
    fn boundary_caps_xp_and_applies_timeout_penalty() {
        let config = Config {
            clear: 2.0,
            xp_scale: 0.5,
            xp_cap: 4.0,
            timeout_penalty: -3.0,
            timeout_as_defeat: 1,
            ..Config::default()
        };
        assert_eq!(
            config.boundary(&[0, 0, 1, 0, 3], &[1, 0, 1, 0, 10], 0.0, false),
            4.0
        );
        assert_eq!(
            config.boundary(&[0, 0, 1, 0, 3], &[0, 0, 1, 0, 10], 0.0, true),
            -3.0
        );
    }

    #[test]
    fn compact_rows_match_full_rows_and_step_leaves_skipped_rows_untouched() {
        let mut batch = LegendBatch::full_unlock_random(&[7, 11, 13], 2).unwrap();
        let mut obs = vec![0; 3 * OBS];
        let mut legal = vec![0; 3 * ACTIONS];
        batch.observe_into(&mut obs, &mut legal, OBS, ACTIONS);
        let action = legal.iter().position(|&x| x != 0).unwrap() as u16;
        let actions = [Some(action), None, None];
        let mut results = [None; 3];
        obs[OBS..].fill(-123);
        legal[ACTIONS..].fill(9);
        batch
            .step_and_observe_active(&actions, &mut results, &mut obs, &mut legal, OBS, ACTIONS)
            .unwrap();
        assert!(matches!(results, [Some(Ok(())), None, None]));
        assert!(obs[OBS..].iter().all(|&x| x == -123));
        assert!(legal[ACTIONS..].iter().all(|&x| x == 9));
        let mut full = vec![0; 3 * PREVIEW];
        let mut compact = vec![1; 3 * PREVIEW];
        assert!(batch.battle_previews_into(None, &mut full));
        assert!(batch.battle_previews_slots(&[2, 0, 2], &mut compact));
        for (row, slot) in compact.chunks_exact(PREVIEW).zip([2, 0, 2]) {
            assert_eq!(row, &full[slot * PREVIEW..][..PREVIEW]);
        }
        assert!(!batch.battle_previews_slots(&[3], &mut compact[..PREVIEW]));
    }
}
