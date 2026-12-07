use crate::{BitIndexes, Board, Path, TILE_COUNT};

pub(in crate::legend) fn connected(board: &Board, blocked: u32, occupied: u32) -> bool {
    if occupied == 0 {
        return true;
    }
    let mut reached = 1 << occupied.trailing_zeros();
    let mut pending = reached;
    while pending != 0 && (occupied & !reached) != 0 {
        let tile = pending.trailing_zeros() as usize;
        pending &= pending - 1;
        let neighbors = board.neighbors[tile] & !(blocked | reached);
        reached |= neighbors;
        pending |= neighbors;
    }
    (occupied & !reached) == 0
}

#[inline]
pub(super) fn reachable_tiles(board: &Board, blocked: u32, from: usize, range: u8) -> u32 {
    let passable = ((1u32 << TILE_COUNT) - 1) & !blocked;
    let mut reached = 1u32 << from;
    let mut frontier = reached;
    for _ in 0..range {
        let mut next = 0u32;
        let mut f = frontier;
        while f != 0 {
            let t = f.trailing_zeros() as usize;
            f &= f - 1;
            next |= board.neighbors[t];
        }
        frontier = next & passable & !reached;
        if frontier == 0 {
            break;
        }
        reached |= frontier;
    }
    reached & !(1u32 << from)
}

#[derive(Clone, Copy, Default)]
struct Node {
    tile: u8,
    parent: u8,
    distance: u8,
    score: u8,
}

const MAX_NODES: usize = 128;

pub(super) fn shift_path(board: &Board, blocked: u32, from: usize, to: usize) -> Option<Path> {
    let mut path = Path::default();
    let limit = path.steps.len() as u8;
    let mut nodes = [Node::default(); MAX_NODES];
    nodes[0] = Node {
        tile: from as u8,
        parent: u8::MAX,
        distance: 0,
        score: 0,
    };
    let mut node_len = 1usize;
    let mut open = [0u8; MAX_NODES];
    open[0] = 0;
    let mut open_len = 1usize;
    let mut closed = 0u32;
    let mut best_open_dist = [u8::MAX; TILE_COUNT];
    best_open_dist[from] = 0;

    while open_len != 0 {
        let index = usize::from(open[0]);
        open_len -= 1;
        open[0] = open[open_len];
        let mut at = 0;
        while 2 * at + 1 < open_len {
            let left = 2 * at + 1;
            let right = left + 1;
            let mut smallest = at;
            if nodes[usize::from(open[left])].score < nodes[usize::from(open[smallest])].score {
                smallest = left;
            }
            if right < open_len
                && nodes[usize::from(open[right])].score < nodes[usize::from(open[smallest])].score
            {
                smallest = right;
            }
            if smallest == at {
                break;
            }
            open.swap(at, smallest);
            at = smallest;
        }
        let current = nodes[index];
        if current.score > limit {
            break;
        }
        let cur_tile = usize::from(current.tile);
        if cur_tile == to {
            path.len = current.distance;
            let mut cur = index;
            for step in path.steps[..usize::from(path.len)].iter_mut().rev() {
                *step = nodes[cur].tile;
                cur = usize::from(nodes[cur].parent);
            }
            return Some(path);
        }
        closed |= 1 << cur_tile;
        for tile in BitIndexes(board.neighbors[cur_tile] & !(blocked | closed)) {
            let distance = current.distance + 1;
            if best_open_dist[tile] < distance {
                continue;
            }
            if distance < best_open_dist[tile] {
                best_open_dist[tile] = distance;
            }
            if node_len >= MAX_NODES {
                continue;
            }
            let score = distance + board.distance[tile][to];
            let mut at = open_len;
            open[open_len] = node_len as u8;
            open_len += 1;
            nodes[node_len] = Node {
                tile: tile as u8,
                parent: index as u8,
                distance,
                score,
            };
            node_len += 1;
            while at != 0 {
                let parent = (at - 1) / 2;
                if nodes[usize::from(open[at])].score >= nodes[usize::from(open[parent])].score {
                    break;
                }
                open.swap(at, parent);
                at = parent;
            }
        }
    }
    None
}
