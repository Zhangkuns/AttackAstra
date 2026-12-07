use crate::{BitIndexes, Board, Path};

pub(super) fn connected(board: &Board, blocked: u32, occupied: u32) -> bool {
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

#[derive(Clone, Copy)]
struct Node {
    tile: usize,
    parent: usize,
    distance: u8,
    score: u8,
}

pub(super) fn shift_path(board: &Board, blocked: u32, from: usize, to: usize) -> Option<Path> {
    let mut path = Path::default();
    let limit = path.steps.len() as u8;
    let mut nodes = Vec::with_capacity(32);
    nodes.push(Node {
        tile: from,
        parent: usize::MAX,
        distance: 0,
        score: 0,
    });
    let mut open = vec![0usize];
    let mut closed = 0;
    while !open.is_empty() {
        // Strict comparisons implement the original heap's ordering on equal f.
        let index = open.swap_remove(0);
        let mut at = 0;
        while 2 * at + 1 < open.len() {
            let left = 2 * at + 1;
            let right = left + 1;
            let mut smallest = at;
            if nodes[open[left]].score < nodes[open[smallest]].score {
                smallest = left;
            }
            if right < open.len() && nodes[open[right]].score < nodes[open[smallest]].score {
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
        if current.tile == to {
            path.len = current.distance;
            let mut index = index;
            for step in path.steps[..usize::from(path.len)].iter_mut().rev() {
                *step = nodes[index].tile as u8;
                index = nodes[index].parent;
            }
            return Some(path);
        }
        closed |= 1 << current.tile;
        for tile in BitIndexes(board.neighbors[current.tile] & !(blocked | closed)) {
            let distance = current.distance + 1;
            if open
                .iter()
                .any(|&i| nodes[i].tile == tile && nodes[i].distance < distance)
            {
                continue;
            }
            let score = distance + board.distance[tile][to];
            let mut at = open.len();
            open.push(nodes.len());
            nodes.push(Node {
                tile,
                parent: index,
                distance,
                score,
            });
            while at != 0 {
                let parent = (at - 1) / 2;
                if nodes[open[at]].score >= nodes[open[parent]].score {
                    break;
                }
                open.swap(at, parent);
                at = parent;
            }
        }
    }
    None
}
