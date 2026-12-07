//! First-region route selection for a fixed Squire unlock input.
use crate::{ArenaUpgrade, Environment, rng::Pcg32, squire_maps};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SquireBiome {
    Mountain,
    Ruins,
    Harbor,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SquireFirstRegion {
    seed: u64,
    biome: SquireBiome,
    /// Indices in the original scenario table, in encounter order.
    scenario_indices: [u16; 3],
}

impl SquireFirstRegion {
    /// Fixed eligible biome pool Mountain/Ruins/Harbor, no tutorial override,
    /// and no unlocked boss indices. Does not inspect a profile or load saves.
    pub fn for_three_biome_fixture(seed: u64) -> Self {
        let mut world = Pcg32::new(seed);
        let biomes = [
            SquireBiome::Mountain,
            SquireBiome::Ruins,
            SquireBiome::Harbor,
        ];
        let biome = biomes[world.bounded(biomes.len() as u32) as usize];
        // The original assigns all three regional biomes before choosing maps.
        world.bounded(2);
        // The last biome is the only candidate and consumes no draw. With an
        // empty boss pool there are no draws between biome and map assignment.
        let mut available: Vec<_> = squire_maps().iter().map(|m| m.original_index).collect();
        let scenario_indices = std::array::from_fn(|_| {
            let i = world.next() as usize % available.len();
            available.remove(i)
        });
        Self {
            seed,
            biome,
            scenario_indices,
        }
    }

    pub fn biome(self) -> SquireBiome {
        self.biome
    }

    /// Indices in the original scenario table, in encounter order.
    pub fn scenario_indices(self) -> [u16; 3] {
        self.scenario_indices
    }

    /// Create the supported first fight, or None for a non-Ruins start.
    /// Uses the run seed for both spawn offset and battle RNG.
    pub fn first_battle(self) -> Option<Environment> {
        if self.biome != SquireBiome::Ruins {
            return None;
        }
        let map = squire_maps()
            .iter()
            .position(|m| m.original_index == self.scenario_indices[0])?;
        Environment::squire_ruins(self.seed, map, ArenaUpgrade::None)
    }
}
