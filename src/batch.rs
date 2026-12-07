use crate::{ArenaUpgrade, Environment, LegalActions, Observation, Step, StepError};
use rayon::prelude::*;

pub struct Batch {
    envs: Vec<Environment>,
    pool: Option<rayon::ThreadPool>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct LengthError {
    pub expected: usize,
    pub received: usize,
}

impl std::fmt::Display for LengthError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "expected {} entries, got {}",
            self.expected, self.received
        )
    }
}

impl std::error::Error for LengthError {}

#[derive(Debug)]
pub enum SquireBatchError {
    Length(LengthError),
    Map { slot: usize, index: usize },
    Workers(rayon::ThreadPoolBuildError),
}

impl std::fmt::Display for SquireBatchError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Length(err) => std::fmt::Display::fmt(err, f),
            Self::Map { slot, index } => {
                write!(f, "unknown Squire Ruins map {index} in slot {slot}")
            }
            Self::Workers(err) => std::fmt::Display::fmt(err, f),
        }
    }
}

impl std::error::Error for SquireBatchError {}

impl Batch {
    pub fn new(seeds: &[u64], workers: usize) -> Result<Self, rayon::ThreadPoolBuildError> {
        Self::from_factory(seeds, workers, Environment::new)
    }

    pub fn fire_waves(seeds: &[u64], workers: usize) -> Result<Self, rayon::ThreadPoolBuildError> {
        Self::from_factory(seeds, workers, Environment::fire_waves)
    }

    /// Maps are zero-based indexes into `squire_maps()` and stay fixed on reset.
    pub fn squire_ruins(
        seeds: &[u64],
        maps: &[usize],
        workers: usize,
    ) -> Result<Self, SquireBatchError> {
        if seeds.len() != maps.len() {
            return Err(SquireBatchError::Length(LengthError {
                expected: seeds.len(),
                received: maps.len(),
            }));
        }
        let envs = seeds
            .iter()
            .zip(maps)
            .enumerate()
            .map(|(slot, (&seed, &index))| {
                Environment::squire_ruins(seed, index, ArenaUpgrade::None)
                    .ok_or(SquireBatchError::Map { slot, index })
            })
            .collect::<Result<Vec<_>, _>>()?;
        Self::from_envs(envs, workers).map_err(SquireBatchError::Workers)
    }

    fn from_factory(
        seeds: &[u64],
        workers: usize,
        factory: fn(u64) -> Environment,
    ) -> Result<Self, rayon::ThreadPoolBuildError> {
        Self::from_envs(seeds.iter().copied().map(factory).collect(), workers)
    }

    fn from_envs(
        envs: Vec<Environment>,
        workers: usize,
    ) -> Result<Self, rayon::ThreadPoolBuildError> {
        let pool = if workers > 1 && envs.len() > 1 {
            Some(
                rayon::ThreadPoolBuilder::new()
                    .num_threads(workers.min(envs.len()))
                    .build()?,
            )
        } else {
            None
        };
        Ok(Self { envs, pool })
    }

    pub fn envs(&self) -> &[Environment] {
        &self.envs
    }

    pub fn workers(&self) -> usize {
        self.pool
            .as_ref()
            .map_or(1, rayon::ThreadPool::current_num_threads)
    }

    /// A `None` seed leaves that slot unchanged, including its terminal state.
    pub fn reset(&mut self, seeds: &[Option<u64>]) -> Result<(), LengthError> {
        self.check_len(seeds.len())?;
        for (env, seed) in self.envs.iter_mut().zip(seeds) {
            if let Some(seed) = seed {
                env.reset(*seed);
            }
        }
        Ok(())
    }

    pub fn observe(&self) -> impl ExactSizeIterator<Item = (Observation, LegalActions)> + '_ {
        self.envs
            .iter()
            .map(|e| (e.observation(), e.legal_actions()))
    }

    /// A `None` action skips that slot; invalid actions return an error without mutating that slot.
    /// All results retain input slot order. Length errors do not mutate any slot.
    pub fn step_into(
        &mut self,
        actions: &[Option<u16>],
        out: &mut [Option<Result<Step, StepError>>],
    ) -> Result<(), LengthError> {
        self.check_len(actions.len())?;
        self.check_len(out.len())?;
        let step_chunk = |envs: &mut [Environment],
                          input: &[Option<u16>],
                          output: &mut [Option<Result<Step, StepError>>]| {
            for ((env, action), result) in envs.iter_mut().zip(input).zip(output) {
                *result = action.map(|a| env.step(a));
            }
        };
        if let Some(pool) = &self.pool {
            let chunk = self.envs.len().div_ceil(self.workers()).max(16);
            pool.install(|| {
                self.envs
                    .par_chunks_mut(chunk)
                    .zip(actions.par_chunks(chunk))
                    .zip(out.par_chunks_mut(chunk))
                    .for_each(|((envs, input), output)| step_chunk(envs, input, output));
            });
        } else {
            step_chunk(&mut self.envs, actions, out);
        }
        Ok(())
    }

    /// One work item per slot. Use for local policies and rollout blocks that do not need a
    /// learner or a synchronization barrier every action. `f` must not couple simulations.
    pub fn map_environments<T: Send>(
        &mut self,
        f: impl Fn(usize, &mut Environment) -> T + Send + Sync,
    ) -> Vec<T> {
        if let Some(pool) = &self.pool {
            pool.install(|| {
                self.envs
                    .par_iter_mut()
                    .enumerate()
                    .map(|(i, env)| f(i, env))
                    .collect()
            })
        } else {
            self.envs
                .iter_mut()
                .enumerate()
                .map(|(i, env)| f(i, env))
                .collect()
        }
    }

    fn check_len(&self, received: usize) -> Result<(), LengthError> {
        let expected = self.envs.len();
        if received == expected {
            Ok(())
        } else {
            Err(LengthError { expected, received })
        }
    }
}
