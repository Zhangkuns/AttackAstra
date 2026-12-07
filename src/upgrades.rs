//! Upgrade decisions for the fixed three-champion roster and a blank, non-tutorial profile.
use crate::{JOBS, rng::Pcg32};
use serde::Deserialize;
use std::{collections::VecDeque, sync::OnceLock};

#[derive(Deserialize)]
struct Champion {
    job: String,
    entries: Vec<Upgrade>,
}

#[derive(Deserialize)]
struct Upgrade {
    id: String,
    open: bool,
    min: u8,
    max: u8,
    pair: Option<String>,
    requires: Vec<String>,
    removed_spells: Vec<String>,
    replace: Option<String>,
    replacement: Option<String>,
}

fn catalog() -> &'static [Champion; 3] {
    static CATALOG: OnceLock<[Champion; 3]> = OnceLock::new();
    CATALOG.get_or_init(|| {
        let roster: [Champion; 3] =
            serde_json::from_str(include_str!("../data/upgrade-catalog.json")).unwrap();
        for (i, c) in roster.iter().enumerate() {
            assert_eq!(c.job, JOBS[i]);
        }
        roster
    })
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Offer {
    pub owner: &'static str,
    pub id: &'static str,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum UpgradeError {
    InvalidLevel,
    NoOffer,
    NotOffered,
}

pub struct UpgradeDraft {
    rng: Pcg32,
    level: u8,
    rotated: VecDeque<&'static str>,
    equipped: Vec<Offer>,
    pending: Vec<Offer>,
}

impl UpgradeDraft {
    pub fn new(reward_seed: u64) -> Self {
        Self {
            rng: Pcg32::new(reward_seed),
            level: 1,
            rotated: VecDeque::with_capacity(9),
            equipped: Vec::with_capacity(6),
            pending: Vec::with_capacity(3),
        }
    }

    pub fn equipped(&self) -> &[Offer] {
        &self.equipped
    }

    pub fn pending(&self) -> &[Offer] {
        &self.pending
    }

    /// Re-reading the pending offer does not advance RNG or rotation.
    pub fn offer(&mut self, level: u8) -> Result<&[Offer], UpgradeError> {
        if !self.pending.is_empty() && level == self.level {
            return Ok(&self.pending);
        }
        if level != self.level + 1 || level > 7 || !self.pending.is_empty() {
            return Err(UpgradeError::InvalidLevel);
        }
        let catalog = catalog();
        let mut pools = catalog.each_ref().map(|c| {
            c.entries
                .iter()
                .filter(|u| self.eligible(c, u))
                .collect::<Vec<_>>()
        });
        let mut selected_owners = [false; 3];
        let high_quota = match level {
            5 => 1,
            6 | 7 => 2,
            _ => 0,
        };
        let mut high_count = 0;
        for _ in 0..3 {
            let mut owners: Vec<_> = (0..3).filter(|&i| !pools[i].is_empty()).collect();
            if owners.iter().any(|&i| !selected_owners[i]) {
                owners.retain(|&i| !selected_owners[i]);
            }
            if owners.is_empty() {
                break;
            }
            let owner = owners[pick(&mut self.rng, owners.len())];
            let mut choices = pools[owner].clone();
            prefer(&mut choices, |u| {
                (u.min == 0 || level >= u.min) && (u.max == 0 || level <= u.max)
            });
            prefer(&mut choices, |u| !self.rotated.contains(&u.id.as_str()));
            if level >= 5 {
                prefer(&mut choices, |u| (u.min >= 5) == (high_count < high_quota));
            }
            let u = choices[pick(&mut self.rng, choices.len())];
            let id = u.id.as_str();
            pools[owner].retain(|other| other.id != id);
            selected_owners[owner] = true;
            high_count += usize::from(u.min >= 5);
            self.pending.push(Offer {
                owner: &catalog[owner].job,
                id,
            });
        }
        if self.pending.is_empty() {
            return Err(UpgradeError::NoOffer);
        }
        self.level = level;
        self.pending.sort_unstable_by_key(|offer| offer.id);
        // The original shuffles presentation with a separate global RNG. Rotation checks
        // membership; for this fixture each offer has three entries and memory is nine.
        for offer in &self.pending {
            if self.rotated.len() == 9 {
                self.rotated.pop_front();
            }
            self.rotated.push_back(offer.id);
        }
        Ok(&self.pending)
    }

    pub fn choose(&mut self, id: &str) -> Result<Offer, UpgradeError> {
        if self.pending.is_empty() {
            return Err(UpgradeError::NoOffer);
        }
        let picked = self
            .pending
            .iter()
            .find(|o| o.id == id)
            .copied()
            .ok_or(UpgradeError::NotOffered)?;
        self.equipped.push(picked);
        let data = lookup(picked).unwrap();
        if let (Some(old), Some(new)) = (&data.replace, &data.replacement) {
            for u in &mut self.equipped {
                if u.id == old {
                    u.id = new;
                }
            }
        }
        self.pending.clear();
        Ok(picked)
    }

    fn eligible(&self, owner: &Champion, u: &Upgrade) -> bool {
        let has = |id: &str| self.equipped.iter().any(|e| e.id == id);
        u.open
            && !has(&u.id)
            && u.requires.iter().all(|id| has(id))
            && u.pair
                .as_ref()
                .is_none_or(|job| job != &owner.job && JOBS[..3].contains(&job.as_str()))
            && !self
                .equipped
                .iter()
                .filter_map(|&e| lookup(e))
                .any(|other| {
                    other
                        .removed_spells
                        .iter()
                        .any(|s| u.removed_spells.contains(s))
                })
    }
}

fn lookup(offer: Offer) -> Option<&'static Upgrade> {
    catalog()
        .iter()
        .find(|c| c.job == offer.owner)?
        .entries
        .iter()
        .find(|u| u.id == offer.id)
}

fn prefer<'a>(items: &mut Vec<&'a Upgrade>, keep: impl Fn(&'a Upgrade) -> bool) {
    if items.iter().any(|u| keep(u)) {
        items.retain(|u| keep(u));
    }
}

fn pick(rng: &mut Pcg32, size: usize) -> usize {
    if size == 1 {
        0
    } else {
        rng.bounded(size as u32) as usize
    }
}
