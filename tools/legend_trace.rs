//! Print one campaign's teacher decisions for debugging stalemates.

use astrals_sim::legend::{
    BattleTeacher, LegendCampaign, LegendPhase, SEARCH_SEED_SALT, SearchConfig, TEAM_SEED_SALT,
    legend_teacher_decision, mix_seed, play_campaign,
};

fn main() {
    let args = std::env::args().skip(1).collect::<Vec<_>>();
    let seed: u64 = args
        .first()
        .map_or(4_398_046_511_114, |v| v.parse().unwrap());
    let config =
        SearchConfig::named(args.get(1).map_or("standard", String::as_str)).expect("config");
    let (summary_campaign, stats) = play_campaign(seed, BattleTeacher::Deep(config), 4096, None);
    println!(
        "summary cleared={} victory={} truncated={} decisions={} expansions={}",
        stats.cleared, stats.victory, stats.truncated, stats.decisions, stats.search_expansions
    );
    let party = summary_campaign.party().unwrap();
    println!("roster={:?} leader={}", party.jobs(), party.leader());

    let team_seed = mix_seed(seed, TEAM_SEED_SALT);
    let search_seed = mix_seed(seed, SEARCH_SEED_SALT);
    let mut campaign = LegendCampaign::full_unlock_random_roster(seed, team_seed);
    let mut battle_actions = 0usize;
    let mut last_phase = campaign.phase();
    for decision_index in 0..4096 {
        if campaign.phase() != last_phase {
            last_phase = campaign.phase();
            if last_phase == LegendPhase::Battle {
                battle_actions = 0;
            }
        }
        if last_phase == LegendPhase::Battle {
            battle_actions += 1;
        }
        let Some(decision) = legend_teacher_decision(
            &campaign,
            BattleTeacher::Deep(config),
            search_seed,
            decision_index,
        ) else {
            break;
        };
        {
            let (r, e) = campaign.location();
            let legal = campaign.legal_actions().count();
            let search = decision.search.as_ref().map(|search| {
                (
                    search.expansions,
                    search.depth,
                    search.candidates.first().map(|candidate| candidate.score),
                )
            });
            if campaign.phase() == LegendPhase::Battle {
                let battle = campaign.battle();
                let heroes = battle
                    .units()
                    .iter()
                    .take(3)
                    .map(|unit| unit.health())
                    .collect::<Vec<_>>();
                let enemies = battle
                    .units()
                    .iter()
                    .skip(3)
                    .filter(|unit| unit.health() != 0)
                    .map(|unit| (unit.tile(), unit.health()))
                    .collect::<Vec<_>>();
                println!(
                    "{decision_index:4} phase={:?} r{r}e{e} action={:3} turn={:2} legal={legal} hp={heroes:?} enemies={enemies:?} search={search:?}",
                    campaign.phase(),
                    decision.action,
                    battle.turn(),
                );
            } else if let Some(party) = campaign.party() {
                println!(
                    "{decision_index:4} phase={:?} r{r}e{e} action={:3} legal={legal} scrolls={:?} upgrades={} search={search:?}",
                    campaign.phase(),
                    decision.action,
                    party.scrolls(),
                    party.equipped().len(),
                );
            } else {
                println!(
                    "{decision_index:4} phase={:?} r{r}e{e} action={:3} legal={legal} roster={:?}",
                    campaign.phase(),
                    decision.action,
                    campaign.drafted_roster(),
                );
            }
        }
        if battle_actions > 300 {
            println!("battle action cap reached in trace");
            break;
        }
        campaign.step(decision.action).unwrap();
        if matches!(campaign.phase(), LegendPhase::Victory | LegendPhase::Defeat) {
            println!("final {:?}", campaign.phase());
            break;
        }
    }
}
