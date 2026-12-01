# showdown-bot

A Pokémon Showdown battler for gen9randombattle that plays with known information, Bayesian opponent inference, a learned value model, and auto-updating set data. Four development phases, all included.

## Players (run.py --player)

- **hybrid** (default, strongest): heuristic decision core + Bayesian belief threat model + tera-for-KO + learned value model for switch evaluation
- **llm**: hybrid + Claude consultation on pivotal turns and post-battle coaching (requires ANTHROPIC_API_KEY; degrades gracefully without it)
- **heuristic**: Phase 1 baseline
- **search**: experimental determinized maximin search (see honest notes below)

## Architecture by phase

**Phase 1, playing engine**
- `bot/data_service.py`: current Random Battle sets from data.pkmn.cc/randbats (regenerated hourly against live Showdown code), GitHub mirror fallback, disk cache. Zero hand-maintained data.
- `bot/knowledge.py`: eliminates candidate roles as moves/items/abilities reveal.
- `bot/damage.py`: Gen 9 damage estimation with Random Battle stat conventions, STAB/tera-STAB, boosts, burn, weather, screens, accuracy, multi-hit.
- `bot/heuristic_player.py`: expected-damage scoring, KO/priority bonuses, recovery/hazard/setup/status logic, threat-aware switching with hysteresis (a voluntary switch must beat staying in by a margin, raised for 2 turns after switching, to stop ping-ponging).

**Phase 2, inference and search**
- `bot/belief.py`: exact Bayesian posterior over opponent roles using randbats frequency stats (role weights, per-move/item/ability/tera frequencies); samples concrete sets; computes per-move probabilities.
- `bot/sim.py`: one-turn simulator with priority/speed ordering, setup boosts, recovery, hazards, status effects, and item/ability damage modifiers (Choice items, Life Orb, Huge Power, Adaptability, Technician, Assault Vest, Ice Scales, Multiscale).
- `bot/search_player.py`: determinized search, averaging a softened maximin over sampled opponent sets, with tera actions.

**Phase 3, machine learning**
- `bot/features.py`: 12-dimensional state features computed identically at train and inference time.
- `eval/train_value_model.py`: bot-vs-baseline data generation and logistic value-model training, with standardized features, battle-grouped CV (states from one battle never split across folds), and turn-discounted sample weights (early states carry little outcome signal).
- The shipped `models/value_model.joblib` predates those fixes: 2,396 states, ungrouped 5-fold CV ROC-AUC 0.822, and two of its twelve coefficients are exactly zero because the boost features were structurally dead. Regenerate and retrain for a number worth quoting.
- The hybrid player blends the model's win probability into switch selection.

**Phase 4, LLM layer and standard formats**
- `bot/llm_strategist.py`: Claude API integration for pivotal-turn decisions (endgame or KO-range states) and post-battle mistake analysis, with strict JSON contracts and silent fallback.
- `bot/ou_stats.py`: daily-refresh usage statistics service (data.pkmn.cc/stats primary, Smogon monthly chaos files fallback) providing move/item/ability priors for gen9ou set inference. Data layer for future OU support.

## Benchmarks (local server, gen9randombattle, this sandbox)

| Player | vs Random | vs MaxBasePower | vs SimpleHeuristics |
|---|---|---|---|
| heuristic (Phase 1) | 10/10 | 20/20 | 35/60 (58%) |
| search (Phase 2, experimental) | - | - | 33/74 (45%) |
| hybrid (no value model) | - | - | 26/45 (58%) |
| **hybrid (full)** | - | - | **155/300 (51.7%), 95% CI [46.0, 57.3]** |

## Honest engineering notes

- The experimental search player underperforms the heuristic. One-ply maximin over an approximate simulator assumes a best-response opponent and pays for every simulator inaccuracy; this mirrors why Foul Play invested in a full-fidelity Rust engine (poke-engine). The intended upgrade path is replacing `bot/sim.py` with poke-engine MCTS (needs a Rust toolchain; no prebuilt wheels).
- The value model is trained on ~2.4k states from ~110 battles. On real hardware, generate 10-50x more data (`python eval/train_value_model.py generate 200`) and retrain; expect meaningful gains. A small MLP over the same features is the next step after logistic regression.
- The earlier 18/30 (60%) headline was noise. At n=300 the hybrid player scores 51.7%, 95% Wilson CI [46.0%, 57.3%] — a binomial test against 50% gives p=0.60, so there is **no measurable edge** over SimpleHeuristics. The two results are statistically compatible (Fisher exact p=0.45); the 30-battle sample simply landed high. Every other row in the table above is small-n and should be read the same way.
- Power, for planning runs: detecting a true 60% rate needs ~194 battles, 55% needs ~783, and 51.7% needs ~6,800. Improving the bot is a better use of compute than measuring the current one more precisely.
- `--no-value-model` runs the ablation arm. Whether the learned value model helps at all is still unmeasured; the two README rows that bracket it (58% and 60%) are far too small to separate.
- Belief inference is exact for Random Battles because the set space is enumerable. OU requires open-set inference from usage priors; the data layer ships, the player does not yet.

## Setup and usage

```bash
pip install -r requirements.txt
git clone https://github.com/smogon/pokemon-showdown.git
cd pokemon-showdown && npm install && cp config/config-example.js config/config.js
node pokemon-showdown start --no-security
```

```bash
python run.py --username MyBot --local --player hybrid            # local, accept challenges at localhost:8000
python run.py --username MyBot --password x --mode ladder --n-battles 10   # official ladder
python run.py --username MyName --password x --mode advise        # advisor: watch my own battles, print advice
ANTHROPIC_API_KEY=sk-... python run.py --username MyBot --local --player llm
python eval/train_value_model.py all 30                           # regenerate data and retrain
python eval/benchmark.py --n-battles 30 --concurrency 4           # hybrid vs SimpleHeuristics, resumable
python eval/benchmark.py --mode cross --n-battles 20              # round-robin vs baselines
```

## Advisor mode (play yourself, get bot advice live)

`--mode advise` logs into Showdown with the **same account you play on in your browser**. Showdown mirrors every battle message — including the private `|request|` describing your team and options — to all connections of an account, so the advisor sees the battle state directly from the server (no screen capture). Each time you must choose, it prints the recommended action plus ranked move/switch scores to the console. It never submits moves; you stay in control in the browser.

1. `python run.py --username YourShowdownName --password YourPassword --mode advise`
2. Play a `gen9randombattle` on [play.pokemonshowdown.com](https://play.pokemonshowdown.com) logged in as that same account.
3. Read the advice in the console each turn.

Notes: the account must be registered (needs a password) on the official server; use `--format` if you play a different format (the engine is tuned for random battles); joining mid-battle also works — the advisor auto-joins ongoing games at login. Consulting bots during rated ladder games is against Showdown's spirit of fair play, so keep it to unrated/friendly battles or use it for post-hoc study.

If laddering on the official server, register the account, pick a clearly bot-named username, and keep concurrency at 1.

## License

MIT. See [LICENSE](LICENSE).
