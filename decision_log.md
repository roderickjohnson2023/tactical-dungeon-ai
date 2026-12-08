# Partner B · Decision log entries

| Decision | Reason | Evidence or trade-off |
|---|---|---|
| Use binary resource and threat buckets, including mana | Keep planning within the 150-state limit while reflecting mana spending in later decisions | 128 decision states plus 2 terminals. Bucket cutoffs will need to match the grid simulation. |
| Use independently implemented value and policy iteration | Cross-check every state and establish an optimal baseline for Q-learning | Both selected the same action in 128/128 states. The default start value was 12.317 at a 0.94 discount. |
| Compare two exploration strategies over the same five seeds | Measure consequences of exploratory actions versus initial Q-values | Mean agreement was 75.3% with epsilon decay and 54.8% with optimistic initialization. Training starts were sampled across abstract states for coverage. |
| Price a one-use perfect scan at 0.75 reward units and consume mana | Represent both immediate and future costs, then test whether the local decision rule helps over a full run | Scanning was worthwhile locally for 2/8 start clue patterns. In the episode study, adding scans to evidence-only choices reduced mean return at all three tested settings. |
