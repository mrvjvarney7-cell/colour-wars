# 1,200-ply experiment boundary

Adopted 2026-09-09 as `trustworthy-boundary-cap1200-v2`.

- Previous safety cap: 300 total plies.
- New official self-play and evaluation safety cap: 1,200 total plies.
- Termination semantics: `hard-ply-safety-cap-v2`.
- Evaluation semantics: `paired-2p-hard-cap1200-v2`.
- Statistical gate: unchanged `paired-bootstrap-v1` with a 35% cap-health ceiling.
- No repetition or no-progress rule was introduced.

The pre-registered higher-cap study found that 37 of 39 trajectories unresolved
at 300 terminated naturally by 1,200; 17 remained unresolved at 600, and no
exact or D4-equivalent repetition was observed. The immutable diagnostic result
SHA-256 is `3988d7b6fefa8595fa37211824c211c25741ac324496bc2c812cfa36e069d65b`.

Legacy `iter_52.pt` is the root learner. It was trained under the old cap-300
semantics; importing it does not rewrite that provenance. Legacy `best.pt`
(tensor-equivalent to iteration 36) is the initial evaluation champion and
production model. Production was not redeployed.

The initial promotion-eligible evaluation under the new semantics compared
iteration 52 against iteration 36 over 100 paired openings (200 games). It
scored 87 wins, 20 draws and 93 losses: paired score 0.485, 95% paired-bootstrap
CI `[0.4275, 0.5425]`, cap rate 10%. The healthy gate returned
`do_not_promote`, so iteration 36 remains evaluation champion while iteration 52
remains learner latest. The result artifact SHA-256 is
`0b27f59fe15b5d75cdae30c779daefcf6693800883e34622de8bbc95be5eb0c1`.
