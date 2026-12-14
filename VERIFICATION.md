# Direct placement setup verification

- Next.js production build and TypeScript passed.
- Six pytest checks passed. They include geometry, both parameter counts, forward shapes, masked loss, radio channels, physics search, blocked positions and the missing-checkpoint response. The test client emitted a dependency deprecation warning.
- A controlled score tensor verified one direct model call, masking and pin selection without physics search. This test does not measure learned performance.
- Headless Chrome verified the disabled AI control, exclusion drawing, physics recommendations, clearing outdated suggestions on a band change and a 390-pixel viewport without horizontal overflow.
- No training, evaluation of learned weights or training dataset generation was performed.
