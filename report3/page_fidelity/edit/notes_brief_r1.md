Fact-check and cold-reader notes (cold readers saw one part each, with no context). Keep the length ≤ 350 mainline words.
1. Define three things in a few words in the mainline the first time they appear (cold readers could not follow without them):
   "student/teacher/twin" (a χ-64 student trained on samples from a χ-128 MPS teacher that was itself trained on TinyStories; its twin is
   the TinyStories run from the same init), "the ladder" (simplified versions, one ingredient removed per step), and "4 classes" (the byte
   alphabet coarsened to 4 symbol classes: consonant / vowel / separator / punctuation). "Bottom system" = the last step.
2. The student–twin distance rises with training (0.01 → 0.07 bits) toward, but stays below, the 0.11–0.13 seed-to-seed level through
   400k. Say that honestly ("drifts up but stays below"), not just "stays below".
3. "matching memory length ℓ": seed 1's ℓ grows at about 0.8× its twin's rate; say "closely (seed 1's memory grows ~0.8× as fast)" or
   similar. "Well supported" rests on two seeds; say "two seeds" once.
4. Ladder figure look-for line: the jump at 4 classes is clear in the clock and memory-growth panels; the init-scale panel is near 0
   (ambiguous) at 4 classes and clearly negative (rescale) from window 8 on. Do not say the init signature "flips at 4 classes"; say it
   "flips between 16 classes and window 8". Fix the caption ("flips init scaling") accordingly. The bottom step has one seed rescale, one
   ambiguous.
5. Init-scale figure (in the collapsible): its look-for line is wrong. Bottom seed 0 does not stay near 1.52: its ratio decays from 1.59
   (25k) to 1.37 (100k) and 1.22 (330k); seed 1 to 1.06 (380k). TinyStories drops to ~1.0–1.16 from ~40k. Say "TinyStories drops to ~1
   by ~40–90k while the bottom system is still at 1.3–1.4 at 100k and decays slowly".
6. Space reset: "except on space reset" was opaque: say "the one clear mismatch: reading a space resets the student's memory less
   (0.36 / 0.43 vs 0.59 / 0.61)". Keep the reason as "likely", in the footnote.
7. In the bullets, avoid unexplained shorthand: "flips init-scale ε sensitivity from shift to rescale" → "the init scale goes from only
   delaying late learning to setting its clock"; "lag-6 strength tilt" → "adding a known amount of strength to one dependency six symbols
   back"; "stepping-stone removal" → "removing the intermediate-distance dependencies".
8. The "doubles / triples" numbers: fine, but say "about".
