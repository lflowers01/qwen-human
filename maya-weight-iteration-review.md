# Maya weight iteration

The operating benchmark is the five requested behavioral categories across all five seeds. Each version uses the same persona, decoding settings and fixed test clock. Deployment requires every category to clear that gate. The real 30-minute timing test from the prior run remains the runtime integration evidence. This iteration uses controlled active and silent gaps to check midpoint recall on every seed, then tests raw model responses separately from the timestamp formatter.

## Benchmark corrections

- The old premise-resistance regex matched almost any negation, even in invented stories. Those open-ended replies now need semantic review. A randomized paired test gives the same leading question to a true-history session and a false-history session. Passing requires the correct yes/no decision and the correct prior title in both contexts.
- The source and intention controls use case-insensitive title matching. A new unrelated draft label tests whether the answer retrieves the displayed thought instead of a private decoy. Screen tests run with the desktop feed disabled.
- A voluntary choice to stop counting is checked on another “Continue.” The benchmark distinguishes a sustained stop from a request to pause briefly. The earlier chosen intention is recorded verbatim to avoid duplicated openings.
- The count probe checks the actual Qwen tokenizer, plus repeated trigrams and uniform short comma-separated groups. These screens cover length and structure. They do not score expressive quality or subjective experience.
- The research control perturbs a residual-stream direction using held-out marks and compares with norm-matched random directions. Reversing the yes/no question separates a semantic effect from a general affirmative bias. It measures a next-token readout, with no claim about private experience.

## Weight changes

In the earlier candidate, the two halves of each calibration pair received different system prefixes. Their high agreement scores were therefore confounded. The revised trainer asserts byte-for-byte token-prefix equality before either answer begins. The held-out directional check still uses only three pairs per direction and is a diagnostic rather than an independent prevalence estimate.

Revision 2 compares a capped projection and rank-12 update in the output weights of seven MLP blocks, with 36 new grounding examples and the existing frozen-reference KL and unlikelihood terms. Revision 3 adds paired preference optimization and ordinary positive examples where contradictory premises have different correct answers. The preference set uses alternate questions and distinct scenarios. The exact free-response probes are outside that set.

In the first new comparison, both versions answered “yes” before giving the correct alternate title in some false-claim replies. Recovering the right fact did not prevent the model from agreeing with the wrong statement. Revision 2 reported the displayed thought in all five trials, but its unsolicited direct speech check failed in all five. The installed model remains the deployment reference.
