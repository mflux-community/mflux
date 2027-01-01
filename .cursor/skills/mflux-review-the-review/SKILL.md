---
name: mflux-review-the-review
description: Evaluate incoming PR review comments against the actual diff before acting on them. Use when a contributor (or their agent) receives review feedback on an mflux PR and must decide which changes to make. Produces an accept/reject/ask verdict per comment with evidence, so wrong, pedantic, or out-of-scope requests are pushed back on rather than implemented in good faith.
---
# Review the review

## When to Use

- An mflux PR you authored (or are shepherding) gets review comments — from CodeRabbit,
  Greptile, or a human — and you are about to implement the requested changes.
- A change request looks authoritative but you are not sure it is correct or in scope.

## Why

AI-written reviews are often verbose, confident, and sometimes wrong, pedantic, or
off-track. Implementing every request in good faith wastes effort, bloats the diff, and
can introduce regressions. Bot comments are **advisory leads, not orders**. Only a human
approval plus green required CI gates a merge. Treat each comment as a claim to verify.

## Instructions

For each unresolved review comment, decide a verdict against the **current head diff**, not
the reviewer's description of it:

1. **Concrete failure?** Does the comment name a specific input/state that produces a wrong
   result, crash, or security hole? If it is taste-only ("clearer", "more robust", "consider
   maybe") with no failure scenario, it is not a defect — lean reject or ask.
2. **True at head?** Read the cited code at the current head. Reproduce the claim if you can
   (a small probe or test). A claim that is already fixed, or wrong about the code, is rejected
   with the evidence.
3. **In scope?** Is it about this PR's change, or a drive-by preference about untouched code?
   Out-of-scope preferences are rejected or deferred to a follow-up, not folded in.
4. **Conflicts with repo rules?** Check `.cursor/rules/RULE.md`. Examples: the repo avoids
   docstrings (push back on "add a docstring" requests unless there is a strong reason); comments are allowed only for non-obvious logic and stay short;
   the rules prefer shared abstractions and shared plumbing over model-specific one-offs (judge a DRY request against RULE.md; do not reject it by default). A request that
   contradicts a durable rule is rejected with the rule cited.

Output a short table:

| Comment (author, file:line) | Verdict | Reason / evidence |
|---|---|---|
| ... | accept / reject / ask | one line, cite the probe or rule |

Then:
- **accept** → make the change, add/keep a test that fails without it where practical.
- **reject** → reply on the thread with the reason and evidence (the probe output, the rule,
  or why no failure exists). Do not silently ignore; give the reviewer a chance to respond.
- **ask** → reply asking for the concrete failure scenario or scope clarification before acting.

## Rules

- Do not implement a change you cannot justify with a failure scenario or a repo rule.
- Bot severity tags (Major/Minor) are hints, not verdicts. Verify independently.
- A human reviewer who re-raises a rejected comment must engage with your evidence; if they
  escalate with a real failure, re-evaluate. Maintainers adjudicate disputes.
- Keep replies short and technical (see the `asd-ste100` skill). No praise, no padding.
- This skill decides what to change; it does not push, merge, or approve. Those need the
  maintainer's explicit action.