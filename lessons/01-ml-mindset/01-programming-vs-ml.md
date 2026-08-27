# 1.1 — Programming vs. ML

**One-sentence idea:** normal programming means *you* write the rules; machine learning means the computer *finds* the rules by looking at examples.

**Builds on:** nothing — this is the start.

## The picture

```
NORMAL PROGRAMMING                       MACHINE LEARNING
───────────────────                      ──────────────────

   Rules  ──┐                               Data    ──┐
            ├──▶  Output                                ├──▶  Rules
   Data   ──┘                               Answers  ──┘

   "I already know the                     "I don't know the rule —
    rule. I type it in."                     but I have examples of
                                              right answers. Find the
                                              pattern for me."
```

## The everyday version

Imagine teaching someone to recognize a ripe mango.

- **Normal programming — you supply the rule.** "If it's yellow-orange and slightly soft, it's ripe." They follow that rule exactly. A ripe mango that's still a bit green breaks the rule, and *you* have to notice the failure and go rewrite it yourself.
- **Machine learning — the computer finds the rule.** You hand over 500 mangoes, each already labeled "ripe" or "not ripe." The learner squeezes, smells, and looks — and works out *for itself* what ripe mangoes tend to have in common. Nobody wrote a rule; the pattern was extracted straight from the examples.

That's the entire difference. Nothing more mysterious than that is happening anywhere in this course.

## When each one is the right tool

- **Use normal programming** when the rule is short, exact, and you already know it — "if age ≥ 18, allow purchase." It's simpler, and 100% predictable.
- **Use machine learning** when the rule would be too long to write down, or nobody actually knows it — "is this photo a cat?" has no clean rule; you can't enumerate every cat photo. Show examples instead, and let a model discover the pattern.

## From words to math

Every idea in this course eventually gets a symbol. This first lesson doesn't need one yet — but it's worth naming the shift precisely, because every later lesson is really just filling in the details of the right-hand side:

```
Normal programming:   Output = your_rule(Input)          ← you write your_rule
Machine learning:      Output = f(Input; learned_stuff)   ← the computer finds learned_stuff
```

`f` is fixed in shape (you still choose *what kind* of model to use); `learned_stuff` is what training discovers. The next lesson gives that a proper name.

**Check yourself:** Would you use normal programming or ML for "calculate a 15% tip on a restaurant bill"? What about "tell whether an email is spam"? (The first has an exact rule already; the second doesn't — that's the whole test.)

**Next:** [1.2 — What Is a Model](02-what-is-a-model.md)
