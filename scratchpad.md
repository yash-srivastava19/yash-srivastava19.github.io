---
layout: page
title: Scratchpad
description: "What Yash is working on now, the problems he wants to work on, and ideas he has parked."
---

# Scratchpad

What I'm working on, and why. If you want to work on any of it together, or have ideas worth looking into, [write to me](mailto:ysrivastava82@gmail.com).

## Working on

### Can language models evolve better solutions over generations?
I want to explore whether LLMs can iteratively improve program quality over multiple generations (like AlphaEvolve), particularly in maths, CS and science. Each generation builds on the best-performing programs from the last, measured by a cost function, and I track how the solutions evolve. This became [Cadence](https://github.com/yash-srivastava19/cadence); the latest results are in [The Harness Was the Experiment](/blog/evolving_problems_cadence).

- update: can we do RL + GA/Evolution both? Let us find out.

### LLMs playing games
LLM performance on games = scaffold, not model. Want to test this properly. Don't know what metric captures "actually understanding the game" vs "scaffold doing the work." No answer yet. First pass: [Towards Mastering Scrabble with Search and an Exact Endgame](/blog/scrabble_cadence).

### LSP
I just want to build an LSP and see it in action.

## Problems I want to work on
- scaling laws for RL
- evolving LLMs without RL (working on this)
- verifiable CoT in a DSL
- text diffusion models
- what generalises from o1's test-time compute
- ~~reward hacking~~ ~~scalable oversight~~ ~~weak reasoning model mixtures~~

## Parked

Ideas I've put down for now. If one of them is yours too, take it.

- **SDPA optimisation package**: trading off precision, batch size and KV-cache size to cut the memory of attention. The worklog is [here](/blog/sdpa_optim).
- **GNU Make, with batteries included**: a data-centric workflow tool, probably built on Luigi.
- **Handshake, but open source**: a careers portal for students and employers, with alumni connect, a calendar and resume scoring.
- **A monthly infinite canvas**: one shared canvas a month for a group of friends, to catch up without another social network.
