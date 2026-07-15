# autoresearch

<video src="docs/sciforge_auto.webm" controls muted loop playsinline width="100%">
  Your browser does not support the video tag.
</video>

![Autoresearch progress](docs/progress.png)

![Contact map timeline](docs/contact_maps_timeline.gif)


*Frontier science used to be done by researchers moving between notebooks, terminals, dashboards, half-finished plots, and the occasional ritual of "group meeting". That era is beginning to fade. Research is becoming a living interface: autonomous agents propose hypotheses, launch experiments, inspect results, and organize evidence inside shared compute workspaces, while humans steer the system through a GUI built for scientific judgment. The agents claim that SciForge is already on the 10,205th generation of its research programs; no one can quite tell, because the workflows now rewrite themselves faster than any lab notebook can keep up. This repo is the story of how SciForge began. -@BruthYu, July 2026*.

The idea: give an AI agent a small but real AI4AI protein contact probe setup and let it experiment autonomously overnight. The task is to train a few-shot Contact Prediction Head on top of the ESMC-6B model. The environment provided to the agent in this project includes the ESMC-6B model and 20 protein samples used for training. It modifies the code, trains for about 7 minutes, checks if the result improved, keeps or discards, and repeats. You wake up in the morning to a log of experiments and (hopefully) a better model. The training code here is a simplified single-GPU implementation. The core idea is that you're not touching any of the Python files like you normally would as a researcher. Instead, you are programming the `program.md` Markdown files that provide context to the AI agents and set up your autonomous research org. The default `program.md` in this repo is intentionally kept as a bare bones baseline, though it's obvious how one would iterate on it over time to find the "research org code" that achieves the fastest research progress, how you'd add more agents to the mix, etc.

## How it works

The repo is deliberately kept small and only really has three files that matter:

- **`prepare.py`** — fixed constants, one-time data prep (providing optional training data), and runtime utilities (dataloader, evaluation). Not modified.
- **`train.py`** — the single file the agent edits. Contains the full fixed esmc model, optimizer, and training loop. Everything is fair game: architecture, hyperparameters, optimizer, batch size, etc. **This file is edited and iterated on by the agent**.
- **`program.md`** — baseline instructions for one agent. Point your agent here and let it go. **This file is edited and iterated on by the human**.

By design, training runs for a **fixed 7-minute time budget** (wall clock, excluding startup/compilation), regardless of the details of your compute. The metric is **P@L** (on three monomer) — higher is better, and contact maps are generated for visualization.




## Running the agent

Simply spin up your Claude/Codex or whatever you want in this repo (and disable all permissions), then you can prompt something like:

```
Hi have a look at program.md and let's kick off a new experiment! let's do the setup first.
```

The `program.md` file is essentially a super lightweight "skill".

## Project structure

```
prepare.py      — constants, data prep + runtime utilities (do not modify)
train.py        — model, optimizer, training loop (agent modifies this)
program.md      — agent instructions
pyproject.toml  — dependencies
```

## Design choices

- **Single file to modify.** The agent only touches `train.py`. This keeps the scope manageable and diffs reviewable.
- **Fixed time budget.** Training always runs for exactly 7 minutes, regardless of your specific platform. This means you can expect approx 12 experiments/hour and approx 100 experiments while you sleep. There are two upsides of this design decision. First, this makes experiments directly comparable regardless of what the agent changes (model size, batch size, architecture, etc). Second, this means that autoresearch will find the most optimal model for your platform in that time budget. The downside is that your runs (and results) become not comparable to other people running on other compute platforms.
- **Self-contained.** No external dependencies beyond PyTorch and a few small packages. No distributed training, no complex configs. One GPU, one file, one metric.



## Notable forks

- [miolini/autoresearch-macos](https://github.com/miolini/autoresearch-macos) (MacOS)
- [trevin-creator/autoresearch-mlx](https://github.com/trevin-creator/autoresearch-mlx) (MacOS)
- [jsegov/autoresearch-win-rtx](https://github.com/jsegov/autoresearch-win-rtx) (Windows)
- [andyluo7/autoresearch](https://github.com/andyluo7/autoresearch) (AMD)

## License

MIT
