# Recording the PRISM demo video

**Plan:** a 5–6 minute video in five parts:
1. The problem.
2. How PRISM is built.
3. A live demo in the terminal.
4. The benchmark results.
5. What we found.

The live part can be recorded in either of two ways:
- **Web UI (recommended):** [`examples/app.py`](../examples/app.py) opens in the browser. Each demo question is a button in the sidebar, and each answer is tagged with the component that produced it. The **Results** view shows the figures for Part 4, so no image viewer is needed.
- **Terminal:** [`examples/demo.py`](../examples/demo.py) types each question on screen, sends it through the orchestrator, and waits for you to press Enter before the next one.

---

## 1. Before recording (about 10 minutes, once)

Run these from the repository folder in PowerShell.

1. **Make sure Ollama is running.** Start the Ollama app, or check it with:
   ```powershell
   ollama list
   ```
   `qwen3:14b` must be listed. If it isn't, run `ollama pull qwen3:14b`; it's a 9 GB download.

2. **Load the real Wulver runs into the simulation database.** Skip this if `PRISM_MACE_CP2K_DQN\PRISM\outputs\simulations.sqlite` already exists.
   ```powershell
   .venv\Scripts\python scripts\make_demo_db.py wulver_results\spice --cases wulver_results\figures\molecule_cases.csv
   ```
   It should print `Wrote 209 runs ... 19 molecules`.

3. **Warm up.** This loads the model onto the GPU and fills the caches, so the recorded answers come quickly:
   ```powershell
   .venv\Scripts\python examples\demo.py --warm
   ```
   All 7 questions should finish. The paper search takes about 50 s; everything else takes 2–15 s.

4. **Set up the screen:**
   - Use Windows Terminal, maximised, with the font at 16–18 pt so the text is readable in the video.
   - Turn on Do Not Disturb so notifications don't appear.
   - Close other windows.

5. **If you're recording the web UI:** start it, and keep the terminal running in the background:
   ```powershell
   .venv\Scripts\streamlit run examples\app.py
   ```
   - The browser opens at http://localhost:8501. If the terminal asks for an email address, press Enter.
   - Zoom the browser to 125% (Ctrl + =) so the text is readable in the video.
   - Press F11 for full screen.
   - Open **System status** in the sidebar: everything except "New simulations" should be green.
   - Click **Clear conversation** before you start recording.

6. **If you're recording the terminal, have these files open in an image viewer, ready to show:**
   - `docs\demo_architecture.png`
   - `wulver_results\figures\pareto_force_error.png`
   - `wulver_results\figures\closed_loop_force.png`
   - `wulver_results\figures\molecule_allocation.png`

**Recording tools:**
- **Windows 11's built-in recorder:** press **Win + Alt + R** to start and stop recording the active window (Xbox Game Bar). Videos are saved to `Videos\Captures`.
- **For switching between the terminal and the images:** use **OBS Studio** (free) with a "Display capture" source.
- **Editing:** the built-in **Clipchamp** app can trim pauses and cut the wait during the paper search.

---

## 2. Shot list and narration

The narration text is a suggestion. Say it in your own words.

### Part 1: The problem (≈40 s). On screen: title slide or the paper's first page

> Molecular dynamics needs the forces on every atom at every time step. Quantum-mechanical DFT gives accurate forces but is slow. Machine-learned force fields like MACE are much faster (13 to 16 times per step in our setup) but sometimes wrong. On-the-fly methods such as FLARE call DFT only when an ensemble of models disagrees. Our question: can a reinforcement-learning agent learn *when* to pay for DFT better than that uncertainty rule?

### Part 2: How PRISM is built (≈40 s). On screen: `docs/demo_architecture.png`

> PRISM has one entry point, the orchestrator: a local language model that reads a question and sends it to one component. The LLM front end answers from two databases: molecule properties and simulation runs. The Literature Review Agent searches PubChem and the research literature and grades paper quality. The RL simulation agent runs MACE and CP2K DFT on the Wulver cluster, choosing at every step which one to use. Everything runs locally; no paid API is needed.

### Part 3: Live demo (≈3 min). On screen: the web UI or the terminal

- **Web UI:** click the sidebar buttons 1–7 in order.
  - While an answer is being worked on, the status line shows which component was picked ("→ Literature Review Agent: working..."). Point this out once.
  - You can also type your own question in the box at the bottom.
- **Terminal:** run the demo, then press Enter for each question:
  ```powershell
  .venv\Scripts\python examples\demo.py
  ```

For both methods, each entry below gives what to say, then what the answer should show; if it shows something else, re-record that question.

1. **"What are the boiling point and density of ethanol?"** (about 3 s)
   - Say: *"First, a simple question. The orchestrator sends it to the front end, which reads the molecule database the literature agent filled."*
   - Expect: **78.24 °C** and **0.7893 g/cm³**.

2. **"What simulation runs do you have?"** (about 4 s)
   - Say: *"These are real closed-loop runs from Wulver: 19 held-out molecules, each simulated under 11 different decision rules, with every step checked against CP2K."*
   - Expect: **209 runs**, molecules **M1–M19**, and a suggestion to filter by molecule or rule.

3. **"Compare how the RL agent, the uncertainty threshold and the supervised predictor did on molecule M2."** (about 13 s)
   - Say: *"M2 is the case from our paper where the uncertainty rule failed. The three MACE models agreed with each other, so the rule trusted them, but they were wrong."*
   - Expect at about 26% DFT: the **RL agent and the supervised predictor** used DFT on 100% of M2's steps, with error 0. The **uncertainty threshold** used 0% DFT, with error **0.588 eV/Å**.
   - Point out: the "most accurate" verdicts are computed in code, not guessed by the language model.

4. **"Why might the uncertainty threshold have missed it?"** (about 3 s)
   - Say: *"Follow-up questions keep the context."*
   - Expect: an explanation that ensemble disagreement can be low even when all the models share the same error.

5. **"Did the uncertainty rule or the RL agent do better on M7?"** (about 10 s)
   - Say: *"To be fair, here's the opposite case. On M7 the uncertainty rule wins, so the learned rules fail on different molecules than the uncertainty rule does."*
   - Expect: the **uncertainty threshold most accurate at all 3 operating points**. At the lowest budget, uncertainty is 0.319 eV/Å vs 0.463 for RL.

6. **"Find research papers about caffeine."** (about 50 s; cut the wait in editing)
   - Say: *"The Literature Review Agent searches several databases and grades each paper: recommended, use with caution, or not recommended. Preprints and unestablished venues are flagged."*
   - Expect: papers sorted into those three groups, with titles, venues and citation counts.

7. **"Run a new simulation of the spice molecule spice-024b61c4fb82 for 50 steps."** (about 2 s)
   - Say: *"New simulations need the MACE and CP2K stack and the trained models, which live on the Wulver cluster. On a laptop, PRISM says so instead of failing."*
   - Expect: a clear message that simulations run on Wulver, and that existing runs can still be explored.

[Optional] Add `--then-chat` to the demo command to take one or two live questions at the end.

### Part 4: Results (≈60 s). On screen: the figures

In the web UI, switch to **Results**: the table and the two closed-loop figures are on one page. Under **Molecule explorer**, pick M2 to show the table behind question 3. The replay figure, `pareto_force_error.png`, is under "Replay results" at the bottom.

- **`pareto_force_error.png`**
  > Each point is a decision rule at a different DFT budget. Lower is better. The RL agents, in blue, beat the uncertainty threshold, in orange, at every budget in replay on 71 molecules. They track a supervised error predictor, in green, almost exactly.

- **`closed_loop_force.png`**
  > In closed loop, where each rule drives its own simulation, the same pattern holds: RL beats the uncertainty rule by about 0.012 eV/Å on average, with p = 0.056. It ties the supervised predictor.

- **`molecule_allocation.png`**
  > The learned rules send DFT to the molecules where MACE is actually wrong more reliably than the uncertainty rule does. You can see the M2 and M7 cases from the demo here.

### Part 5: What we found (≈30 s). On screen: back to the architecture or a summary slide

> A learned decision rule uses the DFT budget better than the uncertainty threshold used by on-the-fly methods. This is a consistent trend, though not significant at 95%. The gain comes from learning to predict MACE's error, not from reinforcement learning's planning ahead: a supervised predictor matches it. Next steps are retraining the force field on the fly, as FLARE does, longer simulations, and proteins.

---

## 3. If something goes wrong

| Problem | Fix |
|---|---|
| `Connection refused` / nothing happens | Ollama isn't running: start the Ollama app, or run `ollama serve` in another terminal |
| The first answer takes 30–60 s | The model is loading onto the GPU; run `--warm` again just before recording |
| "No simulation runs" | Run step 2 above (`make_demo_db.py`) |
| The paper search fails or is very slow | It needs internet. Google Scholar sometimes blocks automated search, but the other sources still work. Re-run, or skip question 6 with `--only 1 2 3 4 5 7` |
| An answer has a wrong number | Re-record that question; answers are checked against the data, but the local model can still phrase things badly. Questions 3 and 5 report verdicts computed in code |
| Web UI shows "Something went wrong" | Usually Ollama isn't running: start it, then ask again |
| Web UI's Results view says "No results folder" | Unzip the results so that `wulver_results\figures` exists in the repository folder |
| Text too small in the video | Increase the terminal font (Ctrl + = in Windows Terminal) |

Other useful options:
- `--list` shows the questions.
- `--only 3 5` asks just those questions.
- `--typing 0` turns off the typing effect.
- `--auto` runs without pauses, for rehearsal.

## 4. On another computer (laptop)

```powershell
git fetch
git checkout connected
py -3 -m venv .venv          # this PC uses Python 3.14
.venv\Scripts\pip install -r requirements.txt
ollama pull qwen3:14b
```

Then:
1. Copy `wulver_results\` from the results zip into the repository folder.
2. Run steps 2–3 of section 1.

A GPU with about 10 GB of memory runs `qwen3:14b` comfortably. On a smaller GPU, set `PRISM_MODEL=qwen3:8b` in `.env`; answers will be a little weaker.
