# Submission checklist (deadline 14 December 2026)

These are the course requirements as summarised from the professor's slides earlier in this project. Check each one
against the slide deck before submitting.

- [ ] Public GitHub repo with this code; Mahmud added as a collaborator
- [ ] README runs in 5 commands or fewer (conda create, conda activate, pip install, pytest, python demo.py)
- [ ] A running AI model: fine-tuned YOLO (`models/best.pt`) and the Gemini agent (`.env` with a key)
- [ ] Agent decision log from at least 3 scenarios, including one where the agent correctly does NOT act
      (`caution_pass`, `two_workers`: screenshot the dashboard's "Agent decision log" tab)
- [ ] User interface: the Streamlit dashboard
- [ ] Numbers: mAP from Colab, `docs/evaluation.md`, STOP latency from the dashboard's "Events and commands" tab
- [ ] 3-minute demo video (script below)
- [ ] 5 slides: problem, architecture, demo, results, limitations
- [ ] AI-use statement: say plainly which parts were written with AI help; both of you can explain every file
- [ ] Contribution table: who did what
- [ ] Registration form uploaded to eCampus

## 3-minute video script

1. 0:00 The problem: workers, heavy machines, blind spots. (20 s)
2. 0:20 Architecture: "two speeds: the stop never waits for the AI". (30 s)
3. 0:50 `python demo.py`, scenario `approach`: warning at 7.5 m from time-to-collision, STOP at 3.8 m. Open the
   decision log and show the tool calls. (50 s)
4. 1:40 `caution_pass` and `two_workers`: "the agent chose to do nothing, and explains why". (35 s)
5. 2:15 `retreat`: the approval card, click Approve, the machine restarts. (25 s)
6. 2:40 Results table and limitations. (20 s)
