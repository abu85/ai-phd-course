# AI, LLMs and Agents for Natural Scientists

Session material for a PhD-level course for students in agriculture, ecology, molecular biology, plant pathology and plant physiology. It is not tied to any one university: you can run it on your own platform, and `running-the-course.qmd` lists what to fill in first. Every new exercise is in **Python and R** and runs offline.

| Meetings | Topic |
|---|---|
| 1–3 | AI basics, fair testing, image models |
| 4–6 | Language models, prompting, protein models |
| 7 | AI in genetics: build a DNA language model and compare it with conservation |
| 8–11 | Answers from documents, agents, testing, ethics and project planning |
| 12 | AI in genetics research, and where it is heading |
| Workshop and presentations | A small app, tested by other people |

The dates in the material are proposals for autumn 2027. Credits, learning outcomes, entry requirements and the rules on AI tools and data are set by whoever runs the course.

## Try it

```bash
pip install -r requirements.txt
python code/python/08_ask_documents.py --backend mock
python code/python/07_variant_scores.py
streamlit run code/python/13_app.py
```

```bash
Rscript code/R/08_ask_documents.R --backend mock
Rscript code/R/07_variant_scores.R
Rscript code/R/13_app.R
```

See [setup.qmd](setup.qmd) for installation and [teachers.qmd](teachers.qmd) for how to change the material.

## Built on

- [AI for Agriculturists & Biologists](https://github.com/abu85/ai-for-agri-bio)
- [Agentic AI for Agriculture & Biology](https://github.com/abu85/agentic-ai-agribio), which also supplies `core.py`, `cli.py`, `evaluation.py` and `agent_core.R`

## Website

`quarto preview` shows the site on your computer. The workflow *Check course* tests the code and builds the site on every push. It does not publish anything.

## Licence

Text: CC BY 4.0. Code: MIT. Data: simulated, CC0. See [LICENSE](LICENSE).
