# AI, LLMs and Agents for Natural Scientists

Session material for a PhD course at SLU, for students in agriculture, ecology, molecular biology, plant pathology and plant physiology. Every new exercise is in **Python and R** and runs offline.

| Meetings | Topic |
|---|---|
| 1–3 | AI basics, fair testing, image models |
| 4–7 | Language models, prompting, sequence models, answers from documents |
| 8–10 | Agents, testing, ethics and project planning |
| Workshop and presentations | A small app, tested by other people |

The dates in the material are proposals for autumn 2027. The formal syllabus is kept separately.

## Try it

```bash
pip install -r requirements.txt
python code/python/07_ask_documents.py --backend mock
streamlit run code/python/11_app.py
```

```bash
Rscript code/R/07_ask_documents.R --backend mock
Rscript code/R/11_app.R
```

See [setup.qmd](setup.qmd) for installation and [teachers.qmd](teachers.qmd) for how to change the material.

## Built on

- [AI for Agriculturists & Biologists](https://github.com/abu85/ai-for-agri-bio)
- [Agentic AI for Agriculture & Biology](https://github.com/abu85/agentic-ai-agribio), which also supplies `core.py`, `cli.py`, `evaluation.py` and `agent_core.R`

## Website

`quarto preview` shows the site on your computer. The workflow *Check course* tests the code and builds the site on every push. It does not publish anything.

## Licence

Text: CC BY 4.0. Code: MIT. Data: simulated, CC0. See [LICENSE](LICENSE).
