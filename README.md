# Comparing LLMs for political entity extraction

A methodological evaluation of three OpenAI models on extracting political actor
mentions from Slovak parliamentary speech, using **quote validation as a proxy for
ground truth**.

Full write-up: [`paper.pdf`](paper.pdf) (source in [`paper.tex`](paper.tex)).

## The problem

Ground-truth annotation for entity extraction is expensive, which makes it hard to
tell whether an LLM is extracting entities or inventing them. This study uses a
cheaper proxy: the model must return a **verbatim quote** from the source text
supporting every mention it extracts. If the quote does not appear in the source,
the extraction is treated as likely fabricated.

That turns hallucination into something measurable without any hand-labelled data.

## Data

200 speeches by Robert Fico from the Slovak National Council.

## Results

| Metric | GPT-4o-mini | GPT-4.1-mini | GPT-4.1-nano |
| --- | ---: | ---: | ---: |
| Total mentions extracted | 492 | 386 | 299 |
| Mentions per speech | 2.46 | 1.93 | 1.50 |
| **Hallucinated quotes** | 15.2% | **7.3%** | 26.8% |
| **Mention resolution rate** | 42.1% | 53.9% | **65.9%** |

**No model wins outright.** GPT-4.1-mini hallucinates least (7.3%) but GPT-4.1-nano
resolves mentions best (65.9%) while hallucinating most (26.8%). Resolution rate
correlates negatively with extraction volume: the models that extract more mentions
resolve a smaller share of them.

Every model returned a quote for every mention — none left the field empty — so the
prompt constraint was followed in form by all three. Only quote *accuracy* separated
them, which is exactly the failure mode a naive pipeline would miss.

The practical implication is that model choice materially affects extraction
reliability at equal prompting effort, and that the right choice depends on whether
your downstream task punishes fabrication or missed resolution more.

## Repository contents

| Path | Contents |
| --- | --- |
| `paper.pdf` / `paper.tex` | Full write-up with methods, results and discussion |
| `analysis_notebook.ipynb` | Extraction pipeline and evaluation |
| `code/` | Supporting scripts |
| `figures/` | Generated figures |
| `results/` | Per-model extraction output and scores |
| `speeches_sample.json` | Sample of the input speech data |

## Reproducing

Running the extraction requires an OpenAI API key and will incur cost across the three
models. `experiment_state.json` records the state of the completed run, and `results/`
contains its output, so the analysis and figures can be regenerated without re-querying
the models.
