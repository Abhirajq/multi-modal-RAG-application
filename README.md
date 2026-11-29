# Multi-Modal RAG

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Abhirajq/multi-modal-RAG-application/blob/main/Multi_Modal_RAG.ipynb)

Question answering over a mixed collection of text and images: Wikipedia articles and photos about electric vehicles, plus Tesla's 2021 annual report (10-K). Text and images are embedded into separate Qdrant collections in one multi-modal index. The top matches of each kind are retrieved for a question, and GPT-4o answers from the retrieved text and images together.

Adapted from LlamaIndex's [multi-modal retrieval example](https://github.com/run-llama/llama_index/blob/main/docs/examples/multi_modal/gpt4v_multi_modal_retrieval.ipynb). The data sources, the Wikipedia article list and the Tesla 10-K come from that example.

**Stack:** Python · LlamaIndex · Qdrant · CLIP · GPT-4o · Jupyter (Google Colab)

## Pipeline

1. **Image descriptions.** GPT-4o describes five Tesla specification screenshots. They are printed, not indexed.
2. **Data.** Text and up to 20 images per article for 11 EV-related Wikipedia pages, plus the Tesla 2021 10-K as HTML.
3. **Index.** A `MultiModalVectorStoreIndex` on local Qdrant, with a text collection and an image collection. Images are embedded with CLIP (ViT-B/32) and text with LlamaIndex's default OpenAI embedding model.
4. **Retrieval.** The top 3 text passages and top 3 images for each question.
5. **Answer.** GPT-4o is prompted to answer only from the retrieved text and images.

## What the saved run shows

- The multi-modal index built successfully.
- "What is the best electric Sedan?" retrieved 3 text passages and 3 photos of the Tesla Model S.
- "Compare the design features of Tesla Model S and Rivian R1" produced an answer grounded in the retrieved passages, shown with the retrieved images.

## Run it

**In Colab (easiest):** open the notebook with the badge above, add your OpenAI key under **Secrets** (key icon in the left sidebar) as `OPENAI_API_KEY`, then run all cells. GPT-4o calls are billed to your OpenAI account.

**Locally:** use Python 3.10, then:

```bash
git clone https://github.com/Abhirajq/multi-modal-RAG-application.git
cd multi-modal-RAG-application
pip install -r requirements.txt
jupyter notebook Multi_Modal_RAG.ipynb
```

Outside Colab, replace the `google.colab` `userdata` lines in section 3 with your key from an environment variable.

## Limitations

- There is no evaluation: no labelled questions and no retrieval metrics.
- In the saved run, Wikipedia rate-limited the image downloads (HTTP 429), so the image set is partial.
- The question is cut to its first 50 characters before retrieval (`MAX_TOKENS = 50` counts characters, not tokens).
- The code targets LlamaIndex 0.10.x. Newer versions changed the multi-modal APIs, so `requirements.txt` pins the versions it ran with.
