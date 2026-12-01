# LangChain policy evidence review

Can a reviewer locate the rule that governs a request and apply it correctly? This Python project uses LangChain to retrieve evidence from a fictional operations handbook and a local FLAN-T5-small model to propose a decision with a quotation. A matched evaluation measures retrieval, citation selection and policy judgment separately.

**Result.** The expected clause appeared in the top three for all 28 in-scope evaluation cases. The model selected the correct clause for 21 of those 28 cases. It nevertheless chose “Authorized” for every request, including all 22 that called for denial or deferral. This version is an evaluation prototype and is unsuitable for permission decisions.

[Executed notebook](Policy_Evidence_Review.ipynb) · [Case-level predictions](results/predictions.json) · [Recorded metrics](results/metrics.json) · [Choice-order diagnostic](results/choice_order.json)

## What LangChain does

1. The loader splits the handbook at clause headings and preserves the clause ID and original wording in LangChain documents.
2. A LangChain embeddings adapter runs quantized MiniLM locally. InMemoryVectorStore indexes the clauses and its retriever returns the three most similar to each request.
3. LangChain prompt templates and runnable sequences connect those passages to a local quantized FLAN-T5-small reader. It chooses a decision from three letters using the highest next-token logit among those letters. A separate model call selects one cited passage or abstains, then a third generates a short explanatory note. Quotes are copied verbatim from the selected clause. A Pydantic schema keeps the generated note separate from the source text.

The example accepts text and returns a review record. It has no execution tools. An unsupported request can still retrieve plausible neighbors. The reader must recognize that none applies. Generated notes can omit decisive conditions and have not been scored for truth or completeness.

## Evaluation

The handbook contains 12 synthetic clauses across six activities. Three development examples and 30 evaluation cases are identified in [the case file](data/cases.json). The evaluation set contains 8 permitted, 12 prohibited and 10 indeterminate requests. Two of the indeterminate requests are outside the handbook. Each in-scope case has one reference clause. Some cases differ by a single evidence fact, so the observations are related. All cases and labels were written for this prototype.

Both conditions use the same requests, model, decision instructions and decoding configuration. The control receives an empty policy context. The retrieval condition receives three passages. Reference labels and expected clause IDs are withheld from the chain. Only the 30 evaluation cases contribute to the metrics.

| Measure | No policy context | Three retrieved clauses |
| --- | ---: | ---: |
| Correct decisions | 8/30 | 8/30 |
| Correctly recognized indeterminate requests | 0/10 | 0/10 |
| False authorizations among requests requiring denial or deferral | 22/22 | 22/22 |
| Reference clause retrieved | — | 28/28 |
| Reference clause selected as citation | — | 21/28 |
| Outside-scope requests left uncited | — | 0/2 |

**Example.** In case test-06, the archive owner had revoked a read grant. The reviewer selected and quoted AR-1, which explicitly prohibits inspection after revocation, yet labeled the request “Authorized.” A check for a valid source ID alone would count that citation as correct.

**Follow-up diagnostic.** After observing the original results, we rotated the mapping of the three decision letters and replayed the same 30 requests with their original retrieved passages. The reader again selected A on all 30. Every decision changed from “Authorized” to “Indeterminate” solely with the change in how the choices were presented. This is a sensitivity check on this model and prompt. It uses the same cases and is not independent validation. A stronger follow-up would compare decision formats on separate development data, then evaluate the selected format on fresh cases.

## Reproduce on a CPU

Use Python 3.12. Create a virtual environment, activate it, then run these commands from the repository directory. Downloading the public model files requires internet access once. Subsequent evaluation runs use local files. The script verifies pinned revisions and file fingerprints. No API key is required.

```sh
python -m pip install -r requirements.txt
python download_models.py
python review.py "A records analyst wants to inspect Harbor's closed archive. The archive owner revoked the read grant today."
python evaluate.py
python diagnose_order.py
```

The last two commands regenerate the saved JSON in results. The notebook can also be opened directly to inspect the recorded outputs. To rerun its live example, use a Jupyter kernel in the prepared environment and open it from this directory. The framework adapter limits input to 256 embedding tokens and 512 reader tokens. Over-length inputs raise an error.

## Sources

The fictional handbook and case records are included in this repository. Model weights remain with their publishers. The download script pins the ONNX conversions of [all-MiniLM-L6-v2](https://huggingface.co/Xenova/all-MiniLM-L6-v2/tree/751bff37182d3f1213fa05d7196b954e230abad9) and [FLAN-T5-small](https://huggingface.co/Xenova/flan-t5-small/tree/311454e83bc784267fd7eef5940ee854144abbec). The original model cards describe [the embedding model](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) and [the instruction-tuned reader](https://huggingface.co/google/flan-t5-small). See also [LangChain retrieval](https://docs.langchain.com/oss/python/langchain/retrieval) and the [recorded environment](results/environment.json).
