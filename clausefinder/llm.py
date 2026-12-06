"""LLM relevance judge used as a re-ranker.

Pointwise yes/no relevance: for each (query, passage) the LLM is asked whether the passage
contains the clause, and the score is P("Yes") from the next-token distribution
(the standard pointwise LLM-ranking setup). Running every passage through an LLM is too slow,
so the LLM re-ranks the top-N candidates from a first-stage retriever (embeddings by default);
passages outside the candidate set keep their first-stage order below the re-ranked ones.

Backends:
  local   (default) Hugging Face causal LM, runs on Apple MPS / CUDA / CPU.
          Default model Qwen/Qwen2.5-1.5B-Instruct (Apache-2.0). Set CLAUSEFINDER_LLM to change.
  bedrock Amazon Bedrock Converse API; asks for a 0-3 grade (no logprobs on Bedrock).
          Set CLAUSEFINDER_LLM_BACKEND=bedrock and CLAUSEFINDER_BEDROCK_MODEL. Needs
          bedrock:InvokeModel on the active AWS credentials.
"""
import json
import os
import re
import numpy as np

LOCAL_MODEL = os.environ.get("CLAUSEFINDER_LLM", "Qwen/Qwen2.5-1.5B-Instruct")
BEDROCK_MODEL = os.environ.get("CLAUSEFINDER_BEDROCK_MODEL", "us.anthropic.claude-haiku-4-5-20251001-v1:0")

SYSTEM = ("You review clauses in Terms of Service and Privacy Policy documents. "
          "Answer only Yes or No.")
PROMPT = ("Clause the user is looking for: {query}\n\n"
          "Passage from a policy:\n\"\"\"{passage}\"\"\"\n\n"
          "Does this passage state or directly describe that clause? Answer Yes or No.")


class LocalLLMJudge:
    name = "llm"

    def __init__(self, model_name: str = LOCAL_MODEL, batch_size: int = 16, max_passage_words: int = 180):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        self.device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
        dtype = torch.float16 if self.device != "cpu" else torch.float32
        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.tok.padding_side = "left"
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(model_name, dtype=dtype).to(self.device).eval()
        self.batch_size = batch_size
        self.max_words = max_passage_words
        self.yes_ids = self._ids(["Yes", " Yes", "yes"])
        self.no_ids = self._ids(["No", " No", "no"])
        self.model_name = model_name

    def _ids(self, words):
        return sorted({self.tok.encode(w, add_special_tokens=False)[0] for w in words})

    def _prompt(self, query, passage):
        passage = " ".join(passage.split()[: self.max_words])
        msgs = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": PROMPT.format(query=query, passage=passage)}]
        return self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    def score(self, query: str, passages: list[str]) -> np.ndarray:
        out = []
        torch = self.torch
        for i in range(0, len(passages), self.batch_size):
            batch = [self._prompt(query, p) for p in passages[i:i + self.batch_size]]
            enc = self.tok(batch, return_tensors="pt", padding=True).to(self.device)
            with torch.no_grad():
                logits = self.model(**enc).logits[:, -1, :].float()
            lp = torch.log_softmax(logits, dim=-1)
            yes = torch.logsumexp(lp[:, self.yes_ids], dim=-1)
            no = torch.logsumexp(lp[:, self.no_ids], dim=-1)
            out.append(torch.sigmoid(yes - no).cpu().numpy())  # P(yes | yes or no)
        return np.concatenate(out) if out else np.zeros(0, dtype=np.float32)


class BedrockLLMJudge:
    """Graded 0-3 judgments via Bedrock Converse, mapped to [0, 1]."""
    name = "llm"

    def __init__(self, model_id: str = BEDROCK_MODEL, region: str = None):
        import boto3
        self.client = boto3.client("bedrock-runtime", region_name=region or os.environ.get("AWS_REGION", "us-east-1"))
        self.model_name = model_id

    def score(self, query: str, passages: list[str]) -> np.ndarray:
        listing = "\n\n".join(f"[{i}] {' '.join(p.split()[:180])}" for i, p in enumerate(passages))
        prompt = (f"Clause the user is looking for: {query}\n\nRate each policy passage: 3 = states the clause, "
                  "2 = closely related, 1 = mentions the topic, 0 = unrelated.\n\n"
                  f"{listing}\n\nReturn only JSON: {{\"scores\": [one integer per passage, in order]}}")
        r = self.client.converse(modelId=self.model_name, system=[{"text": SYSTEM.replace(' Answer only Yes or No.', '')}],
                                 messages=[{"role": "user", "content": [{"text": prompt}]}],
                                 inferenceConfig={"maxTokens": 400, "temperature": 0})
        text = r["output"]["message"]["content"][0]["text"]
        scores = json.loads(re.search(r"\{.*\}", text, re.S).group(0))["scores"]
        scores = (list(scores) + [0] * len(passages))[: len(passages)]
        return np.asarray(scores, dtype=np.float32) / 3.0


def make_judge():
    if os.environ.get("CLAUSEFINDER_LLM_BACKEND", "local") == "bedrock":
        return BedrockLLMJudge()
    return LocalLLMJudge()


def rerank_scores(first_stage: np.ndarray, judge_scores: np.ndarray, cand: np.ndarray) -> np.ndarray:
    """Final scores: candidates get 1 + LLM score (always above non-candidates), others keep a squashed first-stage score."""
    fs = first_stage.astype(np.float32)
    lo, hi = fs.min(), fs.max()
    out = (fs - lo) / (hi - lo + 1e-9) * 0.999
    out[cand] = 1.0 + judge_scores
    return out
