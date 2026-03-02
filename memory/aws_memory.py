"""
AWS Self-Managed memory strategy.

Architecture
------------
- S3       : stores raw session text (one object per session)
- DynamoDB : stores structured facts extracted by an LLM, each fact includes
             a dense embedding vector (stored as a JSON-encoded list)
- OpenAI   : extracts structured facts, resolves conflicts, and generates embeddings

Ingestion flow (per session)
    1. Upload raw text to S3.
    2. Call LLM to extract a list of JSON facts: {content, entities, type}.
    3. Embed each fact via OpenAI embeddings API.
    4. Before writing, scan DynamoDB for any fact that is semantically similar
       (cosine > 0.92) — if found, ask LLM to reconcile and overwrite.
    5. Write final facts to DynamoDB.

Retrieval flow (per question)
    1. Scan all DynamoDB items (feasible for experiment scale).
    2. Compute cosine similarity between query embedding and stored embeddings.
    3. Return the top-k facts as a bullet list.
"""

import json
import uuid
import numpy as np
import boto3
from botocore.exceptions import ClientError

import config
from llm_client import OpenAIClient
from .base_memory import BaseMemory


_EXTRACT_SYSTEM = """\
Extract structured facts from the following text. Return a JSON array where \
each element has exactly these fields:
  "content"  : the fact as one complete, self-contained sentence
  "entities" : a JSON array of the key people / places / objects mentioned
  "type"     : one of [person, event, fact, preference, relationship, skill]

Return ONLY valid JSON — no markdown fences, no prose."""

_RECONCILE_SYSTEM = """\
You are a fact reconciliation assistant. Given an existing fact and a new \
(possibly conflicting) fact about the same topic, decide what the correct, \
up-to-date fact should be. Return a single JSON object:
  {"content": "<reconciled fact as one sentence>",
   "entities": [...],
   "type": "<type>"}
Return ONLY valid JSON."""

CONFLICT_THRESHOLD = 0.92  # cosine similarity above this → treat as conflict


class AWSMemory(BaseMemory):
    """
    AWS-backed memory using DynamoDB (structured facts) + S3 (raw sessions).
    LLM extraction, conflict resolution, and embeddings use OpenAI.
    """

    def __init__(
        self,
        llm_client: OpenAIClient | None = None,
        table_name: str = config.DYNAMODB_TABLE,
        bucket_name: str = config.S3_BUCKET,
        region: str = config.AWS_REGION,
        top_k: int = config.TOP_K,
        max_session_chars: int = config.MAX_SESSION_CHARS,
    ):
        self.llm = llm_client or OpenAIClient()
        self.table_name = table_name
        self.bucket_name = bucket_name
        self.region = region
        self.top_k = top_k
        self.max_session_chars = max_session_chars

        self.dynamodb = boto3.resource("dynamodb", region_name=region)
        self.s3 = boto3.client("s3", region_name=region)

        self._ensure_resources()

    # ------------------------------------------------------------------
    # BaseMemory interface
    # ------------------------------------------------------------------

    def reset(self) -> None:
        """Delete all facts from DynamoDB (keeps the table itself)."""
        table = self.dynamodb.Table(self.table_name)
        scan = table.scan(ProjectionExpression="fact_id")
        with table.batch_writer() as batch:
            for item in scan["Items"]:
                batch.delete_item(Key={"fact_id": item["fact_id"]})
        while "LastEvaluatedKey" in scan:
            scan = table.scan(
                ProjectionExpression="fact_id",
                ExclusiveStartKey=scan["LastEvaluatedKey"],
            )
            with table.batch_writer() as batch:
                for item in scan["Items"]:
                    batch.delete_item(Key={"fact_id": item["fact_id"]})

    def add_session(self, session_text: str, session_id: int) -> None:
        # 1. Store raw text in S3
        s3_key = f"session_{session_id}_{uuid.uuid4().hex[:8]}.txt"
        self.s3.put_object(
            Bucket=self.bucket_name,
            Key=s3_key,
            Body=session_text.encode("utf-8"),
        )

        # 2. Extract structured facts via LLM
        truncated = session_text[: self.max_session_chars]
        messages = [
            {"role": "system", "content": _EXTRACT_SYSTEM},
            {"role": "user", "content": truncated},
        ]
        raw = self.llm.chat_json(messages, max_tokens=1200)
        facts = raw if isinstance(raw, list) else []

        # 3. Fetch existing facts for conflict detection
        existing = self._load_all_items()
        existing_embs = (
            np.array(
                [json.loads(item["embedding_json"]) for item in existing],
                dtype=np.float32,
            )
            if existing
            else None
        )

        # 4. Embed all new facts in one batch API call
        contents = [(fact.get("content") or "").strip() for fact in facts]
        contents = [c for c in contents if c]
        if not contents:
            return
        embeddings = self.llm.embed(contents)

        # 5. Write each fact (with conflict resolution)
        table = self.dynamodb.Table(self.table_name)
        for fact, content, emb_list in zip(facts, contents, embeddings):
            emb = np.array(emb_list, dtype=np.float32)

            conflict_idx = (
                self._find_conflict(emb, existing_embs) if existing_embs is not None else -1
            )

            if conflict_idx >= 0:
                old_item = existing[conflict_idx]
                reconciled = self._reconcile(old_item["content"], fact)
                if reconciled:
                    table.delete_item(Key={"fact_id": old_item["fact_id"]})
                    content = reconciled.get("content", content)
                    fact = reconciled
                    emb_list = self.llm.embed([content])[0]
                    emb = np.array(emb_list, dtype=np.float32)
                    existing.pop(conflict_idx)
                    existing_embs = np.delete(existing_embs, conflict_idx, axis=0)
                    if existing_embs.shape[0] == 0:
                        existing_embs = None

            new_item = {
                "fact_id": str(uuid.uuid4()),
                "content": content,
                "entities": json.dumps(fact.get("entities", [])),
                "type": fact.get("type", "fact"),
                "session_id": str(session_id),
                "s3_key": s3_key,
                "embedding_json": json.dumps(emb.tolist()),
            }
            table.put_item(Item=new_item)
            existing.append(new_item)
            existing_embs = (
                np.vstack([existing_embs, emb[np.newaxis]])
                if existing_embs is not None
                else emb[np.newaxis].astype(np.float32)
            )

    def retrieve(self, query: str) -> str:
        items = self._load_all_items()
        if not items:
            return ""

        query_emb = np.array(self.llm.embed([query])[0], dtype=np.float32)
        scored = []
        for item in items:
            fact_emb = np.array(json.loads(item["embedding_json"]), dtype=np.float32)
            sim = float(np.dot(query_emb, fact_emb))  # L2-normalised → cosine
            scored.append((sim, item["content"]))

        scored.sort(reverse=True)
        top = [content for _, content in scored[: self.top_k]]
        return "\n".join(f"- {f}" for f in top)

    # ------------------------------------------------------------------
    # helpers
    # ------------------------------------------------------------------

    def _ensure_resources(self) -> None:
        try:
            table = self.dynamodb.create_table(
                TableName=self.table_name,
                KeySchema=[{"AttributeName": "fact_id", "KeyType": "HASH"}],
                AttributeDefinitions=[
                    {"AttributeName": "fact_id", "AttributeType": "S"}
                ],
                BillingMode="PAY_PER_REQUEST",
            )
            table.wait_until_exists()
            print(f"[AWSMemory] Created DynamoDB table: {self.table_name}")
        except ClientError as e:
            if e.response["Error"]["Code"] != "ResourceInUseException":
                raise

        try:
            if self.region == "us-east-1":
                self.s3.create_bucket(Bucket=self.bucket_name)
            else:
                self.s3.create_bucket(
                    Bucket=self.bucket_name,
                    CreateBucketConfiguration={"LocationConstraint": self.region},
                )
            print(f"[AWSMemory] Created S3 bucket: {self.bucket_name}")
        except ClientError as e:
            code = e.response["Error"]["Code"]
            if code not in ("BucketAlreadyOwnedByYou", "BucketAlreadyExists"):
                raise

    def _load_all_items(self) -> list[dict]:
        table = self.dynamodb.Table(self.table_name)
        items = []
        resp = table.scan()
        items.extend(resp["Items"])
        while "LastEvaluatedKey" in resp:
            resp = table.scan(ExclusiveStartKey=resp["LastEvaluatedKey"])
            items.extend(resp["Items"])
        return items

    def _find_conflict(self, emb: np.ndarray, existing_embs: np.ndarray) -> int:
        sims = existing_embs @ emb  # dot product of L2-normalised vecs = cosine
        best = int(np.argmax(sims))
        return best if sims[best] > CONFLICT_THRESHOLD else -1

    def _reconcile(self, old_content: str, new_fact: dict) -> dict:
        messages = [
            {"role": "system", "content": _RECONCILE_SYSTEM},
            {
                "role": "user",
                "content": (
                    f"Existing fact: {old_content}\n\n"
                    f"New fact: {new_fact.get('content', '')}"
                ),
            },
        ]
        return self.llm.chat_json(messages, max_tokens=300)
