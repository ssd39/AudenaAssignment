import os
import csv
import json
import time
import re
import asyncio
import pandas as pd
from dotenv import load_dotenv
from langchain_aws import ChatBedrock
from langchain_core.output_parsers import JsonOutputParser
from langchain_core.prompts import PromptTemplate
from pydantic import BaseModel, Field
from typing import Literal

load_dotenv()

bedrock_model_id = os.getenv("BEDROCK_MODEL_ID", "us.amazon.nova-lite-v1:0")
bedrock_region = os.getenv("AWS_REGION", "us-east-1")
aws_access_key_id = os.getenv("AWS_ACCESS_KEY_ID", "")
aws_secret_access_key = os.getenv("AWS_SECRET_ACCESS_KEY", "")
output_path = os.getenv("LABELED_DATA_PATH", "data_pipeline/labeled_data.csv")


def build_llm():
    import boto3

    boto_session = boto3.Session(
        aws_access_key_id=aws_access_key_id,
        aws_secret_access_key=aws_secret_access_key,
        region_name=bedrock_region,
    )
    bedrock_client = boto_session.client("bedrock-runtime")

    llm = ChatBedrock(
        client=bedrock_client,
        model_id=bedrock_model_id,
        model_kwargs={"temperature": 0.0},
    )
    return llm


class LabelItem(BaseModel):
    urgency: Literal["low", "medium", "high"] = Field(description="Urgency level of the customer utterance")
    conversation_outcome: Literal["resolved", "unresolved", "escalated"] = Field(description="Predicted outcome of the conversation")
    human_followup_needed: bool = Field(description="Whether a human agent follow-up is needed")


parser = JsonOutputParser(pydantic_object=LabelItem)

LABEL_PROMPT = PromptTemplate(
    template="""You are a customer service analyst. Given the following list of customer utterances and their intents, assign labels to each one.

INPUT (JSON array of utterances and intents):
{data_list}

For EACH input item (in order), produce exactly one label object. The total number of output objects MUST equal {batch_size}.

{format_instructions}

Return ONLY a JSON array of label objects, with no extra text or explanation.

OUTPUT:""",
    input_variables=["data_list", "batch_size"],
    partial_variables={"format_instructions": parser.get_format_instructions()},
)


async def label_batch_async(chain, batch, batch_index, max_retries=3):
    data_list = json.dumps([{"utterance": item["utterance"], "intent": item["intent"]} for item in batch])
    for attempt in range(max_retries + 1):
        try:
            result = await chain.ainvoke({"data_list": data_list, "batch_size": str(len(batch))})
            if isinstance(result, dict):
                result = [result]
            if isinstance(result, list) and len(result) > 0:
                # Accept any non-empty list — truncate if over, fallback fills the rest if under
                if len(result) != len(batch):
                    print(f"  Batch {batch_index} info: expected {len(batch)} items, got {len(result)} — accepting partial")
                return batch_index, result[:len(batch)]
            print(f"  Batch {batch_index} warning: invalid/empty result (attempt {attempt+1}), retrying...")
        except Exception as e:
            print(f"  Batch {batch_index} LLM error (attempt {attempt+1}): {e}")
            await asyncio.sleep(2)
    return batch_index, None


async def label_batches_concurrent(llm, all_batches, max_concurrent=10):
    """Run multiple batch labeling calls concurrently with a semaphore."""
    chain = LABEL_PROMPT | llm | parser
    semaphore = asyncio.Semaphore(max_concurrent)

    async def sem_task(chain, batch, batch_index):
        async with semaphore:
            return await label_batch_async(chain, batch, batch_index)

    tasks = [
        sem_task(chain, batch, idx)
        for idx, batch in enumerate(all_batches)
    ]
    return await asyncio.gather(*tasks)


def fallback_labels(intent):
    """Rule-based fallback when LLM fails."""
    high_urgency_intents = {"complaint", "payment_issue", "registration_problems"}
    escalation_intents = {"contact_human_agent", "contact_customer_service"}

    urgency = "high" if intent in high_urgency_intents else "medium" if intent in escalation_intents else "low"
    outcome = "escalated" if intent in escalation_intents else "unresolved" if intent in high_urgency_intents else "resolved"
    human_needed = intent in (high_urgency_intents | escalation_intents)

    return {
        "urgency": urgency,
        "conversation_outcome": outcome,
        "human_followup_needed": human_needed,
    }


def run_pipeline(dataset_paths, output_path=output_path, batch_size=50, max_concurrent=5):
    llm = build_llm()

    all_rows = []
    for path in dataset_paths:
        df = pd.read_csv(path)
        all_rows.append(df)
    combined = pd.concat(all_rows, ignore_index=True)

    print(f"Total rows to label: {len(combined)}")

    # Prepare all batches
    all_batches = []
    batch_frames = []
    for i in range(0, len(combined), batch_size):
        batch = combined.iloc[i:i + batch_size]
        batch_frames.append((i, batch))
        batch_data = [{"utterance": str(row["utterance"]), "intent": str(row["intent"])} for _, row in batch.iterrows()]
        all_batches.append(batch_data)

    print(f"Total batches: {len(all_batches)}, running {max_concurrent} concurrently")

    # Run all batches concurrently
    batch_results = asyncio.run(label_batches_concurrent(llm, all_batches, max_concurrent))

    # Sort results by batch index to maintain order
    batch_results_map = {idx: labels for idx, labels in batch_results}

    results = []
    for batch_idx, (start_i, batch) in enumerate(batch_frames):
        labels_batch = batch_results_map.get(batch_idx)
        for local_idx, (idx, row) in enumerate(batch.iterrows()):
            if labels_batch and local_idx < len(labels_batch):
                labels = labels_batch[local_idx]
                labels["label_source"] = "llm"
            else:
                labels = fallback_labels(str(row["intent"]))
                labels["label_source"] = "fallback"

            results.append({
                "utterance": str(row["utterance"]),
                "intent": str(row["intent"]),
                "category": row.get("category", ""),
                "urgency": labels["urgency"],
                "conversation_outcome": labels["conversation_outcome"],
                "human_followup_needed": labels["human_followup_needed"],
                "label_source": labels["label_source"],
            })
        print(f"  Batch {batch_idx + 1} processed.")

    result_df = pd.DataFrame(results)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    result_df.to_csv(output_path, index=False)
    print(f"Labeled data saved to {output_path}")
    print(f"  LLM labeled: {sum(1 for r in results if r['label_source'] == 'llm')}")
    print(f"  Fallback labeled: {sum(1 for r in results if r['label_source'] == 'fallback')}")
    return result_df


if __name__ == "__main__":
    dataset_files = [
        "dataset/Bitext_Sample_Customer_Service_Training_Dataset.csv",
        "dataset/Bitext_Sample_Customer_Service_Testing_Dataset.csv",
        "dataset/Bitext_Sample_Customer_Service_Validation_Dataset.csv",
    ]
    run_pipeline(dataset_files)