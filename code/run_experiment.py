#!/usr/bin/env python3
"""
3-Model Comparison Experiment for Final Paper
=============================================

This script orchestrates a comparative evaluation of three LLM models for
extracting political actor mentions from Slovak parliamentary speeches.

RESEARCH DESIGN:
    - Sample: 200 speeches by Robert Fico (seed=42 for reproducibility)
    - Models: GPT-4o-mini, GPT-4.1-mini, GPT-4.1-nano
    - Prompt: v3 (with hallucination prevention instructions)
    - Metrics: Hallucination rate (via quote validation), resolution rate

WORKFLOW:
    1. --submit  : Create batch files and submit to OpenAI Batch API
    2. --status  : Check progress of batch jobs
    3. --download: Download completed batch results
    4. --resolve : Validate quotes and resolve mentions to MP IDs

Usage:
    conda run -n text_as_data python run_experiment.py --submit
    conda run -n text_as_data python run_experiment.py --status
    conda run -n text_as_data python run_experiment.py --download
    conda run -n text_as_data python run_experiment.py --resolve

Author: [Your Name]
Date: January 2025
"""

import argparse
import json
import sqlite3
import random
import time
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Optional
import sys

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from extractor.config import config
from extractor.batch import (
    load_prompt,
    create_extraction_request,
    submit_batch_from_file,
    wait_for_completion,
    download_results,
    check_status,
)
from extractor.resolver import MentionResolver

# =============================================================================
# Experiment Configuration
# =============================================================================

MODELS = ["gpt-4o-mini", "gpt-4.1-mini", "gpt-4.1-nano"]
NUM_SPEECHES = 200
SEED = 42
PROMPT_VERSION = "v3"

EXPERIMENT_DIR = Path(__file__).parent.parent
RESULTS_DIR = EXPERIMENT_DIR / "results"
BATCHES_DIR = EXPERIMENT_DIR / "batches"
STATE_FILE = EXPERIMENT_DIR / "experiment_state.json"

# =============================================================================
# Helper Functions
# =============================================================================

def get_random_fico_speeches(db_path: str, count: int = 200, seed: int = 42) -> List[Dict]:
    """
    Load a random sample of Fico speeches from the database.

    Uses a fixed seed for reproducibility, ensuring the same speeches
    are selected across all models for fair comparison.

    Args:
        db_path: Path to the SQLite database containing speeches
        count: Number of speeches to sample (default: 200)
        seed: Random seed for reproducibility (default: 42)

    Returns:
        List of speech dictionaries with term, date, and text
    """
    random.seed(seed)

    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()

    cursor.execute("""
        SELECT term, term_id, fullname, party_short, date, speech
        FROM speeches
        WHERE fullname = 'Fico, Robert'
        AND speech IS NOT NULL
        AND length(speech) > 100
    """)

    all_speeches = [dict(row) for row in cursor.fetchall()]
    conn.close()

    print(f"[DATA] Found {len(all_speeches)} Fico speeches in database")
    selected = random.sample(all_speeches, min(count, len(all_speeches)))
    print(f"[DATA] Selected {len(selected)} speeches with seed={seed}")

    return selected


def load_state() -> Dict:
    """Load experiment state from file."""
    if STATE_FILE.exists():
        with open(STATE_FILE) as f:
            return json.load(f)
    return {"batches": {}, "speeches_loaded": False}


def save_state(state: Dict):
    """Save experiment state to file."""
    with open(STATE_FILE, 'w') as f:
        json.dump(state, f, indent=2)


def validate_quotes(extraction: Dict, speech_text: str) -> Dict:
    """
    Validate extracted quotes against the original speech text.

    This is our primary method for detecting hallucinations. For each mention,
    we check if the extracted quote string exists verbatim in the source speech.
    Quotes not found are classified as "hallucinated" - fabricated by the model.

    Args:
        extraction: Dictionary containing extracted mentions with quotes
        speech_text: Original speech text to validate against

    Returns:
        Updated extraction dict with quote_status for each mention and
        aggregated validation statistics (valid/hallucinated/missing counts)
    """
    mentions = extraction.get("mentions", [])
    validation_stats = {"total": 0, "valid": 0, "hallucinated": 0, "missing": 0}

    for mention in mentions:
        quote = mention.get("quote", "")
        validation_stats["total"] += 1

        if not quote:
            mention["quote_status"] = "missing"
            validation_stats["missing"] += 1
        elif quote in speech_text:
            mention["quote_status"] = "valid"
            validation_stats["valid"] += 1
        else:
            mention["quote_status"] = "hallucinated"
            validation_stats["hallucinated"] += 1

    extraction["quote_validation"] = validation_stats
    return extraction


# =============================================================================
# Experiment Steps
# =============================================================================

def submit_batches():
    """Submit batch jobs for all 3 models."""
    print("\n" + "=" * 80)
    print("SUBMITTING BATCH JOBS FOR 3-MODEL COMPARISON")
    print("=" * 80)

    # Create directories
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    BATCHES_DIR.mkdir(parents=True, exist_ok=True)

    # Load state
    state = load_state()

    # Load speeches (same for all models)
    print(f"\n[LOADING] Loading {NUM_SPEECHES} speeches with seed={SEED}...")
    speeches = get_random_fico_speeches(str(config.db_path), NUM_SPEECHES, SEED)

    # Save speeches for reproducibility
    speeches_file = EXPERIMENT_DIR / "speeches_sample.json"
    with open(speeches_file, 'w') as f:
        json.dump(speeches, f, indent=2, ensure_ascii=False)
    print(f"[LOADING] Saved speech sample to {speeches_file}")
    state["speeches_loaded"] = True
    state["num_speeches"] = len(speeches)

    # Load prompt
    config.set_prompt_version(PROMPT_VERSION)
    system_prompt = load_prompt(config.extract_prompt_path)
    print(f"[PROMPT] Using prompt version: {PROMPT_VERSION}")
    print(f"[PROMPT] Prompt length: {len(system_prompt)} characters")

    # Submit batch for each model
    for model in MODELS:
        print(f"\n[{model}] Creating batch file...")

        batch_file = BATCHES_DIR / f"batch_{model}_{NUM_SPEECHES}.jsonl"

        with open(batch_file, 'w') as f:
            for speech in speeches:
                req = create_extraction_request(speech, system_prompt, model=model)
                f.write(json.dumps(req) + '\n')

        file_size_mb = batch_file.stat().st_size / (1024 * 1024)
        print(f"[{model}] Batch file: {batch_file.name} ({file_size_mb:.2f} MB)")

        # Submit batch
        print(f"[{model}] Submitting to OpenAI Batch API...")
        try:
            batch_id, file_id = submit_batch_from_file(batch_file)
            state["batches"][model] = {
                "batch_id": batch_id,
                "file_id": file_id,
                "status": "submitted",
                "submitted_at": datetime.now().isoformat(),
                "batch_file": str(batch_file),
            }
            print(f"[{model}] ✓ Submitted: {batch_id}")
        except Exception as e:
            print(f"[{model}] ✗ Failed to submit: {e}")
            state["batches"][model] = {"error": str(e)}

    save_state(state)
    print(f"\n[STATE] Experiment state saved to {STATE_FILE}")
    print("\n" + "=" * 80)
    print("BATCHES SUBMITTED - Use --status to monitor progress")
    print("=" * 80)


def check_batch_status():
    """Check status of all submitted batches."""
    print("\n" + "=" * 80)
    print("BATCH STATUS CHECK")
    print("=" * 80)

    state = load_state()

    if not state.get("batches"):
        print("No batches submitted yet. Run with --submit first.")
        return

    all_complete = True
    for model, info in state["batches"].items():
        if "error" in info:
            print(f"\n[{model}] ERROR: {info['error']}")
            all_complete = False
            continue

        batch_id = info["batch_id"]
        try:
            status = check_status(batch_id)
            state["batches"][model]["status"] = status.status
            state["batches"][model]["request_counts"] = status.request_counts

            completed = status.request_counts.get("completed", 0)
            failed = status.request_counts.get("failed", 0)
            total = status.request_counts.get("total", NUM_SPEECHES)

            print(f"\n[{model}]")
            print(f"  Batch ID: {batch_id}")
            print(f"  Status: {status.status}")
            print(f"  Progress: {completed}/{total} completed, {failed} failed")

            if status.status != "completed":
                all_complete = False
        except Exception as e:
            print(f"\n[{model}] Error checking status: {e}")
            all_complete = False

    save_state(state)

    if all_complete:
        print("\n" + "=" * 80)
        print("ALL BATCHES COMPLETE - Use --download to get results")
        print("=" * 80)
    else:
        print("\n[INFO] Some batches still processing. Check again later.")


def download_all_results():
    """Download results from all completed batches."""
    print("\n" + "=" * 80)
    print("DOWNLOADING BATCH RESULTS")
    print("=" * 80)

    state = load_state()

    if not state.get("batches"):
        print("No batches found. Run with --submit first.")
        return

    for model, info in state["batches"].items():
        if "error" in info:
            print(f"\n[{model}] Skipping (submission error)")
            continue

        batch_id = info["batch_id"]
        output_file = RESULTS_DIR / f"raw_{model}.jsonl"

        print(f"\n[{model}] Downloading results...")
        try:
            status = check_status(batch_id)
            if status.status != "completed":
                print(f"[{model}] Batch not complete yet (status: {status.status})")
                continue

            bytes_written = download_results(batch_id, output_file, cleanup=False)
            print(f"[{model}] ✓ Downloaded {bytes_written/1024:.1f} KB to {output_file}")
            state["batches"][model]["downloaded"] = True
            state["batches"][model]["output_file"] = str(output_file)
        except Exception as e:
            print(f"[{model}] Error downloading: {e}")
            import traceback
            traceback.print_exc()

    save_state(state)


def resolve_mentions():
    """Resolve mentions and validate quotes for all models."""
    print("\n" + "=" * 80)
    print("RESOLVING MENTIONS AND VALIDATING QUOTES")
    print("=" * 80)

    state = load_state()

    # Load original speeches for quote validation
    speeches_file = EXPERIMENT_DIR / "speeches_sample.json"
    if not speeches_file.exists():
        print("Speeches file not found. Run --submit first.")
        return

    with open(speeches_file) as f:
        speeches = json.load(f)

    # Create speech lookup by custom_id
    speech_lookup = {}
    for s in speeches:
        custom_id = f"t{s['term']}-s{int(s['term_id'])}"
        speech_lookup[custom_id] = s["speech"]

    # Initialize resolver
    resolver = MentionResolver(str(config.db_path), use_llm=False)

    for model in MODELS:
        print(f"\n[{model}] Processing results...")

        raw_file = RESULTS_DIR / f"raw_{model}.jsonl"
        if not raw_file.exists():
            print(f"[{model}] No raw results found. Run --download first.")
            continue

        # Collect all extractions
        all_results = []
        quote_stats = {"total": 0, "valid": 0, "hallucinated": 0, "missing": 0}
        resolution_stats = {"total": 0, "resolved": 0, "unresolved": 0}

        # Read JSONL file (one result per line)
        with open(raw_file) as f:
            for line in f:
                try:
                    result = json.loads(line.strip())
                    custom_id = result.get("custom_id", "")

                    # Extract the actual response content
                    response = result.get("response", {})
                    body = response.get("body", {})
                    choices = body.get("choices", [])

                    if not choices:
                        print(f"[{model}] No choices in result for {custom_id}")
                        continue

                    content = choices[0].get("message", {}).get("content", "{}")
                    extraction = json.loads(content)

                    # Validate quotes
                    speech_text = speech_lookup.get(custom_id, "")
                    extraction = validate_quotes(extraction, speech_text)

                    # Aggregate quote stats
                    qs = extraction.get("quote_validation", {})
                    for key in quote_stats:
                        quote_stats[key] += qs.get(key, 0)

                    # Resolve mentions
                    mentions = extraction.get("mentions", [])
                    for mention in mentions:
                        resolution_stats["total"] += 1
                        resolved = resolver.resolve(mention)
                        # Convert ResolvedMention to dict if needed
                        if hasattr(resolved, '__dict__'):
                            resolved_dict = {
                                "resolved": resolved.resolved,
                                "mp_id": resolved.mp_id,
                                "resolved_fullname": resolved.resolved_fullname,
                                "resolved_party": resolved.resolved_party,
                                "resolution_method": resolved.resolution_method,
                                "confidence": resolved.confidence,
                            }
                        else:
                            resolved_dict = resolved
                        mention.update(resolved_dict)
                        if resolved_dict.get("resolved"):
                            resolution_stats["resolved"] += 1
                        else:
                            resolution_stats["unresolved"] += 1

                    all_results.append({
                        "custom_id": custom_id,
                        "extraction": extraction,
                    })
                except Exception as e:
                    print(f"[{model}] Error processing line: {e}")

        # Calculate rates
        resolution_rate = resolution_stats["resolved"] / resolution_stats["total"] if resolution_stats["total"] > 0 else 0
        hallucination_rate = quote_stats["hallucinated"] / quote_stats["total"] if quote_stats["total"] > 0 else 0

        # Save processed results
        output_file = RESULTS_DIR / f"processed_{model}.json"
        summary = {
            "model": model,
            "num_speeches": len(all_results),
            "prompt_version": PROMPT_VERSION,
            "seed": SEED,
            "timestamp": datetime.now().isoformat(),
            "quote_validation": quote_stats,
            "hallucination_rate": hallucination_rate,
            "resolution_stats": resolution_stats,
            "resolution_rate": resolution_rate,
        }

        with open(output_file, 'w') as f:
            json.dump({"summary": summary, "results": all_results}, f, indent=2, ensure_ascii=False)

        print(f"[{model}] Results:")
        print(f"  Speeches processed: {len(all_results)}")
        print(f"  Total mentions: {resolution_stats['total']}")
        print(f"  Quote validation: {quote_stats['valid']}/{quote_stats['total']} valid ({100*(1-hallucination_rate):.1f}%)")
        print(f"  Hallucinations: {quote_stats['hallucinated']} ({100*hallucination_rate:.1f}%)")
        print(f"  Resolution rate: {resolution_stats['resolved']}/{resolution_stats['total']} ({100*resolution_rate:.1f}%)")
        print(f"  Saved to: {output_file}")

    resolver.close()
    print("\n" + "=" * 80)
    print("PROCESSING COMPLETE")
    print("=" * 80)


def main():
    parser = argparse.ArgumentParser(description="3-Model Comparison Experiment")
    parser.add_argument("--submit", action="store_true", help="Submit batch jobs for all models")
    parser.add_argument("--status", action="store_true", help="Check batch status")
    parser.add_argument("--download", action="store_true", help="Download completed results")
    parser.add_argument("--resolve", action="store_true", help="Resolve mentions and validate quotes")
    parser.add_argument("--all", action="store_true", help="Run submit, then wait for completion")

    args = parser.parse_args()

    if args.submit or args.all:
        submit_batches()

    if args.status:
        check_batch_status()

    if args.download:
        download_all_results()

    if args.resolve:
        resolve_mentions()

    if args.all:
        print("\n[WAITING] Polling for batch completion...")
        while True:
            time.sleep(300)  # Check every 5 minutes
            state = load_state()
            all_done = True
            for model, info in state.get("batches", {}).items():
                if "error" not in info:
                    status = check_status(info["batch_id"])
                    if status.status != "completed":
                        all_done = False
                        print(f"[{model}] Still processing... ({status.status})")
            if all_done:
                print("\nAll batches complete!")
                download_all_results()
                resolve_mentions()
                break

    if not any([args.submit, args.status, args.download, args.resolve, args.all]):
        parser.print_help()


if __name__ == "__main__":
    main()
