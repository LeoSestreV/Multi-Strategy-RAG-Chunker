import json
import os
import glob
import time
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor

from config import PropositionChunkingConfig
from main import Pipeline

def process_file(filepath: str, pipeline: Pipeline, config: PropositionChunkingConfig,
                 output_dir: str) -> str:
    filename = os.path.basename(filepath)
    
    # Extraction propre du sujet : ACKERMAN (François).txt -> ACKERMAN
    subject_name = os.path.splitext(filename)[0].split('(')[0].strip()
    
    t0 = time.perf_counter()
    with open(filepath, "r", encoding="utf-8") as f:
        raw_text = f.read()

    # On passe le nom extrait au pipeline
    chunks = pipeline.run_to_dict(raw_text, main_subject=subject_name)

    result = {
        "source_file": filename,
        "subject_name": subject_name,
        "strategy": "proposition_based_chunking",
        "timestamp": datetime.now().isoformat(),
        "config": {
            "embedding_model": config.embedding_model,
            "llm_model": config.llm_model,
        },
        "total_chunks": len(chunks),
        "chunks": chunks
    }

    out_name = f"{os.path.splitext(filename)[0]}_proposition.json"
    out_path = os.path.join(output_dir, out_name)

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    elapsed = time.perf_counter() - t0
    return f"  {filename} (Sujet: {subject_name}) -> {len(chunks)} chunks in {elapsed:.1f}s"

def main():
    config = PropositionChunkingConfig()
    pipeline = Pipeline(config)
    input_dir = os.path.abspath(config.input_dir)
    output_dir = os.path.abspath(config.output_dir)
    os.makedirs(output_dir, exist_ok=True)

    txt_files = sorted(glob.glob(os.path.join(input_dir, "*.txt")))
    if not txt_files: return

    print(f"Démarrage du traitement de {len(txt_files)} fichiers...")
    with ThreadPoolExecutor(max_workers=config.max_workers) as executor:
        futures = [executor.submit(process_file, fp, pipeline, config, output_dir) for fp in txt_files]
        for future in futures: print(future.result())

if __name__ == "__main__":
    main()