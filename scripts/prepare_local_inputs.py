"""Extract only the known input files from the original coursework archive; no network."""
import argparse
from pathlib import Path
from zipfile import ZipFile

FILES = {
    'corpus': ['stage1/corpus_passages.jsonl', 'stage1/documents_core_500.jsonl', 'stage1/document_splits.json'],
    'pairs': ['stage2/train_pairs.jsonl', 'stage2/valid_pairs.jsonl', 'stage2/test_pairs_internal.jsonl'],
    'rag_test': ['stage2/rag_test_200_audited_corrected.jsonl'],
}

def main():
    p = argparse.ArgumentParser()
    p.add_argument('archive', type=Path)
    p.add_argument('--out', type=Path, default=Path('local_inputs'))
    a = p.parse_args()
    with ZipFile(a.archive) as z:
        for group, names in FILES.items():
            dest = a.out / group
            dest.mkdir(parents=True, exist_ok=True)
            for name in names:
                out = dest / Path(name).name
                with z.open(name) as src, out.open('wb') as dst:
                    while chunk := src.read(1024 * 1024): dst.write(chunk)
                print(out)

if __name__ == '__main__': main()
