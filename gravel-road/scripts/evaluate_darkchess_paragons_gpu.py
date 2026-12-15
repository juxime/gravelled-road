#!/usr/bin/python3
"""Production paragon evaluation: batched CUDA inference for every policy."""
from evaluate_darkchess_paragons import main

if __name__ == "__main__":
    main(backend="cuda")
