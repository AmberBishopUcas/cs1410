# Token and chunk utilities for the language model pipeline.
# These functions convert between text, vocabulary tokens, and embedded matrix values.
import os
from csv_handling import csv_to_list
from matrix_handling import create_matrix, randomise_matrix, save_matrix, load_matrix, hadamard_product

wrdlst_filename = os.path.join(os.path.dirname(__file__), "wordlist.csv")
wordlist_matrix = os.path.join(os.path.dirname(__file__), "wordlist_matrix.txt")


def sentence_to_chunks(sentence, wordlist_path=None):
    """Merge common adjacent characters into larger vocabulary chunks when possible."""
    if wordlist_path is None:
        wordlist_path = wrdlst_filename
    wordlist = set(csv_to_list(wordlist_path))
    tokens = []
    for character in sentence:
        if character == "\n":
            continue
        tokens.append(character)
        while len(tokens) > 1 and tokens[-2] + tokens[-1] in wordlist:
            last_token = tokens.pop()
            tokens[-1] += last_token
    return tokens


def chunk_to_tokens(chunk, wordlist_path=None):
    """Translate a chunk or character sequence into numeric token IDs from the vocabulary."""
    if wordlist_path is None:
        wordlist_path = wrdlst_filename
    wordlist = csv_to_list(wordlist_path)
    token_ids = {token: index + 1 for index, token in enumerate(wordlist)}
    unknown_token = token_ids["<UNK>"]
    tokens = []
    for token in chunk:
        if token.isspace():
            token = "<SPACE>"
        # map each known token to its ID, otherwise fall back to the unknown token
        tokens.append(token_ids.get(token, unknown_token))
    return tokens


def tokens_to_matrix(tokens, matrix_path=None):
    """Map a sequence of token IDs into their corresponding embedding rows."""
    if matrix_path is None:
        matrix_path = wordlist_matrix
    matrix = load_matrix(matrix_path)
    matrix_tokens = []
    for token in tokens:
        # each token ID points to one row in the embedding matrix
        matrix_tokens.append(matrix[token - 1])
    return matrix_tokens


def token_to_chunk(tokens, wordlist_path=None):
    """Convert numeric token IDs back into readable text fragments for decoding."""
    if wordlist_path is None:
        wordlist_path = wrdlst_filename
    wordlist = csv_to_list(wordlist_path)
    chunks = []
    for token in tokens:
        token = wordlist[token - 1]
        if token == "<SPACE>":
            token = " "
        chunks.append(token)
    return chunks


def chunk_to_sentence(chunks):
    """Join chunk strings back into a single sentence string."""
    return "".join(chunks)

def sentence_to_tokens(sentence, wordlist_path=None):
    """Convert a sentence string directly into a list of numeric token IDs."""
    chunks = sentence_to_chunks(sentence, wordlist_path)
    tokens = chunk_to_tokens(chunks, wordlist_path)
    return tokens


def sentence_to_matrix(sentence, wordlist_path=None, matrix_path=None):
    """Convert a sentence string directly into a matrix of embedded vectors."""
    tokens = sentence_to_tokens(sentence, wordlist_path)
    return tokens_to_matrix(tokens, matrix_path)