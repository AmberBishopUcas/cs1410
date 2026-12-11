import os

from csv_handling import csv_to_list, save_wordlist_to_csv


MIN_PAIR_FREQUENCY = 100
PROGRESS_INTERVAL = 10


def load_word_counts(folder):
    word_counts = {}
    filenames = sorted(
        filename
        for filename in os.listdir(folder)
        if filename.lower().endswith(".txt") and filename.upper() != "README.TXT"
    )
    if not filenames:
        raise ValueError("The training data folder has no .txt files.")

    for index, filename in enumerate(filenames, start=1):
        print("BPE: reading text file {}/{}: {}".format(index, len(filenames), filename))
        file_path = os.path.join(folder, filename)
        with open(file_path, "r", encoding="utf-8") as file:
            for word in file.read().split():
                tokens = tuple(word)
                word_counts[tokens] = word_counts.get(tokens, 0) + 1
    return word_counts


def count_byte_pairs(word_counts):
    word_pairs = {}
    for tokens, word_count in word_counts.items():
        for index in range(len(tokens) - 1):
            pair = (tokens[index], tokens[index + 1])
            word_pairs[pair] = word_pairs.get(pair, 0) + word_count
    return word_pairs


def merge_pair_in_word_counts(word_counts, pair):
    merged_token = "".join(pair)
    merged_word_counts = {}
    for tokens, word_count in word_counts.items():
        merged_tokens = []
        index = 0
        while index < len(tokens):
            if (
                index < len(tokens) - 1
                and (tokens[index], tokens[index + 1]) == pair
            ):
                merged_tokens.append(merged_token)
                index += 2
            else:
                merged_tokens.append(tokens[index])
                index += 1
        merged_tokens = tuple(merged_tokens)
        merged_word_counts[merged_tokens] = (
            merged_word_counts.get(merged_tokens, 0) + word_count
        )
    return merged_word_counts


def expand_wordlist(training_folder, wordlist_filename):
    if not os.path.isdir(training_folder):
        raise ValueError("The training data folder does not exist.")
    if not os.path.isfile(wordlist_filename):
        raise ValueError("The workspace wordlist.csv does not exist.")

    wordlist = csv_to_list(wordlist_filename)
    if not wordlist:
        raise ValueError("The workspace wordlist.csv is empty.")
    word_counts = load_word_counts(training_folder)
    merges = 0

    print("BPE: expanding the {} base tokens.".format(len(wordlist)))
    while True:
        pair_counts = count_byte_pairs(word_counts)
        if not pair_counts:
            break

        pair = max(pair_counts, key=pair_counts.get)
        if pair_counts[pair] < MIN_PAIR_FREQUENCY:
            break
        merged_token = "".join(pair)
        if merged_token in wordlist:
            del pair_counts[pair]
            while pair_counts:
                pair = max(pair_counts, key=pair_counts.get)
                if pair_counts[pair] < MIN_PAIR_FREQUENCY:
                    pair_counts = {}
                    break
                merged_token = "".join(pair)
                if merged_token not in wordlist:
                    break
                del pair_counts[pair]
            if not pair_counts:
                break

        wordlist.append(merged_token)
        word_counts = merge_pair_in_word_counts(word_counts, pair)
        merges += 1
        if merges % PROGRESS_INTERVAL == 0:
            save_wordlist_to_csv(wordlist, wordlist_filename)
            print(
                "BPE progress: {} merges; {} vocabulary tokens (pair frequency {}).".format(
                    merges, len(wordlist), pair_counts.get(pair, 0)
                )
            )

    save_wordlist_to_csv(wordlist, wordlist_filename)
    print(
        "BPE complete: {} merges; final vocabulary has {} tokens.".format(
            merges, len(wordlist)
        )
    )
    return wordlist


def main(training_folder=None, wordlist_filename=None):
    if training_folder is None:
        training_folder = input("Training data folder path: ").strip()
    if wordlist_filename is None:
        wordlist_filename = input("Workspace wordlist.csv path: ").strip()
    expand_wordlist(training_folder, wordlist_filename)


if __name__ == "__main__":
    main()
