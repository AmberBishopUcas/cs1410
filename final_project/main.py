import os
from math import isfinite

from byte_pair_encoding import expand_wordlist
from csv_handling import csv_to_list, save_wordlist_to_csv
from nural_net_handling import (
    build_network,
    create_weight_matricies,
    load_network_from_file,
    load_weights_from_file,
    save_network_to_file,
    save_weights_to_file,
)
from training import (
    INPUT_CONTEXT_SIZE,
    files_to_dict,
    load_files_as_list,
    training,
)


PROJECT_FOLDER = os.path.dirname(os.path.abspath(__file__))
DEFAULT_NETWORKS_FOLDER = os.path.join(PROJECT_FOLDER, "networks")
NETWORK_FILENAME = "network.txt"
WEIGHTS_FILENAME = "weights.txt"
WORDLIST_FILENAME = "wordlist.csv"
BASE_WORDLIST_FILENAME = os.path.join(PROJECT_FOLDER, "base_wordlist.csv")
TRAINING_FOLDER_NAME = "training_data"
DEFAULT_HIDDEN_SIZE = 16
DEFAULT_HIDDEN_LAYER_COUNT = 1
DEFAULT_LEARNING_RATE = 0.01


def menu_select(*args):
    if len(args) < 2:
        raise ValueError("A menu needs a title and at least one option.")

    while True:
        print(f"\n{args[0]}:")
        items = []

        for i in range(len(args) - 1):
            items.append(i + 1)
            print(f"({i + 1}) {args[i + 1]}")

        try:
            menu_input = int(input("Please type the number corresponding to your selection: "))
        except ValueError:
            print("\nPlease only enter a whole number.")
            continue

        if menu_input not in items:
            print(f"\nPlease only type numbers 1 - {len(args) - 1}.")
        else:
            return menu_input


def _ask_hidden_layer_count():
    while True:
        answer = input(
            "Number of hidden layers [{}]: ".format(DEFAULT_HIDDEN_LAYER_COUNT)
        ).strip()
        if not answer:
            return DEFAULT_HIDDEN_LAYER_COUNT
        try:
            layer_count = int(answer)
        except ValueError:
            print("Please enter a whole number.")
            continue
        if layer_count < 1:
            print("The network must have at least one hidden layer.")
            continue
        return layer_count


def _ask_hidden_size():
    while True:
        answer = input(
            "Neurons in each hidden layer [{}]: ".format(DEFAULT_HIDDEN_SIZE)
        ).strip()
        if not answer:
            return DEFAULT_HIDDEN_SIZE
        try:
            hidden_size = int(answer)
        except ValueError:
            print("Please enter a whole number.")
            continue
        if hidden_size < 1:
            print("Each hidden layer must have at least one neuron.")
            continue
        return hidden_size


def _ask_learning_rate():
    while True:
        answer = input(
            "Learning rate [{}]: ".format(DEFAULT_LEARNING_RATE)
        ).strip()
        if not answer:
            return DEFAULT_LEARNING_RATE
        try:
            learning_rate = float(answer)
        except ValueError:
            print("Please enter a number.")
            continue
        if not isfinite(learning_rate) or learning_rate <= 0:
            print("The learning rate must be a finite number greater than zero.")
            continue
        return learning_rate


def _workspace_paths(folder):
    return {
        "network": os.path.join(folder, NETWORK_FILENAME),
        "weights": os.path.join(folder, WEIGHTS_FILENAME),
        "wordlist": os.path.join(folder, WORDLIST_FILENAME),
        "training": os.path.join(folder, TRAINING_FOLDER_NAME),
    }


def _save_workspace(network, weights, paths):
    save_network_to_file(network, paths["network"])
    save_weights_to_file(weights, paths["weights"])


def _validate_workspace(network, weights, vocabulary):
    if len(network) < 2:
        raise ValueError("The saved network needs input and output layers.")
    if any(layer_index not in network for layer_index in range(len(network))):
        raise ValueError("Saved network layers must be numbered from zero.")
    if any(layer_index not in weights for layer_index in range(len(weights))):
        raise ValueError("Saved weight matrices must be numbered from zero.")
    if len(network[0]) != INPUT_CONTEXT_SIZE:
        raise ValueError(
            "The saved network must have {} input neurons.".format(
                INPUT_CONTEXT_SIZE
            )
        )
    if len(network[len(network) - 1]) != len(vocabulary):
        raise ValueError(
            "The output layer must have one neuron per wordlist.csv entry."
        )
    if len(weights) != len(network) - 1:
        raise ValueError("The saved network and weights have different layer counts.")

    for layer_index in range(len(weights)):
        if len(weights[layer_index]) != len(network[layer_index]):
            raise ValueError("A saved weight matrix has an incorrect row count.")
        for row in weights[layer_index]:
            if len(row) != len(network[layer_index + 1]):
                raise ValueError("A saved weight matrix has an incorrect column count.")


def _create_workspace(networks_folder):
    while True:
        name = input("Name for the new network folder (or press Enter to cancel): ").strip()
        if not name:
            return None
        if (
            name in (".", "..")
            or os.path.basename(name) != name
            or any(character in name for character in '<>:"/\\|?*')
        ):
            print("Enter a folder name, not a path.")
            continue

        folder = os.path.join(networks_folder, name)
        if os.path.exists(folder):
            print("A folder with that name already exists.")
            continue
        break

    os.makedirs(folder)
    paths = _workspace_paths(folder)
    os.makedirs(paths["training"])

    print("\nCreated network folder:")
    print(folder)
    return folder


def _build_vocabulary(training_files):
    vocabulary = csv_to_list(BASE_WORDLIST_FILENAME)
    if not vocabulary:
        raise ValueError("The project base_wordlist.csv is empty or missing.")

    known_tokens = set(vocabulary)
    characters = set()
    contains_text = False
    for text in training_files:
        for character in text:
            if not character.isspace():
                contains_text = True
                if character not in known_tokens:
                    characters.add(character)
    if not contains_text:
        raise ValueError("The training files do not contain any text.")
    vocabulary.extend(sorted(characters))
    return vocabulary


def _initialize_workspace(folder, training_files):
    paths = _workspace_paths(folder)
    print("\nStep 1 of 3: creating the workspace wordlist.csv.")
    vocabulary = _build_vocabulary(training_files)
    save_wordlist_to_csv(vocabulary, paths["wordlist"])
    print(
        "Created the base vocabulary with {} tokens.".format(len(vocabulary))
    )
    print("Expanding the vocabulary with byte-pair encoding (BPE)...")
    vocabulary = expand_wordlist(paths["training"], paths["wordlist"])
    print("Workspace vocabulary is ready: {} tokens.".format(len(vocabulary)))

    print("\nStep 2 of 3: creating the neural network.")
    hidden_layer_count = _ask_hidden_layer_count()
    hidden_size = _ask_hidden_size()
    print(
        "Creating network layers: {} input, {} hidden layer(s) with {} neuron(s) each, {} output.".format(
            INPUT_CONTEXT_SIZE,
            hidden_layer_count,
            hidden_size,
            len(vocabulary),
        )
    )
    layer_sizes = (
        [INPUT_CONTEXT_SIZE]
        + [hidden_size] * hidden_layer_count
        + [len(vocabulary)]
    )
    network = build_network(layer_sizes)
    print("Initializing network weights...")
    weights = create_weight_matricies(network)
    print("Saving the new network and initial weights...")
    _save_workspace(network, weights, paths)
    print("Network structure and weights are ready.")
    return network, weights


def _load_workspace(folder):
    paths = _workspace_paths(folder)
    os.makedirs(paths["training"], exist_ok=True)
    vocabulary = csv_to_list(paths["wordlist"])
    if not vocabulary:
        raise ValueError("The network's wordlist.csv is empty.")
    network = load_network_from_file(paths["network"])
    weights = load_weights_from_file(paths["weights"])
    _validate_workspace(network, weights, vocabulary)
    return network, weights, paths


def _train_workspace(folder):
    try:
        paths = _workspace_paths(folder)
        os.makedirs(paths["training"], exist_ok=True)
        print("\nSelected network folder:")
        print(folder)
        print("\nAdd .txt training files to this folder if needed:")
        print(paths["training"])
        input("Press Enter when the folder is ready.")

        print("Loading training text files...")
        training_files = load_files_as_list(paths["training"])
        if not training_files:
            print("No .txt training files were found.")
            return

        print("Found {} training text file(s).".format(len(training_files)))
        network_exists = os.path.isfile(paths["network"])
        weights_exist = os.path.isfile(paths["weights"])
        if network_exists or weights_exist:
            if not network_exists or not weights_exist:
                raise ValueError("This workspace has an incomplete saved network.")
            print("Loading the existing workspace wordlist and network...")
            network, weights, paths = _load_workspace(folder)
        else:
            network, weights = _initialize_workspace(folder, training_files)
        print("\nPreparing training examples from the text files...")
        training_data = files_to_dict(training_files, paths["wordlist"])
    except (OSError, ValueError) as error:
        print("\nCould not load this network or its training data: {}".format(error))
        return

    if not training_data:
        print("No training examples were found in the .txt files.")
        return

    print("Training examples found: {}".format(len(training_data)))
    if menu_select("Confirm training", "Start one training pass", "Cancel") != 1:
        return

    learning_rate = _ask_learning_rate()
    print("\nStep 3 of 3: training the network.")
    try:
        network, weights = training(
            training_data,
            learning_rate,
            network,
            weights,
            paths["wordlist"],
        )
        print("Saving the trained network and weights...")
        _save_workspace(network, weights, paths)
    except (OSError, ValueError) as error:
        print("\nTraining could not be completed: {}".format(error))
        return

    print("Training finished. The network and weights were saved.")


def main(networks_folder=None):
    if networks_folder is None:
        networks_folder = DEFAULT_NETWORKS_FOLDER
    networks_folder = os.path.abspath(networks_folder)
    os.makedirs(networks_folder, exist_ok=True)

    while True:
        network_folders = sorted(
            name
            for name in os.listdir(networks_folder)
            if os.path.isdir(os.path.join(networks_folder, name))
        )
        options = ["Create a new network"]
        options.extend("Open {}".format(name) for name in network_folders)
        options.append("Exit")

        choice = menu_select("Select a network folder", *options)
        if choice == len(options):
            return
        if choice == 1:
            folder = _create_workspace(networks_folder)
            if folder is None:
                continue
        else:
            folder = os.path.join(networks_folder, network_folders[choice - 2])

        _train_workspace(folder)


if __name__ == "__main__":
    main()
