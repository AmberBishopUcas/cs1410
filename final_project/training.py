#this file is used to store the functions that are used to train the model back propogation has 
# already been created in back_propogation.py, this file will combine those functions to create a 
# training function that will be used to train the model

#how will i do training? (idea refinment)
#for training i will first make training "pairs" by creating a list of input and output pairs. 
# i will do this by going into the concise_llm_prompt_response.txt file and then taking each prompt, 
# and pairing it with its respective output. this will be stored in a dictionary. the prompt will be 
# the key, and the response will be the value. the response will be a the list of (expected output) 
# that we will use to train the network. first the input will be tokenised and put into the inputs of 
# the network. then the networks output will be calculated. it will be calculated token by token. 
# after the first token is calculated, the error will be calculated and the weights will be adjusted.
#  then the next token will be calculated, and the error will be calculated and the weights will be 
# adjusted. this will continue until all tokens have been calculated. then the next prompt will be 
# used to train the network. this will continue until all prompts have been used to train the network.

#For start/end files, the first 25% of each story is used as the prompt and the rest as the response.
#The prompt stays in its own 500-token input area. Previous response tokens use a separate rolling
#2000-token area, so new response tokens never replace the prompt.

import os
from csv_handling import csv_to_list
from token_handling import sentence_to_tokens, sentence_to_chunks
from nural_net_handling import calculate_network
from back_propogation import find_layers_errors, nudge_layer

wrdlst_filename = os.path.join(os.path.dirname(__file__), "wordlist.csv")
training_folder = os.path.join(os.path.dirname(__file__), "training_data")
PROMPT_CONTEXT_SIZE = 500
OUTPUT_CONTEXT_SIZE = 2000
INPUT_CONTEXT_SIZE = PROMPT_CONTEXT_SIZE + OUTPUT_CONTEXT_SIZE


def load_files_as_list(folder):
    files = []
    for filename in os.listdir(folder):
        if filename.lower().endswith(".txt") and filename.upper() != "README.TXT":
            file_path = os.path.join(folder, filename)
            with open(file_path, "r", encoding="utf-8") as file:
                files.append(file.read())
    return files


def type_file(file):
    upper_file = file.upper()
    if "<RESPONSE>" in upper_file and "<PROMPT>" in upper_file:
        return "PR"
    elif "<START>" in upper_file and "<END>" in upper_file:
        return "SE"
    else:
        return "A_SE"

# file_to_dict walks through the text line by line and collects the prompt and response.
# It stores each prompt as a key and its matching response as the value in a dictionary.

def pr_to_dict(file):
    data = {}
    prompt = ""
    response = ""
    current_part = ""
    lines = file.splitlines()

    for line in lines:
        line = line.strip()
        marker = line.upper()

        # When we hit a prompt marker, we switch into "prompt" mode.
        # If we are already in prompt mode, we finish that prompt and reset the flag.
        if marker == "<PROMPT>":
            if current_part == "prompt":
                current_part = ""
            else:
                current_part = "prompt"
        # Same idea for responses: once we get a response block, we save the prompt/response pair.
        elif marker == "<RESPONSE>":
            if current_part == "response":
                data[prompt.strip()] = response.strip()
                prompt = ""
                response = ""
                current_part = ""
            else:
                current_part = "response"
        elif current_part == "prompt":
            prompt += line + " "
        elif current_part == "response":
            response += line + " "
    return data

#Se to file is similar to PR to file in that it will make it so the first 25% of tokens are treated as the "prompt" and the rest as the "response".

def _split_text_into_pair(text, wordlist_path=None):
    chunks = sentence_to_chunks(text, wordlist_path)
    if len(chunks) < 2:
        return None, None

    prompt_size = max(1, int(len(chunks) * 0.25))
    prompt = "".join(chunks[:prompt_size]).strip()
    response = "".join(chunks[prompt_size:]).strip()
    if not prompt or not response:
        return None, None
    return prompt, response


def se_to_dict(file, wordlist_path=None):
    data = {}
    story_lines = []
    in_story = False

    for line in file.splitlines():
        marker = line.strip().upper()
        if marker == "<START>":
            story_lines = []
            in_story = True
        elif marker == "<END>":
            if in_story:
                prompt, response = _split_text_into_pair(
                    " ".join(story_lines), wordlist_path
                )
                if prompt is not None:
                    data[prompt] = response
            story_lines = []
            in_story = False
        elif in_story:
            story_lines.append(line)
    return data


# A_SE to file is a fallback for files that do not match the PR or SE formats, it is treated the same as the SE format, meaning the first 25% of tokens are considered the "prompt" and the rest as the "response".

def a_se_to_dict(file, wordlist_path=None):
    data = {}
    prompt, response = _split_text_into_pair(file, wordlist_path)
    if prompt is not None:
        data[prompt] = response
    return data


def file_to_dict(file, wordlist_path=None):

    if type_file(file) == "PR":

        return pr_to_dict(file)

    elif type_file(file) == "SE":

        return se_to_dict(file, wordlist_path)

    elif type_file(file) == "A_SE":
        return a_se_to_dict(file, wordlist_path)


def files_to_dict(files, wordlist_path=None):

    all_dicts =  []

    for file in files:
        all_dicts.append(file_to_dict(file, wordlist_path))

    combined_dict = {}
    for file_dict in all_dicts:
        combined_dict = combined_dict | file_dict

    return combined_dict


def load_training_data(folder=None, wordlist_path=None):
    """Load and combine all supported text files from the training folder."""
    if folder is None:
        folder = training_folder
    if wordlist_path is None:
        wordlist_path = wrdlst_filename
    return files_to_dict(load_files_as_list(folder), wordlist_path)


def build_network_input(prompt_tokens, output_tokens, vocabulary_size=None):
    """Build the fixed input with protected prompt slots and rolling output history."""
    if vocabulary_size is None:
        if not os.path.isfile(wrdlst_filename):
            raise ValueError("Pass the workspace vocabulary size when building network input.")
        vocabulary_size = len(csv_to_list(wrdlst_filename))
    if vocabulary_size <= 0:
        raise ValueError("The vocabulary is empty.")

    prompt = prompt_tokens[-PROMPT_CONTEXT_SIZE:]
    output = output_tokens[-OUTPUT_CONTEXT_SIZE:]
    input_values = [token / vocabulary_size for token in prompt]
    input_values.extend([0] * (PROMPT_CONTEXT_SIZE - len(prompt)))
    input_values.extend(token / vocabulary_size for token in output)
    input_values.extend([0] * (OUTPUT_CONTEXT_SIZE - len(output)))
    return input_values


def training(training_data, learning_rate, network, weights, wordlist_path=None):
    """Train one next-token prediction at a time using teacher-forced context."""
    if wordlist_path is None:
        wordlist_path = wrdlst_filename
    vocabulary = csv_to_list(wordlist_path)
    if not vocabulary:
        raise ValueError("The vocabulary is empty.")
    if len(network) < 2:
        raise ValueError("The network must have an input layer and an output layer.")
    if len(network[0]) != INPUT_CONTEXT_SIZE:
        raise ValueError(
            "The input layer must have {} neurons ({} prompt + {} output context).".format(
                INPUT_CONTEXT_SIZE, PROMPT_CONTEXT_SIZE, OUTPUT_CONTEXT_SIZE
            )
        )
    if len(network[len(network) - 1]) != len(vocabulary):
        raise ValueError(
            "The output layer must have one neuron per wordlist.csv token ({}).".format(
                len(vocabulary)
            )
        )
    if "<END>" not in vocabulary:
        raise ValueError("The vocabulary must contain an <END> token.")

    end_token = vocabulary.index("<END>") + 1
    print(
        "Preparing {} example(s) for one training pass...".format(
            len(training_data)
        )
    )
    encoded_examples = []
    total_updates = 0
    encoding_interval = max(1, (len(training_data) + 19) // 20)
    for example_index, (prompt_text, response_text) in enumerate(
        training_data.items(), start=1
    ):
        prompt_tokens = sentence_to_tokens(prompt_text, wordlist_path)
        response_tokens = sentence_to_tokens(response_text, wordlist_path)
        response_tokens.append(end_token)
        encoded_examples.append((prompt_tokens, response_tokens))
        total_updates += len(response_tokens)
        if (
            example_index == 1
            or example_index % encoding_interval == 0
            or example_index == len(training_data)
        ):
            print(
                "Training setup progress: encoded {}/{} example(s).".format(
                    example_index, len(training_data)
                )
            )

    if total_updates == 0:
        print("There are no next-token updates to train.")
        return network, weights

    print(
        "Training started: {} next-token updates across {} example(s).".format(
            total_updates, len(encoded_examples)
        )
    )
    progress_interval = max(1, (total_updates + 19) // 20)
    completed_updates = 0
    for prompt_tokens, response_tokens in encoded_examples:
        output_context = []

        for expected_token in response_tokens:
            network_input = build_network_input(
                prompt_tokens, output_context, len(vocabulary)
            )
            network_after_forward, _ = calculate_network(
                network, weights, network_input
            )
            errors = find_layers_errors(
                network_after_forward, weights, expected_token - 1
            )
            network, weights = nudge_layer(
                network_after_forward, weights, learning_rate, errors
            )

            output_context.append(expected_token)
            if len(output_context) > OUTPUT_CONTEXT_SIZE:
                output_context = output_context[-OUTPUT_CONTEXT_SIZE:]
            completed_updates += 1
            if (
                completed_updates == 1
                or completed_updates % progress_interval == 0
                or completed_updates == total_updates
            ):
                percentage = completed_updates * 100 // total_updates
                print(
                    "Training progress: {}/{} updates ({}%).".format(
                        completed_updates, total_updates, percentage
                    )
                )
    print("Training pass complete.")
    return network, weights