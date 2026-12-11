# Backpropagation for the network format used in nural_net_handling.py.
# A neuron is [activation, bias], and weights[layer][source][destination].
from math import exp


def _check_network_and_weights(network, weights):
    """Check that the layers and connecting weight matrices match."""
    if not network:
        raise ValueError("The network must have at least one layer.")

    layer_count = len(network)
    if len(weights) != layer_count - 1:
        raise ValueError("There must be one weight matrix between each pair of layers.")

    for layer_index in range(layer_count):
        if layer_index not in network or not network[layer_index]:
            raise ValueError("Network layers must be non-empty and numbered from zero.")
        for neuron in network[layer_index]:
            if len(neuron) < 2:
                raise ValueError("Each neuron must contain an activation and a bias.")

    for layer_index in range(layer_count - 1):
        if layer_index not in weights:
            raise ValueError("Weight matrices must be numbered from zero.")
        matrix = weights[layer_index]
        if len(matrix) != len(network[layer_index]):
            raise ValueError("A weight matrix must have one row per source neuron.")
        for row in matrix:
            if len(row) != len(network[layer_index + 1]):
                raise ValueError("A weight matrix must have one column per destination neuron.")


def get_g(network):
    """Return the ReLU derivative mask for each layer's current activations."""
    derivatives = {}
    for layer_index in range(len(network)):
        derivatives[layer_index] = []
        for neuron in network[layer_index]:
            derivatives[layer_index].append([1 if neuron[0] > 0 else 0])
    return derivatives


def _softmax(network):
    """Convert the final layer's activations into stable probabilities."""
    output_layer = network[len(network) - 1]
    largest_value = max(neuron[0] for neuron in output_layer)
    exponentials = [exp(neuron[0] - largest_value) for neuron in output_layer]
    total = sum(exponentials)
    return [value / total for value in exponentials]


def get_output_error(network, expected_token):
    """Return output-layer deltas for softmax cross-entropy."""
    probabilities = _softmax(network)
    if not isinstance(expected_token, int) or expected_token < 0:
        raise ValueError("The expected token must be a valid output index.")
    if expected_token >= len(probabilities):
        raise ValueError("The expected token is outside the output layer.")

    error = []
    for neuron_index in range(len(probabilities)):
        target = 1 if neuron_index == expected_token else 0
        error.append([probabilities[neuron_index] - target])
    return error


def find_layers_errors(network, weights, expected_token):
    """Calculate each trainable layer's delta, leaving the input layer unchanged."""
    _check_network_and_weights(network, weights)

    errors = {}
    output_index = len(network) - 1
    errors[output_index] = get_output_error(network, expected_token)
    derivatives = get_g(network)

    for layer_index in range(output_index - 1, 0, -1):
        errors[layer_index] = []
        for source_index in range(len(network[layer_index])):
            weighted_error = 0
            for destination_index in range(len(network[layer_index + 1])):
                weighted_error += (
                    weights[layer_index][source_index][destination_index]
                    * errors[layer_index + 1][destination_index][0]
                )
            errors[layer_index].append([
                weighted_error * derivatives[layer_index][source_index][0]
            ])

    return errors


def nudge_layer(network, weights, learning_rate, error):
    """Return copies of the network and weights updated by one gradient step."""
    _check_network_and_weights(network, weights)
    output_index = len(network) - 1
    for layer_index in range(1, len(network)):
        if layer_index not in error or len(error[layer_index]) != len(network[layer_index]):
            raise ValueError("An error value is required for every neuron in each trainable layer.")

    network_n = {}
    for layer_index in range(len(network)):
        network_n[layer_index] = [neuron[:] for neuron in network[layer_index]]
        if layer_index == 0:
            continue
        for neuron_index in range(len(network[layer_index])):
            delta = error[layer_index][neuron_index][0]
            network_n[layer_index][neuron_index][1] -= learning_rate * delta

    weights_n = {}
    for layer_index in range(output_index):
        weights_n[layer_index] = []
        for source_index in range(len(network[layer_index])):
            updated_row = []
            for destination_index in range(len(network[layer_index + 1])):
                gradient = (
                    network[layer_index][source_index][0]
                    * error[layer_index + 1][destination_index][0]
                )
                updated_row.append(
                    weights[layer_index][source_index][destination_index]
                    - learning_rate * gradient
                )
            weights_n[layer_index].append(updated_row)

    return network_n, weights_n
