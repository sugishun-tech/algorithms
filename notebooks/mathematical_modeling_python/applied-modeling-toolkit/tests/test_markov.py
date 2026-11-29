import numpy as np

from applied_modeling.stochastic import ContinuousTimeMarkovChain, MarkovChain


def test_markov_chain_stationary_and_ergodic():
    chain = MarkovChain([[0.8, 0.2], [0.1, 0.9]], state_names=["dry", "wet"])
    stationary = chain.stationary_distribution()
    assert np.allclose(stationary, [1 / 3, 2 / 3])
    assert chain.is_irreducible()
    assert chain.period() == 1
    assert chain.is_ergodic()
    assert np.allclose(chain.evolve([1, 0], 100), stationary, atol=1e-8)


def test_periodic_chain():
    chain = MarkovChain([[0, 1], [1, 0]])
    assert chain.is_irreducible()
    assert chain.period() == 2
    assert not chain.is_ergodic()


def test_absorption_hitting_and_first_passage():
    chain = MarkovChain(
        [[0.5, 0.5, 0], [0, 0.5, 0.5], [0, 0, 1]],
        state_names=["0", "1", "done"],
    )
    analysis = chain.absorption_analysis()
    assert np.allclose(analysis.absorption_probabilities, 1)
    assert np.allclose(analysis.expected_steps, [4, 2])
    hit = chain.hitting_probabilities([2])
    assert np.allclose(hit, 1)
    first = chain.mean_first_passage_times([2])
    assert np.allclose(first, [4, 2, 0])


def test_markov_simulation():
    chain = MarkovChain([[0.7, 0.3], [0.4, 0.6]])
    path = chain.simulate(0, steps=20, seed=4)
    assert path.states.shape == (21,)
    assert set(path.states) <= {0, 1}


def test_continuous_time_markov_chain():
    q = [[-2, 2], [1, -1]]
    chain = ContinuousTimeMarkovChain(q, state_names=["up", "down"])
    stationary = chain.stationary_distribution()
    assert np.allclose(stationary, [1 / 3, 2 / 3])
    transition = chain.transition(100)
    assert np.allclose(transition[0], stationary, atol=1e-8)
    path = chain.simulate(0, 10, seed=5)
    assert path.times[0] == 0
    assert path.times[-1] == 10
