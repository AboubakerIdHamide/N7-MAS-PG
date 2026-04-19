# mdp.py
# ------
# Licensing Information:  You are free to use or extend these projects for
# educational purposes provided that (1) you do not distribute or publish
# solutions, (2) you retain this notice, and (3) you provide clear
# attribution to UC Berkeley, including a link to http://ai.berkeley.edu.
#
# Attribution Information: The Pacman AI projects were developed at UC Berkeley.

class MarkovDecisionProcess:
    """
    Defines the interface of a Markov Decision Process
    """

    def getStates(self):
        """
        Return a list of all states in the MDP.
        """
        raise NotImplementedError()

    def getStartState(self):
        """
        Return the start state of the MDP.
        """
        raise NotImplementedError()

    def getPossibleActions(self, state):
        """
        Return list of possible actions from 'state'.
        """
        raise NotImplementedError()

    def getTransitionStatesAndProbs(self, state, action):
        """
        Returns list of (nextState, prob) pairs
        representing the states reachable from 'state' by taking 'action'
        along with their transition probabilities.
        """
        raise NotImplementedError()

    def getReward(self, state, action, nextState):
        """
        Get the reward for the state, action, nextState transition.
        """
        raise NotImplementedError()

    def isTerminal(self, state):
        """
        Returns true if the current state is a terminal state.
        """
        raise NotImplementedError()
