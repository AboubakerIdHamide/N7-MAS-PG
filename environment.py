# environment.py
# --------------
# Licensing Information:  You are free to use or extend these projects for
# educational purposes provided that (1) you do not distribute or publish
# solutions, (2) you retain this notice, and (3) you provide clear
# attribution to UC Berkeley, including a link to http://ai.berkeley.edu.
#
# Attribution Information: The Pacman AI projects were developed at UC Berkeley.

class Environment:
    """
    Abstract class: an Environment has a current state and
    allows an agent to take actions and observe the resulting
    reward and next state.
    """

    def getCurrentState(self):
        """
        Returns the current state of environment.
        """
        raise NotImplementedError()

    def getPossibleActions(self, state):
        """
        Returns possible actions the agent can take in the given state.
        Can return the empty list if we are in a terminal state.
        """
        raise NotImplementedError()

    def doAction(self, action):
        """
        Performs the given action in the current environment state and
        updates the environment.

        Returns a (reward, nextState) pair
        """
        raise NotImplementedError()

    def reset(self):
        """
        Resets the current state to the start state
        """
        raise NotImplementedError()

    def isTerminal(self):
        """
        Has the environment reached a terminal state?
        """
        state = self.getCurrentState()
        actions = self.getPossibleActions(state)
        return len(actions) == 0
