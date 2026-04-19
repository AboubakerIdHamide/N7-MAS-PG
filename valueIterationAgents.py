# valueIterationAgents.py
# -----------------------
# Licensing Information:  You are free to use or extend these projects for
# educational purposes provided that (1) you do not distribute or publish
# solutions, (2) you retain this notice, and (3) you provide clear
# attribution to UC Berkeley, including a link to http://ai.berkeley.edu.
#
# Attribution Information: The Pacman AI projects were developed at UC Berkeley.

import util


class ValueIterationAgent:
    """
    A ValueIterationAgent takes a Markov decision process
    on initialization and runs value iteration for a
    specified number of iterations.
    """

    def __init__(self, mdp, discount=0.9, iterations=100):
        """
        Args:
            mdp: The MDP to solve
            discount: discount factor (gamma)
            iterations: number of iterations to run
        """
        self.mdp = mdp
        self.discount = discount
        self.iterations = iterations
        self.values = util.Counter()

        # Run value iteration
        for i in range(iterations):
            newValues = util.Counter()
            for state in mdp.getStates():
                if mdp.isTerminal(state):
                    newValues[state] = 0
                else:
                    actions = mdp.getPossibleActions(state)
                    if len(actions) > 0:
                        newValues[state] = max([self.computeQValueFromValues(state, a) for a in actions])
            self.values = newValues

    def getValue(self, state):
        """
        Return the value of the state.
        """
        return self.values[state]

    def computeQValueFromValues(self, state, action):
        """
        Compute the Q-value of action in state from the value function.
        """
        qValue = 0
        for nextState, prob in self.mdp.getTransitionStatesAndProbs(state, action):
            reward = self.mdp.getReward(state, action, nextState)
            qValue += prob * (reward + self.discount * self.values[nextState])
        return qValue

    def computeActionFromValues(self, state):
        """
        Returns the best action according to the value function.
        """
        if self.mdp.isTerminal(state):
            return None
        actions = self.mdp.getPossibleActions(state)
        if len(actions) == 0:
            return None

        bestAction = None
        bestValue = float('-inf')
        for action in actions:
            qValue = self.computeQValueFromValues(state, action)
            if qValue > bestValue:
                bestValue = qValue
                bestAction = action
        return bestAction

    def getPolicy(self, state):
        return self.computeActionFromValues(state)

    def getAction(self, state):
        return self.computeActionFromValues(state)

    def getQValue(self, state, action):
        return self.computeQValueFromValues(state, action)
