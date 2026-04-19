# textGridworldDisplay.py
# -----------------------
# Licensing Information:  You are free to use or extend these projects for
# educational purposes provided that (1) you do not distribute or publish
# solutions, (2) you retain this notice, and (3) you provide clear
# attribution to UC Berkeley, including a link to http://ai.berkeley.edu.
#
# Attribution Information: The Pacman AI projects were developed at UC Berkeley.

import util


class TextGridworldDisplay:
    def __init__(self, gridworld):
        self.gridworld = gridworld

    def start(self):
        pass

    def pause(self):
        pass

    def displayValues(self, agent, currentState=None, message='Values'):
        """
        Display the values of the agent
        """
        grid = self.gridworld.grid
        print(message)
        for y in range(grid.height - 1, -1, -1):
            for x in range(grid.width):
                state = (x, y)
                if grid[x][y] == '#':
                    print('%8s' % '#', end='')
                elif self.gridworld.isTerminal((x, y)):
                    print('%8s' % '.', end='')
                else:
                    val = agent.getValue(state)
                    print('%8.2f' % val, end='')
            print()
        print()

    def displayNullValues(self, currentState=None, message=''):
        """
        Display empty grid
        """
        grid = self.gridworld.grid
        print(message)
        for y in range(grid.height - 1, -1, -1):
            for x in range(grid.width):
                if grid[x][y] == '#':
                    print('%8s' % '#', end='')
                else:
                    print('%8s' % ' ', end='')
            print()
        print()

    def displayQValues(self, agent, currentState=None, message='Q-Values'):
        """
        Display Q-values for each state-action pair
        """
        grid = self.gridworld.grid
        print(message)
        for y in range(grid.height - 1, -1, -1):
            for x in range(grid.width):
                state = (x, y)
                if grid[x][y] == '#':
                    print('%8s' % '#', end='')
                elif self.gridworld.isTerminal((x, y)):
                    print('%8s' % '.', end='')
                else:
                    actions = self.gridworld.getPossibleActions(state)
                    if len(actions) == 0:
                        print('%8.2f' % 0.0, end='')
                    else:
                        val = max([agent.getQValue(state, a) for a in actions])
                        print('%8.2f' % val, end='')
            print()
        print()
