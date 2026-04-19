# graphicsGridworldDisplay.py
# ---------------------------
# Licensing Information:  You are free to use or extend these projects for
# educational purposes provided that (1) you do not distribute or publish
# solutions, (2) you retain this notice, and (3) you provide clear
# attribution to UC Berkeley, including a link to http://ai.berkeley.edu.
#
# Attribution Information: The Pacman AI projects were developed at UC Berkeley.

# Note: This is a simplified text-based fallback when graphics are not available

class GraphicsGridworldDisplay:
    """
    Fallback display when graphics libraries are not available.
    Uses text-based output instead.
    """

    def __init__(self, gridworld, size=120, speed=1.0):
        self.gridworld = gridworld
        self.size = size
        self.speed = speed

    def start(self):
        pass

    def pause(self):
        pass

    def displayValues(self, agent, currentState=None, message='Values'):
        grid = self.gridworld.grid
        print('\n' + message)
        print('-' * (grid.width * 10))
        for y in range(grid.height - 1, -1, -1):
            for x in range(grid.width):
                state = (x, y)
                if grid[x][y] == '#':
                    print('%9s' % '###', end=' ')
                elif state == currentState:
                    val = agent.getValue(state)
                    print('[%6.2f]' % val, end=' ')
                elif self.gridworld.isTerminal((x, y)):
                    print('%9s' % 'EXIT', end=' ')
                else:
                    val = agent.getValue(state)
                    print('%9.2f' % val, end=' ')
            print()
        print()

    def displayNullValues(self, currentState=None, message=''):
        grid = self.gridworld.grid
        if message:
            print('\n' + message)
        for y in range(grid.height - 1, -1, -1):
            for x in range(grid.width):
                state = (x, y)
                if grid[x][y] == '#':
                    print('%9s' % '###', end=' ')
                elif state == currentState:
                    print('[  *   ]', end=' ')
                else:
                    print('%9s' % '.', end=' ')
            print()
        print()

    def displayQValues(self, agent, currentState=None, message='Q-Values'):
        grid = self.gridworld.grid
        print('\n' + message)
        print('-' * (grid.width * 10))
        for y in range(grid.height - 1, -1, -1):
            for x in range(grid.width):
                state = (x, y)
                if grid[x][y] == '#':
                    print('%9s' % '###', end=' ')
                elif state == currentState:
                    actions = self.gridworld.getPossibleActions(state)
                    if len(actions) == 0:
                        print('[%6.2f]' % 0.0, end=' ')
                    else:
                        val = max([agent.getQValue(state, a) for a in actions])
                        print('[%6.2f]' % val, end=' ')
                elif self.gridworld.isTerminal((x, y)):
                    print('%9s' % 'EXIT', end=' ')
                else:
                    actions = self.gridworld.getPossibleActions(state)
                    if len(actions) == 0:
                        print('%9.2f' % 0.0, end=' ')
                    else:
                        val = max([agent.getQValue(state, a) for a in actions])
                        print('%9.2f' % val, end=' ')
            print()
        print()
