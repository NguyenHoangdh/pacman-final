from game import Directions, Agent
from util import manhattanDistance
import random

class ReflexAgent(Agent):
    """
    Reflex Agent đánh giá từng nước đi kế tiếp và chọn hành động tốt nhất.
    """

    def getAction(self, gameState):
        legalMoves = gameState.getLegalActions()  # Các hành động có thể đi

        # Tính điểm cho từng lựa chọn
        scores = [self.evaluationFunction(gameState, action) for action in legalMoves]

        # Chọn hành động điểm cao nhất
        bestScore = max(scores)
        bestMoves = [a for a, s in zip(legalMoves, scores) if s == bestScore]

        return random.choice(bestMoves)

    def evaluationFunction(self, currentGameState, action):
        successor = currentGameState.generatePacmanSuccessor(action)
        pos = successor.getPacmanPosition()
        foodList = successor.getFood().asList()
        ghostPos = successor.getGhostPositions()

        score = successor.getScore()

        # ❗ Tránh ghost nếu quá gần
        for g in ghostPos:
            if manhattanDistance(pos, g) < 2:
                return -999999

        # ✔ Ưu tiên thức ăn gần
        if foodList:
            distToFood = min(manhattanDistance(pos, food) for food in foodList)
            score += 10 / (distToFood + 1)

        return score
###########################################################
# 2.5 – Minimax Agent
###########################################################

from util import lookup

class MultiAgentSearchAgent(Agent):
    def __init__(self, evalFn='scoreEvaluationFunction', depth='2'):
        self.index = 0
        self.depth = int(depth)
        self.evaluationFunction = lookup(evalFn, globals())

def scoreEvaluationFunction(state):
    return state.getScore()


class MinimaxAgent(MultiAgentSearchAgent):

    def getAction(self, gameState):

        def minimax(state, depth, agentIndex):
            if depth == self.depth or state.isWin() or state.isLose():
                return self.evaluationFunction(state)

            numAgents = state.getNumAgents()

            # Pacman = MAX
            if agentIndex == 0:
                best = float('-inf')
                for action in state.getLegalActions(agentIndex):
                    value = minimax(state.generateSuccessor(agentIndex, action), depth, 1)
                    best = max(best, value)
                return best

            # Ghost = MIN
            else:
                best = float('inf')
                nextAgent = agentIndex + 1
                nextDepth = depth

                if nextAgent == numAgents:
                    nextAgent = 0
                    nextDepth += 1

                for action in state.getLegalActions(agentIndex):
                    value = minimax(state.generateSuccessor(agentIndex, action), nextDepth, nextAgent)
                    best = min(best, value)
                return best

        # Chọn action tốt nhất từ node gốc
        bestMove = None
        bestScore = float('-inf')

        for action in gameState.getLegalActions(0):
            score = minimax(gameState.generateSuccessor(0, action), 0, 1)
            if score > bestScore:
                bestScore = score
                bestMove = action

        return bestMove
###########################################################
# 2.6 – Alpha-Beta Pruning
###########################################################

class AlphaBetaAgent(MultiAgentSearchAgent):

    def getAction(self, gameState):

        def alphabeta(state, depth, agentIndex, alpha, beta):
            if depth == self.depth or state.isWin() or state.isLose():
                return self.evaluationFunction(state)

            numAgents = state.getNumAgents()

            # PACMAN (MAX)
            if agentIndex == 0:
                value = float('-inf')
                for action in state.getLegalActions(agentIndex):
                    result = alphabeta(state.generateSuccessor(agentIndex, action),
                                       depth, 1, alpha, beta)
                    value = max(value, result)
                    alpha = max(alpha, value)
                    if beta <= alpha:    # CẮT NHÁNH
                        break
                return value

            # GHOST (MIN)
            else:
                value = float('inf')
                nextAgent = agentIndex + 1
                nextDepth = depth

                if nextAgent == numAgents:
                    nextAgent = 0
                    nextDepth += 1

                for action in state.getLegalActions(agentIndex):
                    result = alphabeta(state.generateSuccessor(agentIndex, action),
                                       nextDepth, nextAgent, alpha, beta)
                    value = min(value, result)
                    beta = min(beta, value)
                    if beta <= alpha:    # CẮT NHÁNH
                        break

                return value

        # CHỌN MOVE TỐT NHẤT
        bestScore = float('-inf')
        bestAction = None
        alpha = float('-inf')
        beta = float('inf')

        for action in gameState.getLegalActions(0):
            score = alphabeta(gameState.generateSuccessor(0, action), 0, 1, alpha, beta)
            if score > bestScore:
                bestScore = score
                bestAction = action
            alpha = max(alpha, bestScore)

        return bestAction
###########################################################
# 2.7 – Expectimax Agent
###########################################################

class ExpectimaxAgent(MultiAgentSearchAgent):

    def getAction(self, gameState):

        def expectimax(state, depth, agent):

            if depth == self.depth or state.isWin() or state.isLose():
                return self.evaluationFunction(state)

            numAgents = state.getNumAgents()
            nextAgent = (agent + 1) % numAgents
            nextDepth = depth + 1 if nextAgent == 0 else depth

            actions = state.getLegalActions(agent)
            if not actions:
                return self.evaluationFunction(state)

            # PACMAN → MAX
            if agent == 0:
                return max(expectimax(state.generateSuccessor(agent, a), nextDepth, nextAgent)
                           for a in actions)

            # GHOST → EXPECTATION (random)
            else:
                prob = 1.0 / len(actions)
                return sum(prob * expectimax(state.generateSuccessor(agent, a), nextDepth, nextAgent)
                           for a in actions)

        # CHỌN ACTION TỐI ƯU
        bestAction = None
        bestScore = float('-inf')

        for action in gameState.getLegalActions(0):
            score = expectimax(gameState.generateSuccessor(0, action), 0, 1)
            if score > bestScore:
                bestScore = score
                bestAction = action

        return bestAction
###########################################################
# 2.7 – Better Evaluation Function
###########################################################

def betterEvaluationFunction(state):

    pos = state.getPacmanPosition()
    food = state.getFood().asList()
    ghosts = state.getGhostStates()
    capsules = state.getCapsules()
    score = state.getScore()

    # Win - Lose ưu tiên tuyệt đối
    if state.isWin():  
        return float('inf')
    if state.isLose():
        return -float('inf')

    foodScore = 0
    if food:
        closest = min(manhattanDistance(pos, f) for f in food)
        foodScore += 10 / (closest + 1)

    capsuleScore = 0
    if capsules:
        closest = min(manhattanDistance(pos, c) for c in capsules)
        capsuleScore += 15 / (closest + 1)

    ghostPenalty = 0
    ghostReward = 0

    for g in ghosts:
        d = manhattanDistance(pos, g.getPosition())
        if g.scaredTimer > 0:      # rượt ghost nếu nó sợ
            ghostReward += 5 / (d + 1)
        else:                      # tránh ghost khi không sợ
            if d < 2:
                ghostPenalty -= 500
            else:
                ghostPenalty -= 2 / (d + 0.5)

    return score + foodScore + capsuleScore + ghostReward + ghostPenalty
