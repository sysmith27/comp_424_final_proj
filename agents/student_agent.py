"""Student agent: edit ONLY this file."""
from agents.agent import Agent
from store import register_agent
from helpers import (Move, get_valid_moves, execute_move, check_winner,
                     check_endgame, random_move, copy_state, top_view)
from constants import *
import numpy as np
import time

TIME_BUDGET = 1.6 #longest we can think per move


class Timeout(Exception):
    """Raised from deep inside the search when time is up, to unwind back to step()."""
    pass



#play a move that is known to be legal (came from get_valid_moves)
def apply_unchecked(board, reserves, player, move):
    if move.src is None: #play a piece from the store
        reserves[player, move.size] -= 1

    else: #play a piece already on board
        board[move.src[0], move.src[1], move.size] = 0

    #put piece on destination square, in its slot size
    board[move.dest[0], move.dest[1], move.size] = player


@register_agent("student_agent")          # do not change this string
class StudentAgent(Agent):
    def __init__(self):
        """Set up your agent. This runs once per game, before the first move, and must finish
        within INIT_TIME_LIMIT seconds."""
        super().__init__()
        self.name = "StudentAgent"

        #how many times step() has been called
        self.calls = 0

        #memory of past positions that have been searched, if this position is reached again reuse the result
        self.pastPostions = {}

        #time that we have to stop searching
        self.stop = 0.9

        #num of positions visitied in a specific move
        self.numPositions

    def evaluate(self, board, reserves, to_move):
        #TODO
        return 0.0

    

    #play every move a get a list of (move, new_board, new_reserves, and winner)
    def children(self, board, reserves, player1, player2, moves, pastPositions_move):
        output = []
        for m in moves:
            b, r = copy_state(board, reserves)
            apply_unchecked(b, r, player1, m)

            #get the winner given the current board
            winner = check_winner(b, player1)
            output.append(m, b, r, winner)

        #past positions go first and all others get moved back 
        if pastPositions_move is not None:
            output.sort(key=lambda c: 0 if c[0] == pastPositions_move else 1)

        return output

    def minimax(self, board, reserves, player1, player2, depth, alpha, beta, ply):
        self.numPositions += 1 #increase positions visited

        #occasionally check clock and if we are out of time abandon search
        if (self.numPositions & 63) == 0 and time.perf_counter() > self.stop:
            raise Timeout

        #Reach ply cap with no winner

            

    def step(self, board, reserves, player, opponent):
        """Return the Move you want to play.

        Takes: board, reserves - your own copies of the current position.
               player, opponent - your player number (1 or 2) and the other one.
        Agent.step in agents/agent.py explains each argument and the time limit.
        """
        start = time.perf_counter()
        # ALLOW_MOVES and WIN_LENGTH (from constants) are the rule flags of this game.
        # helpers.get_valid_moves / check_winner already respect them; your own
        # move generator and evaluation function must too.
        # TODO: replace with your search. Keep (time.perf_counter() - start) < STEP_TIME_LIMIT - margin.
        return random_move(board, reserves, player)
