"""Student agent: edit ONLY this file."""
from agents.agent import Agent
from store import register_agent
from helpers import (Move, get_valid_moves, execute_move, check_winner,
                     check_endgame, random_move, copy_state, top_view, state_key)
from constants import *
import numpy as np
import time

TIME_BUDGET = 1.6 #longest we can think per move
WIN = 1_000_000


class Timeout(Exception):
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
        self.n_calls = 0

        #Transposition table: memory of past positions that have been searched, if this position is reached again reuse the result
        self.pastPostions = {}

        #time that we have to stop searching
        self.stop = 0.9

        #num of positions visitied in a specific move
        self.numPositions = 0

    def evaluate(self, board, reserves, to_move):
        #TODO
        return 0.0

    #return the new board after a move
    @staticmethod
    def after(board, reserves, player, move):
        b, r = copy_state(board, reserves)
        apply_unchecked(b, r, player, move)
        return b, r

    #play every move a get a list of (move, new_board, new_reserves, and winner)
    def children(self, board, reserves, player1, player2, moves, pastPositions_move):
        output = [] #empty list for resulting positions
        for m in moves:
            b, r = self.after(board, reserves, player1, m)

            #get the winner given the current board
            winner = check_winner(b, player1)
            output.append((m, b, r, winner))

        #past position's best move goes first and all others get moved back 
        if pastPositions_move is not None:
            output.sort(key=lambda c: 0 if c[0] == pastPositions_move else 1)

        return output

    def minimax(self, board, reserves, player1, player2, depth, alpha, beta, turn):
        self.numPositions += 1 #increase positions visited

        #occasionally check clock and if we are out of time abandon search
        if (self.numPositions & 63) == 0 and time.perf_counter() > self.stop:
            raise Timeout

        #Reach turn cap with no winner
        if turn >= MAX_PLIES:
            return 0.0

        #get available moves
        moves = get_valid_moves(board, reserves, player1)

        #if there are no legal moves currrent player loses
        if not moves:
            return -(WIN - turn)

        #check if max search depth has been reached,guess how good the position is with the heuristic
        if depth == 0:
            return self.evaluate(board, reserves, player1)

        #Look up in transposition table
        key = state_key(board, reserves, player1)
        original_alpha = alpha 

        pastPosMove = None #best past move found here

        #is the position already in the table
        entry = self.pastPostions.get(key)
        if entry is not None:
            stored_depth, flag, stored_val, pastMove = entry

            # stored result should be searched as least as deep as we need now
            if stored_depth >= depth:
                if flag == 0: # stored score is exact so return previously calculted score
                    return stored_val

                if flag == 1: #store score is a lower bound
                    alpha = max(alpha, stored_val)

                else: #flag 2 is the stored score is a upper bound to score can't be greater than this
                    beta = min(beta, stored_val)

                if alpha >= beta: 
                    return stored_val

        children = self.children(board, reserves, player1, player2, moves, pastPosMove)

        bestScore = -float("inf") #best scor and move found so far
        bestMove = None

        for m, b, r, w in children:
            #Check if any move immediately wins
            if w == player1:
                return WIN - (turn + 1)

            # opponent immediately wins, lose immediately
            if w == player2:
                val = -(WIN - (turn + 1))

            else:
                #opponents next move (flip everythin)
                val = -self.minimax(b, r, player2, player1, depth-1, -beta, -alpha, turn+1)

            if val > bestScore:
                best = val
                bestMove = m

            alpha = max(alpha, val)
            if alpha >= beta: #beta cuttofff
                break

        # record what type of result this was for future use
        if bestScore <= original_alpha: #nothing beats alpha (upper bound)
            flag = 2
        elif bestScore >= beta: #we cutt off (lower bound)
            flag = 1
        else: #inside the window
            flag = 0
        self.pastPostions[key] = (depth, flag, bestScore, bestMove)
        return bestScore

    def step(self, board, reserves, player, opponent):
        """Return the Move you want to play.

        Takes: board, reserves - your own copies of the current position.
               player, opponent - your player number (1 or 2) and the other one.
        Agent.step in agents/agent.py explains each argument and the time limit.
        """
        start = time.perf_counter()
        self.stop = start + TIME_BUDGET
        # ALLOW_MOVES and WIN_LENGTH (from constants) are the rule flags of this game.
        # helpers.get_valid_moves / check_winner already respect them; your own
        # move generator and evaluation function must too.
        # TODO: replace with your search. Keep (time.perf_counter() - start) < STEP_TIME_LIMIT - margin.
        
        #What turn of the game are we at
        turn = 2 * self.n_calls + player - 1
        self.n_calls += 1
        self.nodes = 0

        #Stop lookup table from running up memory
        if len(self.pastPostions) > 300_000:
            self.pastPostions.clear()

        moves = get_valid_moves(board, reserves, player)

        #Root checks -> if a move wins right away play it, remove moves that lose right away
        safe = [] #stores moves that don't immediately lose
        for m in moves:
            b, r = self.after(board, reserves, player, m) #get coppied board
            
            winner = check_winner(b, player)
            if winner == player: #if the move immediately wins return the winning move
                return m

            if winner != opponent: #if the move does not immediately give the opponent a win add it to the safe list
                safe.append(m)

        root_moves = safe or moves #can't avoid loss if no safe moves exist

        best_move = root_moves[0] #best move from the shallowest depth
        prev_best = None
        depth = 1
        try: #might raise timeout
            while depth <= MAX_PLIES - turn: #continue searching while there are turns that are left
                #alpha beta window
                alpha = -float("inf")
                beta = float("inf")

                cur_best = None
                cur_val = -float("inf")
                ordered = list(root_moves) #copy of possible root moves

                #do we have a best move from a previous depth
                if prev_best is not None and prev_best in ordered:
                    ordered.remove(prev_best) #remove it from current position
                    ordered.insert(0, prev_best) #try promising moves first -> move it to beginning of list

                for m in ordered:
                    b, r = self.after(board, reserves, player, m) #simulate current move on coppied board

                    #search resulting position from the opponents perspective 
                    val = -self.minimax(b, r, opponent, player, depth-1, -beta, -alpha, turn+1)

                    if val > cur_val: #does this move have a better score than the curren best move
                        cur_val = val
                        cur_best = m

                    alpha = max(alpha, val)
                    best_move = cur_best
                    prev_best = cur_best

                    if abs(cur_val) >= WIN - MAX_PLIES: #check if serach found forced win or loss
                        break #stop searched because outcome is determined

                    depth += 1 #increase search depth for next iter
        
        except Timeout:
            pass

        return best_move

        return random_move(board, reserves, player)
