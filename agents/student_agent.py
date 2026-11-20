"""Student agent: edit ONLY this file."""
from agents.agent import Agent
from store import register_agent
from helpers import (Move, get_valid_moves, execute_move, check_winner,
                     check_endgame, random_move, copy_state, top_view,
                    LINES)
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
        self.numPositions = 0

        ### HEURISTIC SECTION

        # select heuristic version
        self.heuristic_version = "advanced"

        # OG heuristic weights
        self.original_line_weights = (0, 2, 12, 100, 2000)
        self.original_size_weights = (1, 3, 7)
        self.original_reserve_weights = (0, 1, 2)

        # advanced heuristic weights
        self.advanced_line_weights = (0, 2, 12, 90, 0)
        self.advanced_size_weights = (1, 2, 4)
        self.advanced_reserve_weights = (0, 1, 3)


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

    
    # HEURISTIC SELECTOR
    def evaluate_position(self, board, reserves, player, opponent, to_move):
        if self.heuristic_version == "original":
            return self.evaluate_original(board, reserves, player, opponent)
        
        return self.evaluate_advanced(board, reserves, player, opponent, to_move)

    # VERSION 1: OG HEURISTIC
    def evaluate_original(self, board, reserves, player, opponent):
        owners, sizes = top_view(board)
        scores = {player: 0, opponent: 0}

        # feature 1: potential of winning line
        # feature 2: the basic reserve gobbling threats
        for line in LINES[WIN_LENGTH]:
            cells = [int(owners[r, c]) for r, c in line]
            if OBSTACLE in cells:
                continue

            for p, q in ((player, opponent), (opponent, player)):
                own = cells.count(p)
                enemy = cells.count(q)

                if enemy == 0:
                    scores[p] += self.original_line_weights[own]

                elif own == WIN_LENGTH - 1 and enemy == 1:

                    index = cells.index(q)
                    r, c = line[index]
                    target_size = int(sizes[r, c])

                    can_cover = any(
                        reserves[p, s] > 0
                        for s in range(
                            target_size + 1,
                            NUM_SIZES
                        )
                    )

                    if can_cover:
                        scores[p] += 150

        # feature 3: piece sizes
        for r in range(BOARD_SIZE):
            for c in range(BOARD_SIZE):

                owner = int(owners[r, c])

                if owner in (player, opponent):
                    size = int(sizes[r, c])
                    scores[owner] += (
                        self.original_size_weights[size]
                    )

        # feature 4: remaining reserves
        for p in (player, opponent):
            for size in range(NUM_SIZES):
                scores[p] += (
                    self.original_reserve_weights[size]
                    * int(reserves[p, size])
                )

        return scores[player] - scores[opponent]

    # ADVANCED HELPER 1: LARGEST RESERVE PIECE
    def _max_reserve(self, reserves, player):

        return max(
            (
                size for size in range(NUM_SIZES)
                if reserves[player, size] > 0
            ),
            default=-1
        )

    # ADVANCED HELPER 2: LARGEST MOVABLE PIECE
    def _max_mobile(self, owners, sizes, player, excluded=()):
        if not ALLOW_MOVES:
            return -1

        return max(
            (
                int(sizes[r, c])
                for r in range(BOARD_SIZE)
                for c in range(BOARD_SIZE)
                if (r, c) not in excluded
                and owners[r, c] == player
            ),
            default=-1
        )

    # ADVANCED HELPER 3: THREAT SCORING
    def _threat_profile(self, owners, sizes, reserves, player, valid_lines):
        opponent = 3 - player

        my_reserve = self._max_reserve(reserves, player)
        their_reserve = self._max_reserve(
            reserves, opponent
        )
        their_mobile = self._max_mobile(
            owners, sizes, opponent
        )

        scores_by_target = {}
        reserve_wins = set()

        for line in valid_lines:
            owned = [(r, c) for r, c in line
                if owners[r, c] == player
            ]

            # exactly one square remaining
            if len(owned) != WIN_LENGTH - 1:
                continue

            gap = next(
                (r, c) for r, c in line
                if owners[r, c] != player
            )

            gap_size = int(sizes[gap])

            # moving a piece already in this line would destroy the existing threat.
            my_mobile = self._max_mobile(owners, sizes, player, line)
            max_attack_size = max(my_reserve, my_mobile)

            # No available piece can fill the gap
            if max_attack_size <= gap_size:
                continue

            from_reserve = my_reserve > gap_size

            if from_reserve:
                reserve_wins.add(gap)

            # Defense 1:
            # Can the opponent cover our existing pieces?
            can_cover_anchor = any(
                max(their_reserve, their_mobile) > int(sizes[r, c])
                for r, c in owned
            )

            # Defense 2:
            # Can the opponent seal the missing square?
            their_gap_size = max(
                their_reserve,
                self._max_mobile(
                    owners, sizes, opponent, (gap,)
                )
            )

            can_seal_gap = (
                their_gap_size > gap_size
                and their_gap_size >= max_attack_size
            )

            defendable = (
                can_cover_anchor or can_seal_gap
            )

            # Assign threat value
            if from_reserve:
                points = 70 if defendable else 150
            else:
                points = 40 if defendable else 100

            # Only count each target once
            scores_by_target[gap] = max(
                scores_by_target.get(gap, 0),
                points
            )

        # Reward multiple distinct threats
        score = sum(scores_by_target.values())
        score += 40 * max(
            0, len(scores_by_target) - 1
        )

        return score, reserve_wins

    # VERSION 2: ADVANCED HEURISTIC
    def evaluate_advanced(self, board, reserves, player, opponent, to_move):
        owners, sizes = top_view(board)

        valid_lines = [
            line for line in LINES[WIN_LENGTH]
            if all(
                owners[r, c] != OBSTACLE
                for r, c in line
            )
        ]

        scores = {player: 0, opponent: 0}
        reserve_threats = {}

        for p, q in ((player, opponent), (opponent, player)):

            # Feature 1: Open winning-line potential
            for line in valid_lines:

                own = sum(
                    owners[r, c] == p for r, c in line
                )

                enemy = sum(
                    owners[r, c] == q for r, c in line
                )

                if enemy == 0 and own < WIN_LENGTH:
                    scores[p] += (
                        self.advanced_line_weights[own]
                    )

            # Feature 2: Defendable threats and forks
            threat_points, reserve_threats[p] = (
                self._threat_profile(
                    owners, sizes, reserves, p,
                    valid_lines
                )
            )

            scores[p] += threat_points

            # Feature 3: Strategic board control
            for r in range(BOARD_SIZE):
                for c in range(BOARD_SIZE):

                    if owners[r, c] != p:
                        continue

                    # Count useful winning lines that
                    # are not blocked by an enemy large.
                    useful_lines = sum(
                        (r, c) in line
                        and not any(
                            owners[rr, cc] == q
                            and sizes[rr, cc] == LARGE
                            for rr, cc in line
                        )
                        for line in valid_lines
                    )

                    size = int(sizes[r, c])

                    scores[p] += (
                        self.advanced_size_weights[size]
                        * useful_lines
                    )

            # Feature 4: Remaining reserves
            for size in range(NUM_SIZES):
                scores[p] += (
                    self.advanced_reserve_weights[size]
                    * int(reserves[p, size])
                )

        # Combine scores
        value = scores[player] - scores[opponent]

        # Feature 5: Turn-aware immediate threats
        if to_move == player and reserve_threats[player]:
            value += 10000

        elif (
            to_move == opponent
            and reserve_threats[opponent]
        ):
            value -= 10000

        return value

    # OPTIONAL: EXACT IMMEDIATE WIN DETECTOR
    def find_immediate_winning_move(self, board, reserves, player):

        for move in get_valid_moves(board, reserves, player):
            next_board, next_reserves = copy_state(board, reserves)
            execute_move(next_board, next_reserves, player, move)
            if check_winner(next_board, player) == player:
                return move

        return None