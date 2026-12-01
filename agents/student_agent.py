"""Student agent: edit ONLY this file."""
from agents.agent import Agent
from store import register_agent
from helpers import (Move, get_valid_moves, execute_move, check_winner,
                     check_endgame, random_move, copy_state, top_view, state_key,
                    LINES)
from constants import *
import numpy as np
import time
#use OrderedDict to remove old positions from TT
from collections import OrderedDict

TIME_BUDGET = 1.6 #longest we can think per move
WIN = 1_000_000
# limit TT size, have commpared 256, 1024, 4096, 8192
TT_CAPACITY = 8192 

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
        self.pastPostions = OrderedDict()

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

        # Killer moves: moves that caused a beta cutoff at a particular turn.
        # Keep the two most recently successful killer moves per turn.
        self.killer_moves = {}

        # History scores: moves that repeatedly cause cutoffs get higher priority.
        self.history_scores = {}

    @staticmethod
    def move_key(move):
        """Create a hashable representation of a move."""
        return (move.src, move.dest, move.size)

    def evaluate(self, board, reserves, to_move):
        opponent = 3 - to_move

        return self.evaluate_position(
            board,
            reserves,
            to_move,
            opponent,
            to_move
        )

    #return the new board after a move
    @staticmethod
    def after(board, reserves, player, move):
        b, r = copy_state(board, reserves)
        apply_unchecked(b, r, player, move)
        return b, r

    #detect immediate winning replies within a deadline.
    def opponent_can_win_next(self, board, reserves, opponent, deadline):
        replies = get_valid_moves(board, reserves, opponent)

        for reply in replies:
            if time.perf_counter() >= deadline:
                return None  #when not enough time to check all replies

            next_board, next_reserves = self.after(
                board, reserves, opponent, reply
            )

            if check_winner(next_board, opponent) == opponent:
                return True

        return False

    #lightweight move-ordering heuristic, separate from evaluation.
    def quick_order_score(self, board, player, opponent):
        owners, _ = top_view(board)
        weights = (0, 1, 5, 25, 100)
        score = 0
        for line in LINES[WIN_LENGTH]:
            cells = [int(owners[r, c]) for r, c in line]
            if OBSTACLE in cells:
                continue
            own = cells.count(player)
            enemy = cells.count(opponent)
            if enemy == 0:
                score += weights[own]
            if own == 0:
                score -= weights[enemy]
        return score

    #play every move a get a list of (move, new_board, new_reserves, and winner)
    #search winning moves first, then TT move and other good moves
    
    def children(self, board, reserves, player1, player2,
                moves, pastPositions_move, turn):
        """Generate children and order promising moves first."""

        output = []

        for m in moves:
            if time.perf_counter() >= self.stop:
                raise Timeout

            b, r = self.after(board, reserves, player1, m)
            winner = check_winner(b, player1)

            output.append((m, b, r, winner))

        scored = []

        # Get the two killer moves stored for this turn.
        killers = self.killer_moves.get(turn, [])

        for m, b, r, winner in output:
            now = time.perf_counter()

            if now >= self.stop:
                raise Timeout

            key = self.move_key(m)

            # 1. Immediate winning moves always go first.
            if winner == player1:
                priority = (4, 0, 0)

            # 2. Moves that immediately lose go last.
            elif winner == player2:
                priority = (0, 0, 0)

            # 3. Transposition-table move.
            elif pastPositions_move is not None and m == pastPositions_move:
                priority = (3, 0, 0)

            else:
                # 4. Killer move priority.
                killer_rank = 0

                if len(killers) > 0 and key == killers[0]:
                    killer_rank = 2
                elif len(killers) > 1 and key == killers[1]:
                    killer_rank = 1

                # 5. History score.
                history = self.history_scores.get(
                    (player1, key), 0
                )

                # 6. Positional score.
                if now < self.stop - 0.12:
                    positional = self.quick_order_score(
                        b, player1, player2
                    )
                else:
                    positional = 0

                # Killer moves are prioritized over ordinary moves.
                if killer_rank > 0:
                    priority = (2, killer_rank, history)
                else:
                    priority = (1, positional, history)

            scored.append((priority, (m, b, r, winner)))

        scored.sort(key=lambda item: item[0], reverse=True)

        if time.perf_counter() >= self.stop:
            raise Timeout

        return [child for _, child in scored]


    def minimax(self, board, reserves, player1, player2, depth, alpha, beta, turn):
        self.numPositions += 1 #increase positions visited

        #occasionally check clock and if we are out of time abandon search
        #check time every 8 nodes instead of 64
        if (self.numPositions & 7) == 0 and time.perf_counter() >= self.stop:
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
        key = state_key(board, reserves, player1) + bytes([turn])
        original_alpha = alpha
        #save original alpha and beta to decide TT flag
        original_beta = beta

        pastPosMove = None #best past move found here

        #is the position already in the table
        #move used position to the end
        entry = self.pastPostions.get(key)
        if entry is not None:

            self.pastPostions.move_to_end(key)  # move used position to the end
            stored_depth, flag, stored_val, pastMove = entry
            pastPosMove = pastMove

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

        bestScore = -float("inf")
        bestMove = None
        children = self.children(board, reserves, player1, player2, moves, pastPosMove, turn)

        # Children are generated one at a time as the search needs them.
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
                bestScore = val
                bestMove = m

            alpha = max(alpha, val)
            if alpha >= beta:
                # This move caused a beta cutoff, so remember it.
                key_move = self.move_key(m)

                killers = self.killer_moves.setdefault(turn, [])

                # Keep the two most recently successful killer moves.
                if key_move not in killers:
                    killers.insert(0, key_move)

                self.killer_moves[turn] = killers[:2]

                # Reward moves that cause cutoffs.
                history_key = (player1, key_move)

                self.history_scores[history_key] = min(
                    1_000_000,
                    self.history_scores.get(history_key, 0) + depth * depth
                )

                break

        # record what type of result this was for future use
        if bestScore <= original_alpha: #nothing beats alpha (upper bound)
            flag = 2
        elif bestScore >= original_beta: #we cutt off (lower bound)
            flag = 1
        else: #inside the window
            flag = 0
        #Stop lookup table from running up memory
        #keep deeper results and remove least recently used position if TT is full
        old = self.pastPostions.get(key)
        if old is None or depth >= old[0]:
            self.pastPostions[key] = (depth, flag, bestScore, bestMove)
            self.pastPostions.move_to_end(key)

            # remove least recently used position if TT is full
            if len(self.pastPostions) > TT_CAPACITY:
                self.pastPostions.popitem(last=False)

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
        self.numPositions = 0
        self.killer_moves = {}

        #What turn of the game are we at
        turn = 2 * self.n_calls + player - 1
        self.n_calls += 1

        moves = get_valid_moves(board, reserves, player)

        if not moves:
            return None

        #Root checks -> if a move wins right away play it, remove moves that lose right away
        safe = [] #stores moves that don't immediately lose

        for m in moves:

            #check time while checking root moves
            if time.perf_counter() >= self.stop - 0.05:
                return safe[0] if safe else moves[0]

            b, r = self.after(board, reserves, player, m) #get coppied board
            winner = check_winner(b, player)

            if winner == player: #if the move immediately wins return the winning move
                return m

            if winner != opponent: #if the move does not immediately give the opponent a win add it to the safe list
                safe.append(m)


        if not safe:
            return moves[0]

        #remove moves that let opponent win next turn if other moves exist
        #check if opponent can win after each of our moves
        #use at most 0.25 seconds for this check
        tactical_deadline = min(
            time.perf_counter() + 0.25,
            self.stop - 0.15,
        )

        confirmed_safe = []
        known_losing = []
        unknown = []

        for i, m in enumerate(safe):
            if time.perf_counter() >= tactical_deadline:
                unknown.extend(safe[i:])
                break

            b, r = self.after(board, reserves, player, m)
            result = self.opponent_can_win_next(
                b, r, opponent, tactical_deadline
            )

            if result is False:
                confirmed_safe.append(m)
            elif result is True:
                known_losing.append(m)
            else:
                unknown.append(m)

        # remove known losing moves if having other choices
        # still search moves that we did not finish checking
        if confirmed_safe:
            safe = confirmed_safe + unknown
        elif unknown:
            safe = unknown
        else:
            safe = known_losing

        best_move = safe[0]
        prev_best = None
        depth = 1

        while depth <= MAX_PLIES - turn:
            if time.perf_counter() >= self.stop - 0.05:
                break

            alpha = -float("inf")
            beta = float("inf")

            cur_best = None
            cur_val = -float("inf")

            ordered = list(safe)

            # prioritize best move from previous depth
            if prev_best is not None and prev_best in ordered:
                ordered.remove(prev_best)
                ordered.insert(0, prev_best)

            #only use result if we finish searching the whole depth
            finished_depth = True
            try:
                for m in ordered:
                    if time.perf_counter() >= self.stop - 0.05:
                        raise Timeout

                    b, r = self.after(board, reserves, player, m)

                    # negate opponent's evaluation
                    val = -self.minimax(
                        b, r,
                        opponent, player,
                        depth - 1,
                        -beta, -alpha,
                        turn + 1
                    )

                    if val > cur_val:
                        cur_val = val
                        cur_best = m

                    alpha = max(alpha, val)

            except Timeout:
                finished_depth = False

            # completed depth successfully
            # only use new result if all root moves are searched
            if not finished_depth:
                break
            if cur_best is not None:
                best_move = cur_best
                prev_best = cur_best

            # win doesn't need deeper search
            if cur_val >= WIN - MAX_PLIES:
                break

            depth += 1

        return best_move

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