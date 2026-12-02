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

        # F1: winning-line potential
        self.line_weights = (0, 2, 12, 90, 0)
        self.recoverable_weight = 3

        # F2: threats and forks
        self.threat_weights = (70, 150, 40, 100)
        self.fork_weight = 40

        # F3: board control
        self.size_weights = (1, 2, 4)

        # F4: remaining reserves
        self.reserve_weights = (0, 2, 6)

        # cache valid winning lines
        self.valid_lines_cache = {}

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
        return self.evaluate_position(board, reserves, to_move, opponent, to_move)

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

            next_board, next_reserves = self.after(board, reserves, opponent, reply)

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

    # HEURISTIC SECTION
    # collect movable pieces for both players
    def get_movable_pieces(self, owners, sizes):
        movable = {1: [], 2: []}

        if ALLOW_MOVES:
            for r in range(BOARD_SIZE):
                for c in range(BOARD_SIZE):
                    p = int(owners[r, c])

                    if p in movable:
                        movable[p].append((int(sizes[r, c]), (r, c)))
        return movable

    # find and cache winning lines without obstacles
    def get_valid_lines(self, owners):
        r, c = np.argwhere(owners == OBSTACLE)[0]
        obstacle = (int(r), int(c))

        if obstacle not in self.valid_lines_cache:
            valid_lines = []

            for line in LINES[WIN_LENGTH]:
                if obstacle not in line:
                    valid_lines.append(line)

            self.valid_lines_cache[obstacle] = valid_lines

        return self.valid_lines_cache[obstacle]
    
    # find largest reserve piece
    def get_max_reserve(self, reserves, player):
        largest = -1

        for size in range(NUM_SIZES):
            if reserves[player, size] > 0:
                largest = size

        return largest

    # find largest movable piece outside excluded squares
    def get_max_movable(self, movable, player, excluded=()):
        largest = -1

        for size, position in movable[player]:
            if position not in excluded:
                largest = max(largest, size)

        return largest

    # threat scoring
    def get_threat(self, owners, sizes, reserves, player, valid_lines, movable, max_reserves):
        opponent = 3 - player

        my_reserve = max_reserves[player]
        their_reserve = max_reserves[opponent]
        their_movable = self.get_max_movable(movable, opponent)
        
        scores_by_target = {}
        reserve_wins = set()


        for line in valid_lines:
            owned = []
            for r, c in line:
                if owners[r, c] == player:
                    owned.append((r, c))

            # exactly one square remaining
            if len(owned) != WIN_LENGTH - 1:
                continue

            for r, c in line:
                if owners[r, c] != player:
                    gap = (r, c)
                    break

            gap_size = int(sizes[gap])

            # moving a piece already in this line would destroy the existing threat.
            my_movable = self.get_max_movable(movable, player, line)
            max_attack_size = max(my_reserve, my_movable)

            # no available piece can fill the gap
            if max_attack_size <= gap_size:
                continue

            from_reserve = my_reserve > gap_size

            if from_reserve:
                reserve_wins.add(gap)

            # defense 1: can the opponent cover our existing pieces?
            can_cover_anchor = False
            their_largest = max(their_reserve, their_movable)

            for r, c in owned:
                if their_largest > int(sizes[r, c]):
                    can_cover_anchor = True
                    break

            # defense 2: can the opponent seal the missing square?
            their_movable_gap = self.get_max_movable(movable, opponent, (gap,))
            their_gap_size = max(their_reserve, their_movable_gap)

            can_seal_gap = (their_gap_size > gap_size
                            and their_gap_size >= max_attack_size)

            defendable = can_cover_anchor or can_seal_gap

            # assign threat value
            if from_reserve:
                if defendable:
                    points = self.threat_weights[0]
                else:
                    points = self.threat_weights[1]
            else:
                if defendable:
                    points = self.threat_weights[2]
                else:
                    points = self.threat_weights[3]

            # only keep the highest score for each target
            if points > scores_by_target.get(gap, 0):
                scores_by_target[gap] = points

        # reward multiple distinct threats
        score = sum(scores_by_target.values())
        if len(scores_by_target) > 1:
            score += self.fork_weight * (len(scores_by_target) - 1)

        return score, reserve_wins

    # heuristic evaluator
    def evaluate_position(self, board, reserves, player, opponent, to_move):
        owners, sizes = top_view(board)
        valid_lines = self.get_valid_lines(owners) # retrieve from cache
        movable = self.get_movable_pieces(owners, sizes)
        max_reserves = {
            player: self.get_max_reserve(reserves, player),
            opponent: self.get_max_reserve(reserves, opponent)
        }
        scores = {player: 0, opponent: 0}
        reserve_threats = {}

        for p, q in ((player, opponent), (opponent, player)):
            # F1: open and recoverable winning-line potential
            largest_reserve = max_reserves[p]

            for line in valid_lines:
                own = 0
                enemy = 0
                enemy_size = -1

                for r, c in line:
                    if owners[r, c] == p:
                        own += 1
                    elif owners[r, c] == q:
                        enemy += 1
                        enemy_size = max(enemy_size, int(sizes[r, c]))

                # completely open line
                if enemy == 0 and own < WIN_LENGTH:
                    scores[p] += self.line_weights[own]
                # a recoverable line
                elif (own == WIN_LENGTH - 2 and enemy == 1 and largest_reserve > enemy_size):
                    scores[p] += self.recoverable_weight

            # F2: defendable threats
            threat_points, reserve_threats[p] = self.get_threat(
                owners, sizes, reserves, p, valid_lines, movable, max_reserves)
            scores[p] += threat_points

            # F3: board control
            for r in range(BOARD_SIZE):
                for c in range(BOARD_SIZE):

                    if owners[r, c] != p:
                        continue

                    useful_lines = 0
                    # count lines containing this piece
                    for line in valid_lines:
                        if (r, c) not in line:
                            continue

                        # check if an enemy large piece blocks the line
                        blocked = False

                        for rr, cc in line:
                            if owners[rr, cc] == q and sizes[rr, cc] == LARGE:
                                blocked = True
                                break

                        if not blocked:
                            useful_lines += 1

                    size = int(sizes[r, c])
                    scores[p] += self.size_weights[size] * useful_lines

            # F4: remaining reserves
            for size in range(NUM_SIZES):
                scores[p] += self.reserve_weights[size] * int(reserves[p, size])

        # combine scores
        value = scores[player] - scores[opponent]

        # F5: immediate threats
        if to_move == player and reserve_threats[player]:
            value += 10000
        elif to_move == opponent and reserve_threats[opponent]:
            value -= 10000

        return value