from __future__ import annotations

import random
import os
from typing import Optional, List, Tuple

import chess
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

try:
    from chess_tournament.players import Player
except Exception:
    class Player:
        def __init__(self, name: str = "Player"):
            self.name = name

        def get_move(self, fen: str):
            raise NotImplementedError


class TransformerPlayer(Player):
    """
    Chess player powered by a fine-tuned GPT-2 model.

    Strategy:
    - Generate all legal moves
    - Immediately play checkmate if available
    - Filter out moves that allow mate in one if possible
    - Score candidates with fine-tuned LM logprobs + heuristic safety
    - Select the highest-scoring move
    """

    def __init__(
        self,
        name: str = "TransformerPlayer",
        model_name: str = "kyaravr/chess-gpt2-final",
        seed: int = 0,
        search_depth: int = 0,
        candidate_pool_size: int = 40,
        lm_top_k: int = 4,
        lm_weight: float = 0.12,
        heuristic_weight: float = 1.0,
        avoid_mate_in_one: bool = True,
    ):
        super().__init__(name)
        self.rng = random.Random(seed)

        self.search_depth = max(0, int(search_depth))
        self.candidate_pool_size = int(candidate_pool_size)
        self.lm_top_k = int(lm_top_k)
        self.lm_weight = float(lm_weight)
        self.heuristic_weight = float(heuristic_weight)
        self.avoid_mate_in_one = bool(avoid_mate_in_one)

        # General decoder model (allowed by assignment).
        # Allow download; only use HF_TOKEN if it's a non-empty string to avoid
        # forcing a bad token that can cause 401s.
        self.tokenizer = None
        self.model = None
        self.use_lm = False
        self.device = "cpu"
        try:
            token = os.environ.get("HF_TOKEN")
            subfolder = "chess-gpt2-final"
            if token:
                self.tokenizer = AutoTokenizer.from_pretrained(model_name, token=token, subfolder=subfolder)
                self.model = AutoModelForCausalLM.from_pretrained(model_name, token=token, subfolder=subfolder)
            else:
                self.tokenizer = AutoTokenizer.from_pretrained(model_name, subfolder=subfolder)
                self.model = AutoModelForCausalLM.from_pretrained(model_name, subfolder=subfolder)
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
            self.model.to(self.device)
            self.model.eval()
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            self.use_lm = True
        except Exception:
            # Fallback: run purely on heuristics if model is unavailable.
            self.tokenizer = None
            self.model = None
            self.use_lm = False

        self.piece_values = {
            chess.PAWN: 1.0,
            chess.KNIGHT: 3.2,
            chess.BISHOP: 3.3,
            chess.ROOK: 5.0,
            chess.QUEEN: 9.0,
            chess.KING: 0.0,
        }

        self.center_squares = {chess.D4, chess.E4, chess.D5, chess.E5}
        self.knight_good = {chess.C3, chess.F3, chess.C6, chess.F6, chess.D4, chess.E4, chess.D5, chess.E5}
        self.knight_rim = {sq for sq in chess.SQUARES if chess.square_file(sq) in (0, 7) or chess.square_rank(sq) in (0, 7)}
        self.knight_start = {chess.B1, chess.G1, chess.B8, chess.G8}
        self.bishop_start = {chess.C1, chess.F1, chess.C8, chess.F8}
        self.bishop_good = {chess.C4, chess.F4, chess.C5, chess.F5, chess.B5, chess.G2, chess.B4, chess.G7}
        self.tt = {}

        # Piece-square tables (from White's perspective, ranks 1..8 -> 0..7)
        self.pst = {
            chess.PAWN: [
                0, 0, 0, 0, 0, 0, 0, 0,
                5, 5, 5, -5, -5, 5, 5, 5,
                1, 1, 2, 3, 3, 2, 1, 1,
                0.5, 0.5, 1, 2.5, 2.5, 1, 0.5, 0.5,
                0, 0, 0, 2, 2, 0, 0, 0,
                0.5, -0.5, -1, 0, 0, -1, -0.5, 0.5,
                0.5, 1, 1, -2, -2, 1, 1, 0.5,
                0, 0, 0, 0, 0, 0, 0, 0,
            ],
            chess.KNIGHT: [
                -5, -4, -3, -3, -3, -3, -4, -5,
                -4, -2, 0, 0, 0, 0, -2, -4,
                -3, 0, 1, 1.5, 1.5, 1, 0, -3,
                -3, 0.5, 1.5, 2, 2, 1.5, 0.5, -3,
                -3, 0, 1.5, 2, 2, 1.5, 0, -3,
                -3, 0.5, 1, 1.5, 1.5, 1, 0.5, -3,
                -4, -2, 0, 0.5, 0.5, 0, -2, -4,
                -5, -4, -3, -3, -3, -3, -4, -5,
            ],
            chess.BISHOP: [
                -2, -1, -1, -1, -1, -1, -1, -2,
                -1, 0, 0, 0, 0, 0, 0, -1,
                -1, 0, 0.5, 1, 1, 0.5, 0, -1,
                -1, 0.5, 0.5, 1, 1, 0.5, 0.5, -1,
                -1, 0, 1, 1, 1, 1, 0, -1,
                -1, 1, 1, 1, 1, 1, 1, -1,
                -1, 0.5, 0, 0, 0, 0, 0.5, -1,
                -2, -1, -1, -1, -1, -1, -1, -2,
            ],
            chess.ROOK: [
                0, 0, 0, 0.5, 0.5, 0, 0, 0,
                -0.5, 0, 0, 0, 0, 0, 0, -0.5,
                -0.5, 0, 0, 0, 0, 0, 0, -0.5,
                -0.5, 0, 0, 0, 0, 0, 0, -0.5,
                -0.5, 0, 0, 0, 0, 0, 0, -0.5,
                -0.5, 0, 0, 0, 0, 0, 0, -0.5,
                0.5, 1, 1, 1, 1, 1, 1, 0.5,
                0, 0, 0, 0, 0, 0, 0, 0,
            ],
            chess.QUEEN: [
                -2, -1, -1, -0.5, -0.5, -1, -1, -2,
                -1, 0, 0, 0, 0, 0, 0, -1,
                -1, 0, 0.5, 0.5, 0.5, 0.5, 0, -1,
                -0.5, 0, 0.5, 0.5, 0.5, 0.5, 0, -0.5,
                0, 0, 0.5, 0.5, 0.5, 0.5, 0, -0.5,
                -1, 0.5, 0.5, 0.5, 0.5, 0.5, 0, -1,
                -1, 0, 0.5, 0, 0, 0, 0, -1,
                -2, -1, -1, -0.5, -0.5, -1, -1, -2,
            ],
            chess.KING: [
                -3, -4, -4, -5, -5, -4, -4, -3,
                -3, -4, -4, -5, -5, -4, -4, -3,
                -3, -4, -4, -5, -5, -4, -4, -3,
                -3, -4, -4, -5, -5, -4, -4, -3,
                -2, -3, -3, -4, -4, -3, -3, -2,
                -1, -2, -2, -2, -2, -2, -2, -1,
                2, 2, 0, 0, 0, 0, 2, 2,
                2, 3, 1, 0, 0, 1, 3, 2,
            ],
        }

    # -------------------------
    # Transformer helpers
    # -------------------------
    def _prompt(self, fen: str) -> str:
        return f"FEN: {fen}\nMove:"

    @torch.no_grad()
    def _logprob_suffix(self, prompt: str, suffix: str) -> float:
        if not self.use_lm or self.tokenizer is None or self.model is None:
            return 0.0
        prompt_ids = self.tokenizer(prompt, return_tensors="pt").input_ids.to(self.device)
        full_ids = self.tokenizer(prompt + suffix, return_tensors="pt").input_ids.to(self.device)

        outputs = self.model(full_ids)
        logits = outputs.logits

        p_len = prompt_ids.shape[1]
        f_len = full_ids.shape[1]
        if f_len <= p_len:
            return float("-inf")

        suffix_token_ids = full_ids[0, p_len:f_len]
        total_lp = 0.0

        for j, tok_id in enumerate(suffix_token_ids):
            pos = p_len + j
            pred_logits = logits[0, pos - 1, :]
            log_probs = torch.log_softmax(pred_logits, dim=-1)
            total_lp += float(log_probs[int(tok_id)].item())

        return total_lp

    @torch.no_grad()
    def _score_all_moves(self, prompt: str, suffixes: List[str]) -> List[float]:
        """Score all suffixes in a single batched forward pass."""
        if not self.use_lm or self.tokenizer is None or self.model is None:
            return [0.0 for _ in suffixes]
        prompt_len = len(self.tokenizer(prompt, add_special_tokens=False).input_ids)

        all_ids = []
        all_lens = []
        for suffix in suffixes:
            ids = self.tokenizer(prompt + suffix, add_special_tokens=False).input_ids
            all_ids.append(ids)
            all_lens.append(len(ids))

        max_len = max(all_lens)
        pad_id = self.tokenizer.pad_token_id

        batch_ids = []
        batch_mask = []
        for ids in all_ids:
            pad_len = max_len - len(ids)
            batch_ids.append(ids + [pad_id] * pad_len)
            batch_mask.append([1] * len(ids) + [0] * pad_len)

        batch_ids_t = torch.tensor(batch_ids, dtype=torch.long, device=self.device)
        batch_mask_t = torch.tensor(batch_mask, dtype=torch.long, device=self.device)

        logits = self.model(batch_ids_t, attention_mask=batch_mask_t).logits

        results = []
        for i in range(len(suffixes)):
            f_len = all_lens[i]
            if f_len <= prompt_len:
                results.append(float("-inf"))
                continue

            total_lp = 0.0
            for j in range(prompt_len, f_len):
                tok_id = batch_ids_t[i, j]
                log_probs = torch.log_softmax(logits[i, j - 1, :], dim=-1)
                total_lp += float(log_probs[int(tok_id)].item())

            results.append(total_lp)

        return results

    # -------------------------
    # Chess evaluation helpers
    # -------------------------
    def _material_score(self, board: chess.Board, pov: chess.Color) -> float:
        us = 0.0
        them = 0.0
        for piece_type, value in self.piece_values.items():
            us += len(board.pieces(piece_type, pov)) * value
            them += len(board.pieces(piece_type, not pov)) * value
        return us - them

    def _center_bonus(self, move: chess.Move) -> float:
        return 0.25 if move.to_square in self.center_squares else 0.0

    def _development_bonus(self, board: chess.Board, move: chess.Move) -> float:
        piece = board.piece_at(move.from_square)
        if piece is None:
            return 0.0

        score = 0.0
        if board.fullmove_number <= 10:
            if piece.piece_type in (chess.KNIGHT, chess.BISHOP):
                score += 0.30
            if piece.piece_type == chess.QUEEN:
                score -= 0.50
        return score

    def _castling_bonus(self, board: chess.Board, move: chess.Move) -> float:
        piece = board.piece_at(move.from_square)
        if piece is None or piece.piece_type != chess.KING:
            return 0.0

        if abs(chess.square_file(move.from_square) - chess.square_file(move.to_square)) == 2:
            return 1.20
        return 0.0

    def _is_endgame(self, board: chess.Board) -> bool:
        queens = len(board.pieces(chess.QUEEN, chess.WHITE)) + len(board.pieces(chess.QUEEN, chess.BLACK))
        minor_major = (
            len(board.pieces(chess.ROOK, chess.WHITE))
            + len(board.pieces(chess.ROOK, chess.BLACK))
            + len(board.pieces(chess.BISHOP, chess.WHITE))
            + len(board.pieces(chess.BISHOP, chess.BLACK))
            + len(board.pieces(chess.KNIGHT, chess.WHITE))
            + len(board.pieces(chess.KNIGHT, chess.BLACK))
        )
        return queens == 0 or (queens == 1 and minor_major <= 4)

    def _pawn_structure(self, board: chess.Board, color: chess.Color) -> float:
        pawns = board.pieces(chess.PAWN, color)
        if not pawns:
            return 0.0

        files = {}
        for sq in pawns:
            f = chess.square_file(sq)
            files[f] = files.get(f, 0) + 1

        score = 0.0
        # Doubled pawns
        for f, cnt in files.items():
            if cnt > 1:
                score -= 0.20 * (cnt - 1)

        # Isolated / passed
        enemy_pawns = board.pieces(chess.PAWN, not color)
        for sq in pawns:
            f = chess.square_file(sq)
            adjacent_files = [f - 1, f + 1]

            has_adjacent = False
            for af in adjacent_files:
                if 0 <= af <= 7 and files.get(af, 0) > 0:
                    has_adjacent = True
                    break
            if not has_adjacent:
                score -= 0.15

            # Passed pawn: no enemy pawn on same/adjacent file ahead
            passed = True
            for ep in enemy_pawns:
                ef = chess.square_file(ep)
                if abs(ef - f) > 1:
                    continue
                if color == chess.WHITE and chess.square_rank(ep) > chess.square_rank(sq):
                    passed = False
                    break
                if color == chess.BLACK and chess.square_rank(ep) < chess.square_rank(sq):
                    passed = False
                    break
            if passed:
                # advance bonus
                rank = chess.square_rank(sq)
                adv = rank if color == chess.WHITE else (7 - rank)
                score += 0.10 + 0.03 * adv

        return score

    def _king_safety(self, board: chess.Board, color: chess.Color) -> float:
        king_sq = board.king(color)
        if king_sq is None:
            return 0.0

        score = 0.0
        # Castled positions
        if king_sq in (chess.G1, chess.C1, chess.G8, chess.C8):
            score += 0.30

        # Early king exposure
        if board.fullmove_number <= 10 and king_sq in (chess.E1, chess.E8):
            score -= 0.30

        # Pawn shield: count friendly pawns in front of king
        shield = 0
        if color == chess.WHITE:
            for f in (chess.square_file(king_sq) - 1, chess.square_file(king_sq), chess.square_file(king_sq) + 1):
                if 0 <= f <= 7:
                    sq = chess.square(f, chess.square_rank(king_sq) + 1) if chess.square_rank(king_sq) + 1 <= 7 else None
                    if sq is not None and board.piece_at(sq) == chess.Piece(chess.PAWN, color):
                        shield += 1
        else:
            for f in (chess.square_file(king_sq) - 1, chess.square_file(king_sq), chess.square_file(king_sq) + 1):
                if 0 <= f <= 7:
                    sq = chess.square(f, chess.square_rank(king_sq) - 1) if chess.square_rank(king_sq) - 1 >= 0 else None
                    if sq is not None and board.piece_at(sq) == chess.Piece(chess.PAWN, color):
                        shield += 1
        score += 0.10 * shield
        return score

    def _piece_square_score(self, board: chess.Board, color: chess.Color) -> float:
        total = 0.0
        for piece_type, table in self.pst.items():
            for sq in board.pieces(piece_type, color):
                if color == chess.WHITE:
                    idx = sq
                else:
                    idx = chess.square_mirror(sq)
                total += table[idx]
        return total * 0.05

    def _bishop_pair(self, board: chess.Board, color: chess.Color) -> float:
        return 0.35 if len(board.pieces(chess.BISHOP, color)) >= 2 else 0.0

    def _rook_activity(self, board: chess.Board, color: chess.Color) -> float:
        rooks = board.pieces(chess.ROOK, color)
        if not rooks:
            return 0.0
        score = 0.0
        for sq in rooks:
            f = chess.square_file(sq)
            friendly_pawns = any(chess.square_file(p) == f for p in board.pieces(chess.PAWN, color))
            enemy_pawns = any(chess.square_file(p) == f for p in board.pieces(chess.PAWN, not color))
            if not friendly_pawns and not enemy_pawns:
                score += 0.25
            elif not friendly_pawns and enemy_pawns:
                score += 0.12
        return score

    def _mobility(self, board: chess.Board, color: chess.Color) -> int:
        turn = board.turn
        board.turn = color
        cnt = board.legal_moves.count()
        board.turn = turn
        return cnt

    def _queen_hangs_immediately(self, board: chess.Board, move: chess.Move, pov: chess.Color) -> bool:
        b = board.copy(stack=False)
        b.push(move)

        queen_squares = list(b.pieces(chess.QUEEN, pov))
        if not queen_squares:
            return False

        queen_squares = set(queen_squares)
        for opp in b.legal_moves:
            if b.is_capture(opp) and opp.to_square in queen_squares:
                return True
        return False

    def _hanging_penalty(self, board_after_move: chess.Board, pov: chess.Color) -> float:
        """
        Penalize pieces that are immediately capturable after our move.
        """
        penalty = 0.0

        for opp in board_after_move.legal_moves:
            if not board_after_move.is_capture(opp):
                continue

            captured = board_after_move.piece_at(opp.to_square)
            if captured is not None and captured.color == pov:
                penalty -= 0.18 * self.piece_values.get(captured.piece_type, 0.0)

        return penalty

    def _static_eval(self, board: chess.Board, pov: chess.Color) -> float:
        if board.is_checkmate():
            return -10000.0 if board.turn == pov else 10000.0
        if board.is_stalemate() or board.is_insufficient_material():
            return 0.0

        score = self._material_score(board, pov)

        # Pawn structure & king safety (relative)
        score += self._pawn_structure(board, pov)
        score -= self._pawn_structure(board, not pov)
        score += self._king_safety(board, pov)
        score -= self._king_safety(board, not pov)

        # Piece-square tables & piece coordination
        score += self._piece_square_score(board, pov)
        score -= self._piece_square_score(board, not pov)
        score += self._bishop_pair(board, pov)
        score -= self._bishop_pair(board, not pov)
        score += self._rook_activity(board, pov)
        score -= self._rook_activity(board, not pov)

        # Mobility (relative)
        my_mob = self._mobility(board, pov)
        opp_mob = self._mobility(board, not pov)
        score += 0.02 * (my_mob - opp_mob)

        # Endgame king activity
        if self._is_endgame(board):
            my_king = board.king(pov)
            opp_king = board.king(not pov)
            if my_king is not None and opp_king is not None:
                score += 0.03 * (chess.square_distance(my_king, chess.E4) - chess.square_distance(opp_king, chess.E4))

        if board.is_check():
            score += 0.20 if board.turn != pov else -0.20

        return score

    def _one_ply_score(self, board: chess.Board, move: chess.Move, pov: chess.Color) -> float:
        """
        Our move, then assume opponent picks their strongest reply by static eval.
        """
        b = board.copy(stack=False)
        b.push(move)

        if b.is_checkmate():
            return 10000.0

        replies = list(b.legal_moves)
        if not replies:
            return self._static_eval(b, pov)

        best_reply_for_opp = float("-inf")
        for reply in replies:
            b.push(reply)
            val = self._static_eval(b, not pov)
            b.pop()
            if val > best_reply_for_opp:
                best_reply_for_opp = val

        return -best_reply_for_opp

    def _move_heuristic(self, board: chess.Board, move: chess.Move, pov: chess.Color) -> float:
        score = 0.0

        mover = board.piece_at(move.from_square)
        captured = board.piece_at(move.to_square) if board.is_capture(move) else None

        if board.is_capture(move):
            if captured is not None:
                score += 0.60 + 1.15 * self.piece_values.get(captured.piece_type, 0.0)
            if mover is not None and captured is not None:
                score -= 0.12 * self.piece_values.get(mover.piece_type, 0.0)

        if move.promotion is not None:
            score += 3.0

        score += self._center_bonus(move)
        score += self._development_bonus(board, move)
        score += self._castling_bonus(board, move)

        if mover is not None:
            if mover.piece_type == chess.KNIGHT:
                if move.to_square in self.knight_good:
                    score += 0.25
                if move.to_square in self.knight_rim:
                    score -= 0.35
                if board.fullmove_number <= 10 and move.to_square in self.knight_start:
                    score -= 0.50
            if mover.piece_type == chess.BISHOP:
                if move.to_square in self.bishop_good:
                    score += 0.20
                if board.fullmove_number <= 10 and move.to_square in self.bishop_start:
                    score -= 0.40

        b = board.copy(stack=False)
        b.push(move)

        if b.is_checkmate():
            return 20000.0

        if b.is_check():
            score += 1.20

        if self._queen_hangs_immediately(board, move, pov):
            score -= 2.50

        score += self._hanging_penalty(b, pov)
        score += 0.20 * self._static_eval(b, pov)

        return score

    def _mvv_lva(self, board: chess.Board, move: chess.Move) -> float:
        if not board.is_capture(move):
            return 0.0
        captured = board.piece_at(move.to_square)
        mover = board.piece_at(move.from_square)
        if captured is None or mover is None:
            return 0.0
        return 10.0 * self.piece_values.get(captured.piece_type, 0.0) - self.piece_values.get(mover.piece_type, 0.0)

    def _ordered_moves(self, board: chess.Board, pov: chess.Color) -> List[chess.Move]:
        moves = list(board.legal_moves)
        def key(m: chess.Move) -> float:
            score = 0.0
            if board.gives_check(m):
                score += 4.0
            if m.promotion is not None:
                score += 3.5
            if board.is_capture(m):
                score += 2.5 + 0.1 * self._mvv_lva(board, m)
            score += 0.05 * self._move_heuristic(board, m, pov)
            return score
        moves.sort(key=key, reverse=True)
        return moves

    def _quiescence(self, board: chess.Board, alpha: float, beta: float, pov: chess.Color) -> float:
        stand = self._static_eval(board, pov)
        if stand >= beta:
            return beta
        if stand > alpha:
            alpha = stand

        for m in board.legal_moves:
            if not (board.is_capture(m) or board.gives_check(m) or m.promotion is not None):
                continue
            board.push(m)
            score = -self._quiescence(board, -beta, -alpha, pov)
            board.pop()
            if score >= beta:
                return beta
            if score > alpha:
                alpha = score
        return alpha

    def _negamax(self, board: chess.Board, depth: int, alpha: float, beta: float, pov: chess.Color) -> Tuple[float, Optional[chess.Move]]:
        if board.is_checkmate():
            return -10000.0, None
        if board.is_stalemate() or board.is_insufficient_material():
            return 0.0, None

        # python-chess 1.11.x has no transposition_key; fall back to FEN
        key = (board.fen(), depth, board.turn)
        if key in self.tt:
            return self.tt[key]

        if depth <= 0:
            val = self._quiescence(board, alpha, beta, pov)
            return val, None

        best_move = None
        best_val = float("-inf")
        for m in self._ordered_moves(board, pov):
            board.push(m)
            val, _ = self._negamax(board, depth - 1, -beta, -alpha, pov)
            val = -val
            board.pop()

            if val > best_val:
                best_val = val
                best_move = m
            if val > alpha:
                alpha = val
            if alpha >= beta:
                break

        self.tt[key] = (best_val, best_move)
        return best_val, best_move

    def _allows_opponent_mate_in_one(self, board: chess.Board, move: chess.Move) -> bool:
        b = board.copy(stack=False)
        b.push(move)

        for opp in b.legal_moves:
            b.push(opp)
            is_mate = b.is_checkmate()
            b.pop()
            if is_mate:
                return True
        return False

    def _book_move(self, board: chess.Board) -> Optional[chess.Move]:
        """
        Tiny opening book to avoid silly starts.
        """
        if len(board.move_stack) == 0 and board.turn == chess.WHITE:
            for uci in ("e2e4", "d2d4", "c2c4"):
                mv = chess.Move.from_uci(uci)
                if mv in board.legal_moves:
                    return mv

        if len(board.move_stack) == 1 and board.turn == chess.BLACK:
            for uci in ("e7e5", "c7c5", "d7d5"):
                mv = chess.Move.from_uci(uci)
                if mv in board.legal_moves:
                    return mv

        return None

    def _priority_moves(self, board: chess.Board, legal: List[chess.Move], pov: chess.Color) -> List[chess.Move]:
        ordered = self._ordered_moves(board, pov)
        if len(ordered) <= self.candidate_pool_size:
            return ordered
        return ordered[: self.candidate_pool_size]

    # -------------------------
    # Required interface
    # -------------------------
    def get_move(self, fen: str) -> Optional[str]:
        board = chess.Board(fen)

        if board.is_game_over():
            return None

        legal = list(board.legal_moves)
        if not legal:
            return None

        my_color = board.turn

        # 1. Tiny opening book
        book = self._book_move(board)
        if book is not None:
            return book.uci()

        # 2. Immediate mate if available
        for m in legal:
            b = board.copy(stack=False)
            b.push(m)
            if b.is_checkmate():
                return m.uci()

        # 3. Avoid allowing mate in one if possible
        safe_legal = legal
        if self.avoid_mate_in_one:
            filtered = [m for m in legal if not self._allows_opponent_mate_in_one(board, m)]
            if filtered:
                safe_legal = filtered

        # 4. Build candidate pool
        candidates = self._priority_moves(board, safe_legal, my_color)

        # 5. Score each candidate: fine-tuned LM logprob + static eval after move
        prompt = self._prompt(fen)
        suffixes = [" " + m.uci() for m in candidates]
        lm_scores = self._score_all_moves(prompt, suffixes)

        scored: List[Tuple[chess.Move, float]] = []
        for m, lp in zip(candidates, lm_scores):
            b = board.copy(stack=False)
            b.push(m)
            if b.is_checkmate():
                scored.append((m, 100000.0))
                continue
            ev = self._static_eval(b, my_color)
            cap_bonus = 0.0
            if board.is_capture(m):
                victim = board.piece_at(m.to_square)
                attacker = board.piece_at(m.from_square)
                if victim is not None:
                    cap_bonus = self.piece_values.get(victim.piece_type, 0)
                    if attacker is not None:
                        cap_bonus -= 0.1 * self.piece_values.get(attacker.piece_type, 0)
            if m.promotion is not None:
                cap_bonus += 8.0
            h = ev + cap_bonus
            total = self.lm_weight * lp + self.heuristic_weight * h
            scored.append((m, total))

        scored.sort(key=lambda x: x[1], reverse=True)

        return scored[0][0].uci()
