from flask import Flask, render_template, request, jsonify, session
import torch
import torch.nn as nn
import numpy as np
import random
import copy
import os
from collections import deque

app = Flask(__name__)
app.secret_key = 'rl-game-arena-secret'
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

# ===================================================
# GAME ENGINE
# ===================================================

class DQN(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_size, hidden_size), nn.ReLU(),
            nn.Linear(hidden_size, hidden_size), nn.ReLU(),
            nn.Linear(hidden_size, output_size)
        )
    def forward(self, x):
        return self.net(x)


def agent_pick(model, state, available, n_actions):
    with torch.no_grad():
        q = model(state)[0].clone()
        mask = torch.full((n_actions,), float('-inf'))
        mask[available] = 0.0
        return (q + mask).argmax().item()


class TicTacToeEnv:
    def __init__(self):
        self.board = np.zeros(9)
        self.current_player = 1

    def reset(self):
        self.board = np.zeros(9)
        self.current_player = 1

    def state(self):
        return torch.FloatTensor(self.board * self.current_player).unsqueeze(0)

    def available(self):
        return [i for i in range(9) if self.board[i] == 0]

    def winner(self):
        for a, b, c in [(0,1,2),(3,4,5),(6,7,8),(0,3,6),(1,4,7),(2,5,8),(0,4,8),(2,4,6)]:
            if self.board[a] == self.board[b] == self.board[c] != 0:
                return int(self.board[a])
        return 0

    def step(self, action):
        self.board[action] = self.current_player
        w = self.winner()
        if w:   return True
        if not self.available(): return True
        self.current_player *= -1
        return False


class Connect4Env:
    ROWS, COLS = 6, 7

    def __init__(self):
        self.board = np.zeros((self.ROWS, self.COLS))
        self.current_player = 1

    def reset(self):
        self.board = np.zeros((self.ROWS, self.COLS))
        self.current_player = 1

    def state(self):
        return torch.FloatTensor(self.board.flatten() * self.current_player).unsqueeze(0)

    def available(self):
        return [c for c in range(self.COLS) if self.board[0][c] == 0]

    def drop(self, col):
        for row in range(self.ROWS - 1, -1, -1):
            if self.board[row][col] == 0:
                self.board[row][col] = self.current_player
                return row
        return -1

    def winner(self):
        b, R, C = self.board, self.ROWS, self.COLS
        for r in range(R):
            for c in range(C - 3):
                v = b[r][c]
                if v and v == b[r][c+1] == b[r][c+2] == b[r][c+3]: return int(v)
        for r in range(R - 3):
            for c in range(C):
                v = b[r][c]
                if v and v == b[r+1][c] == b[r+2][c] == b[r+3][c]: return int(v)
        for r in range(3, R):
            for c in range(C - 3):
                v = b[r][c]
                if v and v == b[r-1][c+1] == b[r-2][c+2] == b[r-3][c+3]: return int(v)
        for r in range(R - 3):
            for c in range(C - 3):
                v = b[r][c]
                if v and v == b[r+1][c+1] == b[r+2][c+2] == b[r+3][c+3]: return int(v)
        return 0

    def step(self, col):
        self.drop(col)
        w = self.winner()
        if w:   return True
        if not self.available(): return True
        self.current_player *= -1
        return False


# ===================================================
# MODEL LOADING
# ===================================================

def _load(path, in_size, hidden, out_size):
    model = DQN(in_size, hidden, out_size)
    if os.path.exists(path):
        try:
            model.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
        except TypeError:
            model.load_state_dict(torch.load(path, map_location='cpu'))
        model.eval()
        print(f"  Loaded: {os.path.basename(path)}")
    else:
        print(f"  WARNING: {path} not found — agent will play randomly until trained.")
    return model


print("Loading models...")
ttt_model = _load(os.path.join(SCRIPT_DIR, 'self_play_agent.pth'), 9, 128, 9)
c4_model  = _load(os.path.join(SCRIPT_DIR, 'connect4_agent.pth'), 42, 256, 7)
print("Ready.\n")


# ===================================================
# HELPERS
# ===================================================

def _ttt_from_session():
    env = TicTacToeEnv()
    env.board = np.array(session['ttt_board'])
    env.current_player = session['ttt_cp']
    return env

def _c4_from_session():
    env = Connect4Env()
    env.board = np.array(session['c4_board'])
    env.current_player = session['c4_cp']
    return env


# ===================================================
# ROUTES
# ===================================================

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/tictactoe')
def ttt_page():
    return render_template('tictactoe.html')

@app.route('/connect4')
def c4_page():
    return render_template('connect4.html')


# --- Tic-Tac-Toe API ---

@app.route('/api/ttt/new', methods=['POST'])
def ttt_new():
    human_first  = request.json.get('human_first', True)
    human_player = 1 if human_first else -1

    env = TicTacToeEnv()
    env.reset()
    agent_action = None

    if env.current_player != human_player:
        agent_action = agent_pick(ttt_model, env.state(), env.available(), 9)
        env.step(agent_action)

    session['ttt_board']  = env.board.tolist()
    session['ttt_cp']     = int(env.current_player)
    session['ttt_hp']     = human_player

    return jsonify(board=env.board.tolist(), human_player=human_player,
                   agent_action=agent_action, done=False, winner=0,
                   current_player=int(env.current_player))


@app.route('/api/ttt/move', methods=['POST'])
def ttt_move():
    action       = request.json['action']
    env          = _ttt_from_session()
    human_player = session['ttt_hp']

    if env.board[action] != 0 or env.current_player != human_player:
        return jsonify(error='Invalid move'), 400

    done   = env.step(action)
    winner = env.winner() if done else 0
    agent_action = None

    if not done:
        agent_action = agent_pick(ttt_model, env.state(), env.available(), 9)
        done   = env.step(agent_action)
        winner = env.winner() if done else 0

    session['ttt_board'] = env.board.tolist()
    session['ttt_cp']    = int(env.current_player)

    return jsonify(board=env.board.tolist(), human_action=action,
                   agent_action=agent_action, done=done, winner=winner,
                   human_player=human_player, current_player=int(env.current_player))


# --- Connect 4 API ---

@app.route('/api/c4/new', methods=['POST'])
def c4_new():
    human_first  = request.json.get('human_first', True)
    human_player = 1 if human_first else -1

    env = Connect4Env()
    env.reset()
    agent_col = None

    if env.current_player != human_player:
        agent_col = agent_pick(c4_model, env.state(), env.available(), 7)
        env.step(agent_col)

    session['c4_board'] = env.board.tolist()
    session['c4_cp']    = int(env.current_player)
    session['c4_hp']    = human_player

    return jsonify(board=env.board.tolist(), human_player=human_player,
                   agent_col=agent_col, done=False, winner=0,
                   current_player=int(env.current_player))


@app.route('/api/c4/move', methods=['POST'])
def c4_move():
    col          = request.json['col']
    env          = _c4_from_session()
    human_player = session['c4_hp']

    if col not in env.available() or env.current_player != human_player:
        return jsonify(error='Invalid move'), 400

    done   = env.step(col)
    winner = env.winner() if done else 0
    agent_col = None

    if not done:
        agent_col = agent_pick(c4_model, env.state(), env.available(), 7)
        done   = env.step(agent_col)
        winner = env.winner() if done else 0

    session['c4_board'] = env.board.tolist()
    session['c4_cp']    = int(env.current_player)

    return jsonify(board=env.board.tolist(), human_col=col, agent_col=agent_col,
                   done=done, winner=winner, human_player=human_player,
                   current_player=int(env.current_player))


if __name__ == '__main__':
    import threading, webbrowser
    threading.Timer(1.2, lambda: webbrowser.open('http://localhost:5000')).start()
    print("\n  Opening http://localhost:5000 in your browser...")
    print("  Press Ctrl+C to stop the server.\n")
    app.run(debug=False, port=5000)
