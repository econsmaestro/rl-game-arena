import torch
import torch.nn as nn
import numpy as np
import random
import os
import sys
from collections import deque

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

# ===================================================
# SHARED
# ===================================================

class DQN(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, output_size)
        )

    def forward(self, x):
        return self.net(x)


class ReplayBuffer:
    def __init__(self, capacity=20000):
        self.buffer = deque(maxlen=capacity)

    def push(self, exp):
        self.buffer.append(exp)

    def sample(self, batch_size):
        return random.sample(self.buffer, batch_size)

    def __len__(self):
        return len(self.buffer)


GAMMA = 0.99
BATCH_SIZE = 64


def compute_td_loss(batch, model, target):
    states, actions, rewards, next_states, dones = zip(*batch)
    states      = torch.cat(states)
    actions     = torch.tensor(actions, dtype=torch.long)
    rewards     = torch.tensor(rewards, dtype=torch.float32)
    next_states = torch.cat(next_states)
    dones       = torch.tensor(dones,   dtype=torch.float32)

    q_values = model(states).gather(1, actions.unsqueeze(1)).squeeze(1)
    with torch.no_grad():
        next_q = target(next_states).max(1)[0]
    targets = rewards + GAMMA * next_q * (1 - dones)
    return nn.MSELoss()(q_values, targets)


class Agent:
    def __init__(self, model, target, optimizer, buf):
        self.model     = model
        self.target    = target
        self.optimizer = optimizer
        self.buf       = buf

    def select_action(self, state, available, epsilon=0.0):
        if np.random.rand() < epsilon:
            return random.choice(available)
        with torch.no_grad():
            q = self.model(state)[0].clone()
            mask = torch.full((q.shape[0],), float('-inf'))
            mask[available] = 0.0
            return (q + mask).argmax().item()

    def train_step(self):
        if len(self.buf) < BATCH_SIZE:
            return
        batch = self.buf.sample(BATCH_SIZE)
        self.model.train()
        self.optimizer.zero_grad()
        loss = compute_td_loss(batch, self.model, self.target)
        loss.backward()
        self.optimizer.step()


def _load_model(path, model):
    try:
        model.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
    except TypeError:
        model.load_state_dict(torch.load(path, map_location='cpu'))
    model.eval()
    return model


# ===================================================
# TIC-TAC-TOE
# ===================================================

class TicTacToeEnv:
    def __init__(self):
        self.board = np.zeros(9)
        self.current_player = 1

    def reset(self):
        self.board = np.zeros(9)
        self.current_player = 1
        return self._get_state()

    def available_actions(self):
        return [i for i in range(9) if self.board[i] == 0]

    def _get_state(self):
        return torch.FloatTensor(self.board * self.current_player).unsqueeze(0)

    def _check_winner(self):
        wins = [(0,1,2),(3,4,5),(6,7,8),(0,3,6),(1,4,7),(2,5,8),(0,4,8),(2,4,6)]
        for a, b, c in wins:
            if self.board[a] == self.board[b] == self.board[c] != 0:
                return self.board[a]
        return 0

    def step(self, action):
        self.board[action] = self.current_player
        winner = self._check_winner()
        if winner != 0:
            return self._get_state(), 1.0, True
        if not self.available_actions():
            return self._get_state(), 0.0, True
        self.current_player *= -1
        return self._get_state(), 0.0, False


def _train_tictactoe(model_path):
    import copy
    EPISODES         = 10000
    TD_TARGET_UPDATE = 100
    OPPONENT_UPDATE  = 500
    print(f"Training Tic-Tac-Toe agent ({EPISODES:,} episodes)...")
    env    = TicTacToeEnv()
    model  = DQN(9, 128, 9)
    target = DQN(9, 128, 9)
    target.load_state_dict(model.state_dict())
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    agent = Agent(model, target, optimizer, ReplayBuffer())
    opponent = copy.deepcopy(model)
    opponent.eval()

    for ep in range(EPISODES):
        eps   = max(0.05, 1.0 - ep / (EPISODES * 0.5))
        state = env.reset()
        done  = False
        prev  = None
        while not done:
            avail = env.available_actions()
            if env.current_player == 1:
                action = agent.select_action(state, avail, epsilon=eps)
            else:
                with torch.no_grad():
                    q = opponent(state)[0].clone()
                    mask = torch.full((9,), float('-inf'))
                    mask[avail] = 0.0
                    action = (q + mask).argmax().item()
            nxt, reward, done = env.step(action)
            if done and reward == 1.0 and prev:
                ps, pa, _, pns, _ = prev
                agent.buf.push((ps, pa, -1.0, pns, True))
            agent.buf.push((state, action, reward, nxt, done))
            agent.train_step()
            prev  = (state, action, reward, nxt, done)
            state = nxt
        if (ep + 1) % TD_TARGET_UPDATE == 0: target.load_state_dict(model.state_dict())
        if (ep + 1) % OPPONENT_UPDATE  == 0:
            opponent = copy.deepcopy(model)
            opponent.eval()
        if (ep + 1) % 2000 == 0: print(f"  {ep+1}/{EPISODES:,} episodes done")

    torch.save(model.state_dict(), model_path)
    print("Tic-Tac-Toe model saved.\n")
    return model


def _get_ttt_agent():
    path  = os.path.join(SCRIPT_DIR, "self_play_agent.pth")
    model = DQN(9, 128, 9)
    if os.path.exists(path):
        print("Loading Tic-Tac-Toe agent...")
        _load_model(path, model)
    else:
        model = _train_tictactoe(path)
        model.eval()
    target = DQN(9, 128, 9)
    target.load_state_dict(model.state_dict())
    return Agent(model, target, torch.optim.Adam(model.parameters()), ReplayBuffer())


def play_tictactoe():
    agent = _get_ttt_agent()
    env   = TicTacToeEnv()
    sym   = {0: '.', 1: 'X', -1: 'O'}

    def print_board():
        b = env.board
        print()
        for r in range(3):
            print("  " + ' | '.join(sym[int(b[r*3+c])] for c in range(3)))
            if r < 2:
                print("  ----------")
        print()

    while True:
        print("\n=== Tic-Tac-Toe ===")
        print("  Positions:  0 | 1 | 2")
        print("              ----------")
        print("              3 | 4 | 5")
        print("              ----------")
        print("              6 | 7 | 8")

        choice = input("\nGo first (X) or second (O)? [1/2]: ").strip()
        hp = 1 if choice != '2' else -1
        ap = -hp
        print(f"You are {'X' if hp==1 else 'O'}, Agent is {'X' if ap==1 else 'O'}.\n")

        state = env.reset()
        done  = False

        while not done:
            print_board()
            avail = env.available_actions()
            if env.current_player == hp:
                print(f"Your turn. Available: {avail}")
                while True:
                    try:
                        action = int(input("Enter position: "))
                        if action in avail:
                            break
                        print(f"Invalid. Choose from {avail}.")
                    except ValueError:
                        print("Enter a number.")
            else:
                action = agent.select_action(state, avail, epsilon=0.0)
                print(f"Agent plays: {action}")
            state, reward, done = env.step(action)

        print_board()
        w = env._check_winner()
        if   w == hp: print("You win! Congratulations!")
        elif w == ap: print("Agent wins!")
        else:         print("It's a draw!")

        if input("\nPlay again? [y/n]: ").strip().lower() != 'y':
            break


# ===================================================
# CONNECT 4
# ===================================================

class Connect4Env:
    ROWS = 6
    COLS = 7

    def __init__(self):
        self.board = np.zeros((self.ROWS, self.COLS))
        self.current_player = 1

    def reset(self):
        self.board = np.zeros((self.ROWS, self.COLS))
        self.current_player = 1
        return self._get_state()

    def available_actions(self):
        return [c for c in range(self.COLS) if self.board[0][c] == 0]

    def _get_state(self):
        return torch.FloatTensor(self.board.flatten() * self.current_player).unsqueeze(0)

    def _drop(self, col):
        for row in range(self.ROWS - 1, -1, -1):
            if self.board[row][col] == 0:
                self.board[row][col] = self.current_player
                return

    def _check_winner(self):
        b, R, C = self.board, self.ROWS, self.COLS
        for r in range(R):
            for c in range(C - 3):
                v = b[r][c]
                if v and v == b[r][c+1] == b[r][c+2] == b[r][c+3]: return v
        for r in range(R - 3):
            for c in range(C):
                v = b[r][c]
                if v and v == b[r+1][c] == b[r+2][c] == b[r+3][c]: return v
        for r in range(3, R):
            for c in range(C - 3):
                v = b[r][c]
                if v and v == b[r-1][c+1] == b[r-2][c+2] == b[r-3][c+3]: return v
        for r in range(R - 3):
            for c in range(C - 3):
                v = b[r][c]
                if v and v == b[r+1][c+1] == b[r+2][c+2] == b[r+3][c+3]: return v
        return 0

    def step(self, action):
        self._drop(action)
        winner = self._check_winner()
        if winner != 0:
            return self._get_state(), 1.0, True
        if not self.available_actions():
            return self._get_state(), 0.0, True
        self.current_player *= -1
        return self._get_state(), 0.0, False


def _train_connect4(model_path):
    import copy
    EPISODES         = 40000
    TD_TARGET_UPDATE = 200
    OPPONENT_UPDATE  = 1000
    print(f"Training Connect 4 agent ({EPISODES:,} episodes). This may take ~2 minutes...")
    env    = Connect4Env()
    model  = DQN(42, 256, 7)
    target = DQN(42, 256, 7)
    target.load_state_dict(model.state_dict())
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    agent    = Agent(model, target, optimizer, ReplayBuffer(capacity=40000))
    opponent = copy.deepcopy(model)
    opponent.eval()
    wins = {1: 0, -1: 0, 0: 0}

    for ep in range(EPISODES):
        eps   = max(0.05, 1.0 - ep / (EPISODES * 0.6))
        state = env.reset()
        done  = False
        prev  = None
        while not done:
            avail = env.available_actions()
            if env.current_player == 1:
                action = agent.select_action(state, avail, epsilon=eps)
            else:
                with torch.no_grad():
                    q = opponent(state)[0].clone()
                    mask = torch.full((7,), float('-inf'))
                    mask[avail] = 0.0
                    action = (q + mask).argmax().item()
            nxt, reward, done = env.step(action)
            if done and reward == 1.0 and prev:
                ps, pa, _, pns, _ = prev
                agent.buf.push((ps, pa, -1.0, pns, True))
            agent.buf.push((state, action, reward, nxt, done))
            agent.train_step()
            prev  = (state, action, reward, nxt, done)
            state = nxt

        w = int(env._check_winner())
        wins[w] = wins.get(w, 0) + 1
        if (ep + 1) % TD_TARGET_UPDATE == 0: target.load_state_dict(model.state_dict())
        if (ep + 1) % OPPONENT_UPDATE  == 0:
            opponent = copy.deepcopy(model)
            opponent.eval()
        if (ep + 1) % 8000 == 0:
            total = sum(wins.values())
            print(f"  {ep+1:5d}/{EPISODES} | P1: {wins[1]/total:.1%} | P2: {wins[-1]/total:.1%} | Draw: {wins[0]/total:.1%}")
            wins = {1: 0, -1: 0, 0: 0}

    torch.save(model.state_dict(), model_path)
    print("Connect 4 model saved.\n")
    return model


def _get_c4_agent():
    path  = os.path.join(SCRIPT_DIR, "connect4_agent.pth")
    model = DQN(42, 256, 7)
    if os.path.exists(path):
        print("Loading Connect 4 agent...")
        _load_model(path, model)
    else:
        model = _train_connect4(path)
        model.eval()
    target = DQN(42, 256, 7)
    target.load_state_dict(model.state_dict())
    return Agent(model, target, torch.optim.Adam(model.parameters()), ReplayBuffer())


def play_connect4():
    agent = _get_c4_agent()
    env   = Connect4Env()
    sym   = {0: '.', 1: 'X', -1: 'O'}

    def print_board():
        print()
        print("  " + " ".join(str(c+1) for c in range(env.COLS)))
        print("  " + "-" * (env.COLS * 2 - 1))
        for r in range(env.ROWS):
            print("  " + " ".join(sym[int(env.board[r][c])] for c in range(env.COLS)))
        print("  " + "-" * (env.COLS * 2 - 1))
        print()

    while True:
        print("\n=== Connect 4 ===")
        print("Drop pieces into columns 1–7. Connect 4 in a row to win.")

        choice = input("\nGo first (X) or second (O)? [1/2]: ").strip()
        hp = 1 if choice != '2' else -1
        ap = -hp
        print(f"You are {'X' if hp==1 else 'O'}, Agent is {'X' if ap==1 else 'O'}.\n")

        state = env.reset()
        done  = False

        while not done:
            print_board()
            avail = env.available_actions()
            avail_display = [c + 1 for c in avail]

            if env.current_player == hp:
                print(f"Your turn. Available columns: {avail_display}")
                while True:
                    try:
                        col = int(input("Enter column (1-7): ")) - 1
                        if col in avail:
                            action = col
                            break
                        print(f"Column full or invalid. Choose from {avail_display}.")
                    except ValueError:
                        print("Enter a number.")
            else:
                action = agent.select_action(state, avail, epsilon=0.0)
                print(f"Agent drops in column {action + 1}")

            state, reward, done = env.step(action)

        print_board()
        w = env._check_winner()
        if   w == hp: print("You win! Congratulations!")
        elif w == ap: print("Agent wins!")
        else:         print("It's a draw!")

        if input("\nPlay again? [y/n]: ").strip().lower() != 'y':
            break


# ===================================================
# MAIN MENU
# ===================================================

def clear():
    os.system('cls' if os.name == 'nt' else 'clear')


def main():
    while True:
        clear()
        print("╔══════════════════════════════════════╗")
        print("║           RL GAME ARENA              ║")
        print("╠══════════════════════════════════════╣")
        print("║                                      ║")
        print("║   1.  Play Tic-Tac-Toe vs Agent      ║")
        print("║   2.  Play Connect 4 vs Agent        ║")
        print("║   3.  Exit                           ║")
        print("║                                      ║")
        print("╚══════════════════════════════════════╝")
        print()

        choice = input("Select an option [1-3]: ").strip()

        if   choice == '1': play_tictactoe()
        elif choice == '2': play_connect4()
        elif choice == '3':
            print("\nGoodbye!")
            sys.exit(0)
        else:
            input("Invalid choice. Press Enter to try again.")


if __name__ == "__main__":
    main()
