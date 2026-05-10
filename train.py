import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import chess
import numpy as np
from tqdm import tqdm

# 配置
CSV_PATH = "chessData.csv"
MODEL_PATH = "chess_cnn.pth"
BATCH_SIZE = 64
EPOCHS = 10
LR = 0.001
DEVICE = torch.device("cpu")
SCORE_SCALE = 10.0   # 归一化因子，将评估值缩放到合适范围

#棋盘转12通道张量
def fen_to_tensor(fen):
    board = chess.Board(fen)
    tensor = torch.zeros(12, 8, 8)
    piece_types = [chess.PAWN, chess.KNIGHT, chess.BISHOP,
                   chess.ROOK, chess.QUEEN, chess.KING]
    for sq, piece in board.piece_map().items():
        row = 7 - chess.square_rank(sq)
        col = chess.square_file(sq)
        ch = piece_types.index(piece.piece_type)
        if not piece.color:
            ch += 6
        tensor[ch, row, col] = 1.0
    return tensor

#数据集
class ChessDataset(Dataset):
    def __init__(self, csv_path, scale=SCORE_SCALE):
        self.df = pd.read_csv(csv_path)
        self.scale = scale

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        x = fen_to_tensor(row['FEN'])
        y = torch.tensor(float(row['Evaluation']) / self.scale, dtype=torch.float32)
        return x, y

# 模型 
class ChessEvaluator(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(12, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
            nn.Conv2d(128, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
        )
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 8 * 8, 256), nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 1)
        )

    def forward(self, x):
        x = self.conv(x)
        return self.head(x)

# 训练
def train():
    # 如果没有数据，先生成演示数据
    if not os.path.exists(CSV_PATH):
        generate_demo_data(CSV_PATH, num_samples=10000)

    dataset = ChessDataset(CSV_PATH)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

    model = ChessEvaluator().to(DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=LR)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.5)
    loss_fn = nn.MSELoss()

    model.train()
    for epoch in range(EPOCHS):
        total_loss = 0.0
        pbar = tqdm(loader, desc=f"Epoch {epoch+1}/{EPOCHS}")
        for x, y in pbar:
            x, y = x.to(DEVICE), y.to(DEVICE)
            pred = model(x).squeeze()
            loss = loss_fn(pred, y)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            pbar.set_postfix(loss=f"{loss.item():.4f}")

        avg_loss = total_loss / len(loader)
        print(f"Epoch {epoch+1} 平均损失: {avg_loss:.4f}")
        scheduler.step()

    torch.save(model.state_dict(), MODEL_PATH)
    print(f"模型已保存到 {MODEL_PATH}")

# 生成演示数据
def generate_demo_data(path, num_samples=5000):
    piece_values = {
        chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3,
        chess.ROOK: 5, chess.QUEEN: 9, chess.KING: 0
    }
    data = []
    for _ in range(num_samples):
        board = chess.Board()
        # 随机走1~30步
        for _ in range(np.random.randint(1, 31)):
            if board.is_game_over():
                break
            move = np.random.choice(list(board.legal_moves))
            board.push(move)

        # 简单子力评估 噪声
        score = 0.0
        for p in board.piece_map().values():
            val = piece_values[p.piece_type]
            score += val if p.color == chess.WHITE else -val
        score += np.random.uniform(-0.5, 0.5)
        data.append({"fen": board.fen(), "eval": round(score, 2)})

    pd.DataFrame(data).to_csv(path, index=False)
    print(f"演示数据已生成: {path} ({len(data)} 条)")

if __name__ == "__main__":
    train()