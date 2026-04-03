import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split
import robosuite as suite
import h5py
import matplotlib.pyplot as plt
import os


class DemoDataset(Dataset):
    def __init__(self, path):
        self.states = []
        self.actions = []
        with h5py.File(path, "r") as f:
            num_demos = f.attrs["num_demos"]
            for i in range(num_demos):
                s = np.array(f[f"demo_{i}/states"])
                a = np.array(f[f"demo_{i}/actions"])
                self.states.append(s)
                self.actions.append(a)
        
        self.states = np.concatenate(self.states, axis=0).astype(np.float32)
        self.actions = np.concatenate(self.actions, axis=0).astype(np.float32)
        print(f"Loaded states and actions from {num_demos} demos.")
    
    def __len__(self):
        return len(self.states)
    
    def __getitem__(self, idx):
        return self.states[idx], self.actions[idx]


class BCPolicy(nn.Module):
    def __init__(self, state_dim, action_dim, hidden_dim=256):
        super().__init__()

        self.layers = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim)
        )

    def forward(self, x):
        x = self.layers(x)
        return x
    

def train_one_epoch(bc_model, train_dataloader, criterion, optimizer, device):
    bc_model.train()

    total_loss = 0

    for states, actions in train_dataloader:
        states = states.to(device)
        actions = actions.to(device)

        optimizer.zero_grad()

        pred_logits = bc_model(states)
        loss = criterion(pred_logits, actions)
        loss.backward()

        optimizer.step()
        total_loss += loss.item() * len(states)
    
    train_loss = total_loss / train_size
    return train_loss



@torch.no_grad()
def eval(bc_model, val_dataloader, criterion, device):
    bc_model.eval()

    total_loss = 0

    for states, actions in val_dataloader:
        states = states.to(device)
        actions = actions.to(device)
        
        pred_logits = bc_model(states)
        loss = criterion(pred_logits, actions)

        total_loss += loss.item() * len(states)
    
    val_loss = total_loss / val_size
    return val_loss

@torch.no_grad()
def env_eval(env, num_episodes, bc_model, policy_path):

    bc_model.load_state_dict(torch.load(policy_path, map_location=device))
    bc_model.eval()
    

    for _ in range(num_episodes):
        obs = env.reset()
        for _ in range(120):
            state = get_state(obs)
            state = torch.FloatTensor(state).unsqueeze(0).to(device)

            action = bc_model(state).cpu().numpy().squeeze()
            obs, reward, done, info = env.step(action)
            env.render()
    
    env.close()


OBS_KEYS = ["robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos", "cube_pos"]
 
 
def get_state(obs):
    return np.concatenate([np.array(obs[k], dtype=np.float64).flatten() for k in OBS_KEYS])


#data loader
path = "results/bc/demo_data/demos.hdf5"
policy_path = "results/bc/models/bc_policy_best.pth"
val_split = 0.1
batch_size = 256
lr = 3e-4
num_epochs = 100

dataset = DemoDataset(path)
train_size = int(len(dataset) * (1 - val_split))
val_size = int(len(dataset) * val_split)
train_dataset, val_dataset = random_split(dataset, [train_size, val_size])
train_dataloader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
val_dataloader = DataLoader(val_dataset, batch_size=batch_size)

device = "cuda" if torch.cuda.is_available() else "cpu"
state_dim = dataset.states.shape[1]
action_dim = dataset.actions.shape[1]

bc_model = BCPolicy(state_dim, action_dim).to(device)
criterion = nn.MSELoss()
optimizer = optim.Adam(bc_model.parameters(), lr=lr)

env = suite.make("Lift",
    robots="Panda",
    has_renderer = True,
    has_offscreen_renderer = False,
    use_camera_obs = False,
    reward_shaping = True,
    control_freq = 20
)


#Main Loop
def main():
    train_losses = []
    val_losses = []
    best_val_loss = float("inf")

    for epoch in range(num_epochs):
        train_loss = train_one_epoch(bc_model, train_dataloader, criterion, optimizer, device)
        val_loss = eval(bc_model, val_dataloader, criterion, device)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(bc_model.state_dict(), policy_path)

        if (epoch + 1) % 10 == 0:
            print(f"Epoch {epoch+1}/{num_epochs} | Train: {train_loss:.6f} | Val: {val_loss:.6f}")

        train_losses.append(train_loss)
        val_losses.append(val_loss)

    plt.figure(figsize=(8, 4))
    plt.plot(train_losses, label="Train")
    plt.plot(val_losses, label="Val")
    plt.xlabel("Epoch")
    plt.ylabel("MSE Loss")
    plt.title("BC Training Loss")
    plt.legend()
    plt.grid(True)
    plt.savefig("results/bc/plots/bc_loss.png", dpi=150)
    plt.close()
    print(f"Best val loss: {best_val_loss:.6f}")
    print("Saved: bc_policy_best.pth, bc_loss.png")


if __name__ == '__main__':
    # main()
    env_eval(env, 10, bc_model, policy_path)




